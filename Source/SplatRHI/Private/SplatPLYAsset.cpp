#include "SplatPLYAsset.h"
#include "HAL/UnrealMemory.h"
#include "Math/UnrealMathUtility.h"
#include "Serialization/Archive.h"

void USplatPLYAsset::Serialize(FArchive& Ar)
{
	Super::Serialize(Ar);
	Ar << Positions;
	Ar << Rotations;
	Ar << Scales;
	Ar << Colors;
	Ar << SHRestCoefs;
}

namespace
{
	// Property type sizes for PLY binary body. PLY type aliases handled in MapType().
	enum class EPlyType : uint8
	{
		Unknown,
		Char,    // int8,  1 byte
		UChar,   // uint8, 1 byte
		Short,   // int16, 2 bytes
		UShort,  // uint16, 2 bytes
		Int,     // int32, 4 bytes
		UInt,    // uint32, 4 bytes
		Float,   // float32, 4 bytes
		Double,  // float64, 8 bytes
	};

	struct FPlyProperty
	{
		FString Name;
		EPlyType Type = EPlyType::Unknown;
		int32 ByteOffset = 0;
	};

	EPlyType MapType(const FString& T)
	{
		if (T == TEXT("float")   || T == TEXT("float32")) return EPlyType::Float;
		if (T == TEXT("double")  || T == TEXT("float64")) return EPlyType::Double;
		if (T == TEXT("uchar")   || T == TEXT("uint8"))   return EPlyType::UChar;
		if (T == TEXT("char")    || T == TEXT("int8"))    return EPlyType::Char;
		if (T == TEXT("ushort")  || T == TEXT("uint16"))  return EPlyType::UShort;
		if (T == TEXT("short")   || T == TEXT("int16"))   return EPlyType::Short;
		if (T == TEXT("uint")    || T == TEXT("uint32"))  return EPlyType::UInt;
		if (T == TEXT("int")     || T == TEXT("int32"))   return EPlyType::Int;
		return EPlyType::Unknown;
	}

	int32 TypeSize(EPlyType T)
	{
		switch (T)
		{
			case EPlyType::Char:   case EPlyType::UChar:  return 1;
			case EPlyType::Short:  case EPlyType::UShort: return 2;
			case EPlyType::Int:    case EPlyType::UInt:   case EPlyType::Float: return 4;
			case EPlyType::Double: return 8;
			default: return 0;
		}
	}

	// Read a property's value as a float, doing type conversion if necessary.
	// Splat PLY semantics expect float for position/scale/rot/opacity/f_dc; integer
	// types are rare here but supported for robustness.
	float ReadAsFloat(const uint8* Base, const FPlyProperty& P)
	{
		const uint8* Ptr = Base + P.ByteOffset;
		switch (P.Type)
		{
			case EPlyType::Float:  { float V;    FMemory::Memcpy(&V, Ptr, 4); return V; }
			case EPlyType::Double: { double V;   FMemory::Memcpy(&V, Ptr, 8); return (float)V; }
			case EPlyType::Char:   return (float)*(const int8*)Ptr;
			case EPlyType::UChar:  return (float)*Ptr;
			case EPlyType::Short:  { int16 V;    FMemory::Memcpy(&V, Ptr, 2); return (float)V; }
			case EPlyType::UShort: { uint16 V;   FMemory::Memcpy(&V, Ptr, 2); return (float)V; }
			case EPlyType::Int:    { int32 V;    FMemory::Memcpy(&V, Ptr, 4); return (float)V; }
			case EPlyType::UInt:   { uint32 V;   FMemory::Memcpy(&V, Ptr, 4); return (float)V; }
			default: return 0.f;
		}
	}

	// 0th SH band coefficient — DC term factor. Matches the Kerbl reference.
	constexpr float SH_C0 = 0.28209479177387814f;

	float Sigmoid(float X)
	{
		return 1.f / (1.f + FMath::Exp(-X));
	}

	void ApplyBasis(FVector3f& Pos, FQuat4f& Rot, ESplatPLYBasis Basis)
	{
		switch (Basis)
		{
			case ESplatPLYBasis::Identity:
				return;
			case ESplatPLYBasis::FlipY:
				Pos.Y = -Pos.Y;
				Rot = FQuat4f(-Rot.X, Rot.Y, -Rot.Z, Rot.W);  // mirror across XZ
				return;
			case ESplatPLYBasis::Rotate90X:
			{
				// Rotate +90° around X: (x, y, z) → (x, -z, y)
				const float Y = Pos.Y;
				Pos.Y = -Pos.Z;
				Pos.Z = Y;
				const FQuat4f R(FMath::Sin(PI * 0.25f), 0.f, 0.f, FMath::Cos(PI * 0.25f));
				Rot = R * Rot;
				return;
			}
		}
	}
}

FMatrix44f USplatPLYAsset::GetInverseBasisMatrix(ESplatPLYBasis Basis)
{
	// Row-vector convention: out = in · M. Inverses below take a UE-world direction
	// to the asset's original frame so EvalSHChannel samples the SH function at the
	// direction the coefficients were authored for.
	switch (Basis)
	{
		case ESplatPLYBasis::Identity:
			return FMatrix44f::Identity;
		case ESplatPLYBasis::FlipY:
		{
			// Reflection: (x, y, z) → (x, -y, z). Self-inverse.
			FMatrix44f M = FMatrix44f::Identity;
			M.M[1][1] = -1.f;
			return M;
		}
		case ESplatPLYBasis::Rotate90X:
			// Forward parse-time rotation is (x, y, z) → (x, -z, y) (rows of M:
			// [[1,0,0],[0,0,1],[0,-1,0]]). Inverse is the transpose.
			return FMatrix44f(
				FPlane4f(1.f, 0.f,  0.f, 0.f),
				FPlane4f(0.f, 0.f, -1.f, 0.f),
				FPlane4f(0.f, 1.f,  0.f, 0.f),
				FPlane4f(0.f, 0.f,  0.f, 1.f));
	}
	return FMatrix44f::Identity;
}

bool USplatPLYAsset::Parse(const uint8* Data, int64 Size, USplatPLYAsset* OutAsset, FString& OutError)
{
	if (!Data || Size <= 0 || !OutAsset)
	{
		OutError = TEXT("Null buffer or asset.");
		return false;
	}

	// --- Parse text header ---
	// Header is ASCII lines separated by \n, terminated by "end_header\n".
	// Body starts immediately after that newline.
	int64 HeaderEnd = -1;
	{
		const char* End = (const char*)Data + Size;
		const char* Ptr = (const char*)Data;
		const char* LineStart = Ptr;
		while (Ptr < End)
		{
			if (*Ptr == '\n')
			{
				const int32 LineLen = (int32)(Ptr - LineStart);
				if (LineLen >= 10 && FCStringAnsi::Strncmp(LineStart, "end_header", 10) == 0)
				{
					HeaderEnd = (int64)(Ptr - (const char*)Data) + 1;
					break;
				}
				LineStart = Ptr + 1;
			}
			++Ptr;
		}
	}
	if (HeaderEnd < 0)
	{
		OutError = TEXT("Missing 'end_header' line.");
		return false;
	}

	// Copy header bytes into a null-terminated ANSI buffer so FString can ingest them.
	TArray<ANSICHAR> HeaderBuf;
	HeaderBuf.SetNumZeroed((int32)HeaderEnd + 1);
	FMemory::Memcpy(HeaderBuf.GetData(), Data, (int32)HeaderEnd);
	const FString Header(HeaderBuf.GetData());
	TArray<FString> Lines;
	Header.ParseIntoArray(Lines, TEXT("\n"), true);

	bool bMagicSeen = false;
	bool bBinaryLE = false;
	int64 VertexCount = -1;
	TArray<FPlyProperty> Props;
	int32 RunningOffset = 0;

	for (const FString& RawLine : Lines)
	{
		FString Line = RawLine;
		Line.TrimStartAndEndInline();
		if (Line.IsEmpty() || Line.StartsWith(TEXT("comment")) || Line.StartsWith(TEXT("obj_info")))
		{
			continue;
		}
		if (Line == TEXT("ply"))
		{
			bMagicSeen = true;
			continue;
		}
		if (Line.StartsWith(TEXT("format")))
		{
			TArray<FString> Tok;
			Line.ParseIntoArray(Tok, TEXT(" "), true);
			if (Tok.Num() < 2)
			{
				OutError = TEXT("Malformed format line.");
				return false;
			}
			if (Tok[1] == TEXT("binary_little_endian"))
			{
				bBinaryLE = true;
			}
			else if (Tok[1] == TEXT("ascii"))
			{
				OutError = TEXT("ASCII PLY not supported (binary_little_endian only).");
				return false;
			}
			else if (Tok[1] == TEXT("binary_big_endian"))
			{
				OutError = TEXT("Big-endian PLY not supported (binary_little_endian only).");
				return false;
			}
			else
			{
				OutError = FString::Printf(TEXT("Unknown PLY format '%s'."), *Tok[1]);
				return false;
			}
			continue;
		}
		if (Line.StartsWith(TEXT("element")))
		{
			TArray<FString> Tok;
			Line.ParseIntoArray(Tok, TEXT(" "), true);
			if (Tok.Num() >= 3 && Tok[1] == TEXT("vertex"))
			{
				VertexCount = FCString::Atoi64(*Tok[2]);
			}
			else
			{
				// Non-vertex element (face etc.). Splat PLYs don't use these;
				// reject so we don't silently misalign the binary stream.
				OutError = FString::Printf(TEXT("Unexpected element '%s' — splat PLYs should contain only 'vertex'."), Tok.Num() > 1 ? *Tok[1] : TEXT(""));
				return false;
			}
			continue;
		}
		if (Line.StartsWith(TEXT("property")))
		{
			TArray<FString> Tok;
			Line.ParseIntoArray(Tok, TEXT(" "), true);
			if (Tok.Num() < 3)
			{
				OutError = TEXT("Malformed property line.");
				return false;
			}
			if (Tok[1] == TEXT("list"))
			{
				OutError = TEXT("List properties not supported.");
				return false;
			}
			FPlyProperty P;
			P.Type = MapType(Tok[1]);
			P.Name = Tok[2];
			P.ByteOffset = RunningOffset;
			if (P.Type == EPlyType::Unknown)
			{
				OutError = FString::Printf(TEXT("Unknown property type '%s'."), *Tok[1]);
				return false;
			}
			RunningOffset += TypeSize(P.Type);
			Props.Add(P);
			continue;
		}
		// Ignore other header lines (e.g. "end_header" caught by the scanner already).
	}

	if (!bMagicSeen || !bBinaryLE)
	{
		OutError = TEXT("Missing 'ply' magic or binary_little_endian format.");
		return false;
	}
	if (VertexCount < 0)
	{
		OutError = TEXT("Missing 'element vertex N' header line.");
		return false;
	}

	const int32 Stride = RunningOffset;
	const int64 ExpectedBodySize = (int64)Stride * VertexCount;
	if (HeaderEnd + ExpectedBodySize > Size)
	{
		OutError = FString::Printf(TEXT("Truncated body: expected %lld bytes, have %lld."), ExpectedBodySize, Size - HeaderEnd);
		return false;
	}

	// --- Build property lookup ---
	TMap<FString, const FPlyProperty*> ByName;
	ByName.Reserve(Props.Num());
	for (const FPlyProperty& P : Props)
	{
		ByName.Add(P.Name, &P);
	}

	auto Req = [&ByName, &OutError](const TCHAR* Name) -> const FPlyProperty*
	{
		const FPlyProperty* const* Found = ByName.Find(Name);
		if (!Found)
		{
			OutError = FString::Printf(TEXT("Missing required property '%s'."), Name);
			return nullptr;
		}
		return *Found;
	};
	auto Opt = [&ByName](const TCHAR* Name) -> const FPlyProperty*
	{
		const FPlyProperty* const* Found = ByName.Find(Name);
		return Found ? *Found : nullptr;
	};

	const FPlyProperty* PX = Req(TEXT("x"));
	const FPlyProperty* PY = Req(TEXT("y"));
	const FPlyProperty* PZ = Req(TEXT("z"));
	const FPlyProperty* PDc0 = Req(TEXT("f_dc_0"));
	const FPlyProperty* PDc1 = Req(TEXT("f_dc_1"));
	const FPlyProperty* PDc2 = Req(TEXT("f_dc_2"));
	const FPlyProperty* POp  = Req(TEXT("opacity"));
	const FPlyProperty* PS0  = Req(TEXT("scale_0"));
	const FPlyProperty* PS1  = Req(TEXT("scale_1"));
	const FPlyProperty* PS2  = Opt(TEXT("scale_2"));  // absent → 2DGS Huang variant
	const FPlyProperty* PR0  = Req(TEXT("rot_0"));
	const FPlyProperty* PR1  = Req(TEXT("rot_1"));
	const FPlyProperty* PR2  = Req(TEXT("rot_2"));
	const FPlyProperty* PR3  = Req(TEXT("rot_3"));

	if (!PX || !PY || !PZ || !PDc0 || !PDc1 || !PDc2 || !POp
		|| !PS0 || !PS1 || !PR0 || !PR1 || !PR2 || !PR3)
	{
		return false;
	}

	OutAsset->DetectedFormat = PS2 ? ESplatPLYFormat::GS3D : ESplatPLYFormat::GS2D;

	// SH degree 1+2+3 = 15 coefficients × 3 RGB channels = 45 properties.
	// Look up f_rest_0..f_rest_44 in the header. All-or-nothing: if any are
	// missing we fall back to DC-only (Colors). Standard Kerbl exports always
	// have all 45.
	constexpr int32 SHRestPerSplat = 45;
	const FPlyProperty* PRest[SHRestPerSplat] = { nullptr };
	bool bHasFullSH = true;
	for (int32 i = 0; i < SHRestPerSplat; ++i)
	{
		const FString Name = FString::Printf(TEXT("f_rest_%d"), i);
		PRest[i] = Opt(*Name);
		if (!PRest[i]) { bHasFullSH = false; break; }
	}

	// --- Allocate output arrays ---
	OutAsset->Positions.SetNumUninitialized(VertexCount);
	OutAsset->Rotations.SetNumUninitialized(VertexCount);
	OutAsset->Scales.SetNumUninitialized(VertexCount);
	OutAsset->Colors.SetNumUninitialized(VertexCount);
	OutAsset->NumSplats = (int32)VertexCount;
	if (bHasFullSH)
	{
		OutAsset->SHRestCoefs.SetNumUninitialized((int32)VertexCount * SHRestPerSplat);
	}

	// --- Decode binary body ---
	const uint8* Body = Data + HeaderEnd;
	FBox3f Bounds(ForceInit);

	for (int64 i = 0; i < VertexCount; ++i)
	{
		const uint8* Row = Body + i * Stride;

		FVector3f Pos(
			ReadAsFloat(Row, *PX),
			ReadAsFloat(Row, *PY),
			ReadAsFloat(Row, *PZ));

		// Kerbl property order is rot_0=w, rot_1=x, rot_2=y, rot_3=z.
		// FQuat4f ctor is (x, y, z, w).
		FQuat4f Rot(
			ReadAsFloat(Row, *PR1),
			ReadAsFloat(Row, *PR2),
			ReadAsFloat(Row, *PR3),
			ReadAsFloat(Row, *PR0));
		Rot.Normalize();

		// Scales are stored as log(σ). exp() to recover linear σ.
		const float S0 = FMath::Exp(ReadAsFloat(Row, *PS0));
		const float S1 = FMath::Exp(ReadAsFloat(Row, *PS1));
		const float S2 = PS2 ? FMath::Exp(ReadAsFloat(Row, *PS2)) : 0.f;
		FVector3f Sca(S0, S1, S2);

		// Store raw f_dc coefficients (not decoded color). Color decoding happens
		// in the projection compute pass alongside SH evaluation — that pipeline
		// applies SH_C0 scaling, the 0.5 offset, lower-clamp at 0, and premultiplication
		// uniformly whether or not SH rest data is present. Output lands in
		// gamma-encoded space (no inverse-OETF) for Option 3's gamma-space RT path.
		FLinearColor Col(
			ReadAsFloat(Row, *PDc0),
			ReadAsFloat(Row, *PDc1),
			ReadAsFloat(Row, *PDc2),
			Sigmoid(ReadAsFloat(Row, *POp)));

		ApplyBasis(Pos, Rot, OutAsset->BasisTransform);

		// Unit-normalization multiplier. PLY exporters (COLMAP, others) author in
		// arbitrary units; scaling here keeps the actor at scale 1 and makes sim
		// parameters portable across captures. Scales σ travel with positions —
		// they're a 3D extent in the same units.
		const float ImpS = FMath::Max(OutAsset->ImportScale, 1e-6f);
		Pos *= ImpS;
		Sca *= ImpS;

		// SH degree 1+2+3 coefficients (45 floats per splat). Layout in PLY matches
		// Kerbl's flatten of (15 coefs, 3 channels): [c0R c0G c0B c1R c1G c1B ...].
		if (bHasFullSH)
		{
			const int32 ShBase = (int32)i * SHRestPerSplat;
			for (int32 k = 0; k < SHRestPerSplat; ++k)
			{
				OutAsset->SHRestCoefs[ShBase + k] = ReadAsFloat(Row, *PRest[k]);
			}
		}

		OutAsset->Positions[i] = Pos;
		OutAsset->Rotations[i] = Rot;
		OutAsset->Scales[i] = Sca;
		OutAsset->Colors[i] = Col;
		Bounds += Pos;
	}

	OutAsset->BoundingBox = Bounds;

	// DIAGNOSTIC — dump f_dc statistics + first 10 splats to confirm whether the
	// asset's DC term encodes rich or dim colors before SH-rest contribution.
	// Decoded DC = SH_C0 · f_dc + 0.5; SH_C0 ≈ 0.282. For a value-1.0 channel:
	// f_dc ≈ 1.773; for value-0.0 channel: f_dc ≈ -1.773. So raw f_dc range
	// roughly [-1.8, +1.8] indicates a full-DR capture; a tight [-0.4, +0.4]
	// range indicates a dim/low-contrast capture.
	{
		const float SH_C0_LOCAL = 0.28209479177387814f;
		FVector3f RawMin( FLT_MAX,  FLT_MAX,  FLT_MAX);
		FVector3f RawMax(-FLT_MAX, -FLT_MAX, -FLT_MAX);
		FVector3f RawSum(0.f, 0.f, 0.f);
		int32 NumBright = 0;  // decoded channel > 0.7 in any channel
		int32 NumDark   = 0;  // all decoded channels < 0.3
		for (int32 i = 0; i < OutAsset->NumSplats; ++i)
		{
			const FLinearColor& C = OutAsset->Colors[i];
			const FVector3f Raw(C.R, C.G, C.B);
			RawMin = FVector3f::Min(RawMin, Raw);
			RawMax = FVector3f::Max(RawMax, Raw);
			RawSum += Raw;
			const float dR = SH_C0_LOCAL * C.R + 0.5f;
			const float dG = SH_C0_LOCAL * C.G + 0.5f;
			const float dB = SH_C0_LOCAL * C.B + 0.5f;
			if (dR > 0.7f || dG > 0.7f || dB > 0.7f) ++NumBright;
			if (dR < 0.3f && dG < 0.3f && dB < 0.3f) ++NumDark;
		}
		const float InvN = (OutAsset->NumSplats > 0) ? 1.f / (float)OutAsset->NumSplats : 0.f;
		const FVector3f RawMean = RawSum * InvN;
		UE_LOG(LogTemp, Warning, TEXT("PLY f_dc stats over %d splats:"), OutAsset->NumSplats);
		UE_LOG(LogTemp, Warning, TEXT("  raw min   = (%.3f, %.3f, %.3f)"), RawMin.X, RawMin.Y, RawMin.Z);
		UE_LOG(LogTemp, Warning, TEXT("  raw max   = (%.3f, %.3f, %.3f)"), RawMax.X, RawMax.Y, RawMax.Z);
		UE_LOG(LogTemp, Warning, TEXT("  raw mean  = (%.3f, %.3f, %.3f)"), RawMean.X, RawMean.Y, RawMean.Z);
		UE_LOG(LogTemp, Warning, TEXT("  decoded min  = (%.3f, %.3f, %.3f)"),
			SH_C0_LOCAL * RawMin.X + 0.5f, SH_C0_LOCAL * RawMin.Y + 0.5f, SH_C0_LOCAL * RawMin.Z + 0.5f);
		UE_LOG(LogTemp, Warning, TEXT("  decoded max  = (%.3f, %.3f, %.3f)"),
			SH_C0_LOCAL * RawMax.X + 0.5f, SH_C0_LOCAL * RawMax.Y + 0.5f, SH_C0_LOCAL * RawMax.Z + 0.5f);
		UE_LOG(LogTemp, Warning, TEXT("  decoded mean = (%.3f, %.3f, %.3f)"),
			SH_C0_LOCAL * RawMean.X + 0.5f, SH_C0_LOCAL * RawMean.Y + 0.5f, SH_C0_LOCAL * RawMean.Z + 0.5f);
		UE_LOG(LogTemp, Warning, TEXT("  bright (any channel decoded >0.7): %d (%.1f%%)"),
			NumBright, 100.f * (float)NumBright * InvN);
		UE_LOG(LogTemp, Warning, TEXT("  dark   (all channels decoded <0.3): %d (%.1f%%)"),
			NumDark, 100.f * (float)NumDark * InvN);
		const int32 NumToPrint = FMath::Min(10, OutAsset->NumSplats);
		for (int32 i = 0; i < NumToPrint; ++i)
		{
			const FLinearColor& C = OutAsset->Colors[i];
			UE_LOG(LogTemp, Warning,
				TEXT("  splat[%d] raw=(%.3f, %.3f, %.3f) op=%.3f → decoded=(%.3f, %.3f, %.3f)"),
				i, C.R, C.G, C.B, C.A,
				SH_C0_LOCAL * C.R + 0.5f, SH_C0_LOCAL * C.G + 0.5f, SH_C0_LOCAL * C.B + 0.5f);
		}
	}

	return true;
}
