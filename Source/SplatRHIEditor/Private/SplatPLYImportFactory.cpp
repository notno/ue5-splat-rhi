#include "SplatPLYImportFactory.h"
#include "SplatPLYAsset.h"
#include "Misc/FeedbackContext.h"
#include "Misc/Paths.h"

USplatPLYImportFactory::USplatPLYImportFactory()
{
	bCreateNew = false;
	bEditAfterNew = false;
	bEditorImport = true;
	SupportedClass = USplatPLYAsset::StaticClass();
	Formats.Add(TEXT("ply;Gaussian Splat PLY"));
}

bool USplatPLYImportFactory::FactoryCanImport(const FString& Filename)
{
	return FPaths::GetExtension(Filename).Equals(TEXT("ply"), ESearchCase::IgnoreCase);
}

UObject* USplatPLYImportFactory::FactoryCreateBinary(
	UClass* InClass,
	UObject* InParent,
	FName InName,
	EObjectFlags Flags,
	UObject* /*Context*/,
	const TCHAR* /*Type*/,
	const uint8*& Buffer,
	const uint8* BufferEnd,
	FFeedbackContext* Warn)
{
	USplatPLYAsset* Asset = NewObject<USplatPLYAsset>(InParent, InClass, InName, Flags);
	Asset->BasisTransform = ESplatPLYBasis::FlipY;  // DIAGNOSTIC — chirality test; revert after

	const int64 Size = (int64)(BufferEnd - Buffer);
	FString Err;
	if (!USplatPLYAsset::Parse(Buffer, Size, Asset, Err))
	{
		if (Warn)
		{
			Warn->Logf(ELogVerbosity::Error, TEXT("PLY import failed for %s: %s"), *InName.ToString(), *Err);
		}
		return nullptr;
	}

	if (Warn)
	{
		Warn->Logf(ELogVerbosity::Display,
			TEXT("Imported PLY %s: %d splats, format=%s, bounds=(%.1f, %.1f, %.1f) — (%.1f, %.1f, %.1f)"),
			*InName.ToString(),
			Asset->NumSplats,
			Asset->DetectedFormat == ESplatPLYFormat::GS3D ? TEXT("3DGS") : TEXT("2DGS"),
			Asset->BoundingBox.Min.X, Asset->BoundingBox.Min.Y, Asset->BoundingBox.Min.Z,
			Asset->BoundingBox.Max.X, Asset->BoundingBox.Max.Y, Asset->BoundingBox.Max.Z);
	}

	Buffer = BufferEnd;
	return Asset;
}
