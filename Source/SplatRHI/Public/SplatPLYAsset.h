#pragma once

#include "CoreMinimal.h"
#include "UObject/Object.h"
#include "SplatPLYAsset.generated.h"

UENUM()
enum class ESplatPLYFormat : uint8
{
	Unknown    UMETA(DisplayName = "Unknown"),
	GS3D       UMETA(DisplayName = "3DGS (Kerbl canonical)"),
	GS2D       UMETA(DisplayName = "2DGS (Huang variant)"),
};

UENUM()
enum class ESplatPLYBasis : uint8
{
	Identity         UMETA(DisplayName = "Identity (no transform)"),
	FlipY            UMETA(DisplayName = "Flip Y (right-handed Y-up → left-handed Z-up)"),
	Rotate90X        UMETA(DisplayName = "Rotate +90° X (right-handed Z-up → left-handed Y-forward)"),
};

UCLASS(BlueprintType)
class SPLATRHI_API USplatPLYAsset : public UObject
{
	GENERATED_BODY()

public:
	UPROPERTY(VisibleAnywhere, Category = "SplatPLY")
	int32 NumSplats = 0;

	UPROPERTY(VisibleAnywhere, Category = "SplatPLY")
	ESplatPLYFormat DetectedFormat = ESplatPLYFormat::Unknown;

	UPROPERTY(EditAnywhere, Category = "SplatPLY",
		meta = (ToolTip = "Coordinate-basis transform applied at parse time. PLY captures from different pipelines use different up/forward conventions; pick the one that orients your scene correctly in UE (left-handed Z-up). Default Identity assumes the source pipeline already matches."))
	ESplatPLYBasis BasisTransform = ESplatPLYBasis::Identity;

	UPROPERTY(EditAnywhere, Category = "SplatPLY",
		meta = (ToolTip = "Multiplier applied to positions and scales at parse time. Default 100 for typical COLMAP / metric-unit captures (1 m → 100 UU). Tune per asset for non-metric exporters. Change and reimport to update — the value is consumed at parse time and baked into the saved data."))
	float ImportScale = 100.f;

	UPROPERTY(VisibleAnywhere, Category = "SplatPLY")
	FBox3f BoundingBox = FBox3f(ForceInit);

	TArray<FVector3f> Positions;
	TArray<FQuat4f>   Rotations;
	TArray<FVector3f> Scales;
	TArray<FLinearColor> Colors;
	// f_rest_0 .. f_rest_44 from the PLY — 15 SH coefficients × 3 RGB channels per
	// splat (SH degrees 1, 2, 3). Layout matches Kerbl's flattened (15, 3) tensor:
	// [c0_R, c0_G, c0_B, c1_R, c1_G, c1_B, ..., c14_R, c14_G, c14_B]. 45 floats/splat.
	// f_dc (DC term, degree 0) lives in Colors above. Empty if PLY has no f_rest_*.
	TArray<float> SHRestCoefs;

	// Bulk data isn't UPROPERTY-reflected (FQuat4f notably not reflected), so we
	// serialize the arrays manually here. Without this override, asset save/load
	// drops Positions / Rotations / Scales / Colors silently — proxy spawns with
	// zero splats and CalcBounds returns degenerate bounds, so nothing renders.
	virtual void Serialize(FArchive& Ar) override;

	static bool Parse(const uint8* Data, int64 Size, USplatPLYAsset* OutAsset, FString& OutError);

	// Inverse of the parse-time basis transform applied to positions and quaternions.
	// SH coefficients are NOT rotated at parse time, so the runtime view direction
	// (in UE world space) must be transformed back into the asset's original frame
	// before SH evaluation — otherwise higher-band SH produces a direction-dependent
	// hue cast. Returns row-vector convention (out = in · M) consistent with the rest
	// of the SplatRHI shader plumbing.
	static FMatrix44f GetInverseBasisMatrix(ESplatPLYBasis Basis);
};
