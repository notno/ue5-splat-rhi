#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "SplatSkeletalAffectorComponent.generated.h"

class USkeletalMeshComponent;

// SplatGrowth/Affectors Step (d) Skeletal Bridge — one swept-segment capsule per
// authored bone pair. The capsule runs from the Start bone's world location to the
// End bone's world location; both ends are joints on the same skeletal mesh, so a
// (start, end) pair names a limb segment (e.g. ("upperarm_l", "lowerarm_l")).
// Authored on the character (see USplatSkeletalAffectorComponent), not on the berry.
USTRUCT(BlueprintType)
struct FBoneCapsuleSpec
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeletal",
        meta=(ToolTip="Bone whose world location is the capsule head (endpoint A)."))
    FName Start;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeletal",
        meta=(ToolTip="Bone whose world location is the capsule tail (endpoint B). Equal to Start collapses the capsule to a sphere at that joint."))
    FName End;
};

// SplatGrowth/Affectors Step (d) Skeletal Bridge. Place this on a rigged character
// alongside its USkeletalMeshComponent. It owns the affector *definition* — the
// explicit (start, end) bone-pair allowlist plus one radius — and self-registers
// into the per-UWorld USplatSkeletalAffectorSubsystem on BeginPlay (unregisters on
// EndPlay). Every UReactiveSplatComponent (berry) auto-discovers the registered
// characters each tick, samples their world-space bone capsules, transforms them
// into berry-local space, and folds them into its SDFSource==3 union as peers of
// Vol + Skel — so one character drives many berries, configured once here.
//
// The bone NAMES are resolved to indices once at register; per tick only the cached
// indices are sampled (GetBoneTransform). Capsules are absolute world geometry: the
// radius is world cm × the mesh's world scale, NOT a × PLY-size fraction (a
// character's physical limb thickness shouldn't depend on which berry it nears).
UCLASS(ClassGroup = (Rendering), meta = (BlueprintSpawnableComponent))
class SPLATRHI_API USplatSkeletalAffectorComponent : public UActorComponent
{
    GENERATED_BODY()

public:
    USplatSkeletalAffectorComponent();

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeletal",
        meta=(ToolTip="Bone pairs to expose as capsule affectors. Each pair = one capsule from the Start bone to the End bone. Resolved to bone indices once when the component begins play."))
    TArray<FBoneCapsuleSpec> BoneCapsules;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeletal",
        meta=(ClampMin="0", ToolTip="Capsule radius in world cm (multiplied by the skeletal mesh's world scale). Absolute — not a × PLY-size fraction — so the same character pokes the same-thickness dent into every berry regardless of berry size."))
    float CapsuleRadius = 5.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeletal",
        meta=(ToolTip="Skeletal mesh whose bones drive the capsules. Leave null to auto-find the first USkeletalMeshComponent on this actor at BeginPlay."))
    TObjectPtr<USkeletalMeshComponent> TargetMesh;

    // Sample the resolved bone pairs and append one capsule per pair to the output
    // arrays (world space). OutA[i]/OutB[i] are the head/tail world locations and
    // OutRadius[i] the world-cm radius. Skips pairs whose bones failed to resolve.
    // Called by every berry's TickComponent through the subsystem registry.
    void AppendWorldCapsules(TArray<FVector>& OutA, TArray<FVector>& OutB, TArray<float>& OutRadius) const;

    // UActorComponent
    virtual void BeginPlay() override;
    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

private:
    // Bone-name → bone-index cache, resolved once at BeginPlay. -1 marks a name that
    // didn't resolve against TargetMesh's skeleton (skipped at sample time).
    struct FResolvedBonePair { int32 StartIdx = INDEX_NONE; int32 EndIdx = INDEX_NONE; };
    TArray<FResolvedBonePair> ResolvedPairs;

    bool bRegistered = false;

    void ResolveBoneIndices();
};
