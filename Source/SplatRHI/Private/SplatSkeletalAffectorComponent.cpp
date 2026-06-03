#include "SplatSkeletalAffectorComponent.h"
#include "SplatSkeletalAffectorSubsystem.h"
#include "Components/SkeletalMeshComponent.h"
#include "GameFramework/Actor.h"
#include "Engine/World.h"

USplatSkeletalAffectorComponent::USplatSkeletalAffectorComponent()
{
    PrimaryComponentTick.bCanEverTick = false;
}

void USplatSkeletalAffectorComponent::BeginPlay()
{
    Super::BeginPlay();

    if (!TargetMesh)
    {
        if (AActor* Owner = GetOwner())
        {
            TargetMesh = Owner->FindComponentByClass<USkeletalMeshComponent>();
        }
    }

    ResolveBoneIndices();

    if (UWorld* World = GetWorld())
    {
        if (USplatSkeletalAffectorSubsystem* Sub = World->GetSubsystem<USplatSkeletalAffectorSubsystem>())
        {
            Sub->Register(this);
            bRegistered = true;
        }
    }
}

void USplatSkeletalAffectorComponent::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
    if (bRegistered)
    {
        if (UWorld* World = GetWorld())
        {
            if (USplatSkeletalAffectorSubsystem* Sub = World->GetSubsystem<USplatSkeletalAffectorSubsystem>())
            {
                Sub->Unregister(this);
            }
        }
        bRegistered = false;
    }

    Super::EndPlay(EndPlayReason);
}

void USplatSkeletalAffectorComponent::ResolveBoneIndices()
{
    ResolvedPairs.Reset();
    if (!TargetMesh)
    {
        return;
    }

    ResolvedPairs.Reserve(BoneCapsules.Num());
    for (const FBoneCapsuleSpec& Spec : BoneCapsules)
    {
        FResolvedBonePair Pair;
        Pair.StartIdx = TargetMesh->GetBoneIndex(Spec.Start);
        // End == None (or omitted) means a sphere at the Start joint — reuse StartIdx.
        Pair.EndIdx = (Spec.End.IsNone()) ? Pair.StartIdx : TargetMesh->GetBoneIndex(Spec.End);
        ResolvedPairs.Add(Pair);
    }
}

void USplatSkeletalAffectorComponent::AppendWorldCapsules(
    TArray<FVector>& OutA, TArray<FVector>& OutB, TArray<float>& OutRadius) const
{
    if (!TargetMesh)
    {
        return;
    }

    const float Radius = CapsuleRadius * (float)TargetMesh->GetComponentScale().GetAbsMax();
    for (const FResolvedBonePair& Pair : ResolvedPairs)
    {
        if (Pair.StartIdx == INDEX_NONE)
        {
            continue;  // start bone didn't resolve against this skeleton
        }
        const FVector A = TargetMesh->GetBoneTransform(Pair.StartIdx).GetLocation();
        // End unresolved → sphere at A (B == A is the swept-segment degenerate).
        const FVector B = (Pair.EndIdx == INDEX_NONE)
            ? A
            : TargetMesh->GetBoneTransform(Pair.EndIdx).GetLocation();
        OutA.Add(A);
        OutB.Add(B);
        OutRadius.Add(Radius);
    }
}
