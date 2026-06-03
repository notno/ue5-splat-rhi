#pragma once

#include "CoreMinimal.h"
#include "SplatSkeleton.generated.h"

// Skeleton node — 3D position + future per-node attributes (age, growth-rate,
// chemotactic source flag). Stored on the component (game thread); mirrored
// into a typed GPU buffer per tick via render command.
USTRUCT(BlueprintType)
struct FSplatSkeletonNode
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Skeleton")
    FVector Position = FVector::ZeroVector;
};

// Skeleton edge — pair of node indices + per-edge thickness multiplier.
// Runtime SDF (Signed Distance Function) thickness = ThicknessMultiplier · BumpRadius,
// so the global BumpRadius UPROPERTY remains the master size knob (Sequencer-bindable)
// while individual edges can taper independently for skeleton-driven shape work.
USTRUCT(BlueprintType)
struct FSplatSkeletonEdge
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Skeleton")
    int32 NodeA = 0;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Skeleton")
    int32 NodeB = 1;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Skeleton")
    float ThicknessMultiplier = 1.0f;
};
