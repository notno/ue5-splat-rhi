#pragma once

#include "CoreMinimal.h"
#include "Containers/ArrayView.h"

// Support-function SDF of a point cloud's convex hull:
// SDF(x) = max_k (x · Directions[k] - Heights[k]); argmax direction = gradient.
// BoundRadius = 1.1 * max ||p|| — outer sphere for strictly-outside spawn seeding.
struct SPLATRHI_API FConvexHullSDF
{
	TArray<FVector3f> Directions;
	TArray<float>     Heights;
	float             BoundRadius = 0.f;

	static FConvexHullSDF Build(TArrayView<const FVector3f> Positions, int32 K = 256);
};
