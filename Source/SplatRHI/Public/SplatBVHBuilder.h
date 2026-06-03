#pragma once

#include "CoreMinimal.h"

// Median-split BVH builder, shared by the skeleton-edge path
// (UReactiveSplatComponent::BuildEdgeBVH) and the PLY splat-sphere path
// (FReactiveSplatSceneProxy SphereUnion). Generic over primitives reduced to an
// AABB + centroid + index. Output is the flattened Buffer<float4> node array
// consumed by SplatBVH.ush (2 float4 per node; see that file for layout).
//
// A splat-sphere is a zero-length edge (A==B), so EdgeIndex doubles as the splat
// index in the sphere-union case — the leaf-encoding slot is the same.
namespace SplatBVHBuilder
{
	struct FEdgeInfo
	{
		FVector AABBMin;
		FVector AABBMax;
		FVector Centroid;
		int32   EdgeIndex;
	};

	// Recursive node emitter. Returns the index of the newly-added node in OutNodes.
	// Median-split along the longest axis of the subset's centroid AABB.
	inline int32 BuildRecursive(TArray<FEdgeInfo>& Edges, int32 First, int32 Count, TArray<FVector4f>& OutNodes)
	{
		// Reserve a slot for this node (two FVector4f).
		const int32 NodeIdx = OutNodes.AddDefaulted(2) / 2;

		// Combined AABB across this subset.
		FVector AABBMin = Edges[First].AABBMin;
		FVector AABBMax = Edges[First].AABBMax;
		for (int32 i = 1; i < Count; ++i)
		{
			AABBMin = AABBMin.ComponentMin(Edges[First + i].AABBMin);
			AABBMax = AABBMax.ComponentMax(Edges[First + i].AABBMax);
		}

		if (Count == 1)
		{
			// Leaf. Encode: LeftChildIdx = -1 (sentinel), RightChildIdx slot = EdgeIndex.
			const int32 MinusOne = -1;
			const int32 EdgeIdx  = Edges[First].EdgeIndex;
			OutNodes[NodeIdx * 2 + 0] = FVector4f((float)AABBMin.X, (float)AABBMin.Y, (float)AABBMin.Z, *reinterpret_cast<const float*>(&MinusOne));
			OutNodes[NodeIdx * 2 + 1] = FVector4f((float)AABBMax.X, (float)AABBMax.Y, (float)AABBMax.Z, *reinterpret_cast<const float*>(&EdgeIdx));
			return NodeIdx;
		}

		// Compute centroid AABB; split along its longest axis at the median.
		FVector CMin = Edges[First].Centroid;
		FVector CMax = CMin;
		for (int32 i = 1; i < Count; ++i)
		{
			CMin = CMin.ComponentMin(Edges[First + i].Centroid);
			CMax = CMax.ComponentMax(Edges[First + i].Centroid);
		}
		const FVector CExtent = CMax - CMin;
		int32 Axis = 0;
		if (CExtent.Y > CExtent.X) Axis = 1;
		if (CExtent.Z > CExtent[Axis]) Axis = 2;

		// Sort the subset along the chosen axis by centroid.
		TArrayView<FEdgeInfo> Subset(Edges.GetData() + First, Count);
		Subset.Sort([Axis](const FEdgeInfo& A, const FEdgeInfo& B) { return A.Centroid[Axis] < B.Centroid[Axis]; });

		const int32 Mid = Count / 2;
		const int32 LeftChildIdx  = BuildRecursive(Edges, First,          Mid,          OutNodes);
		const int32 RightChildIdx = BuildRecursive(Edges, First + Mid,    Count - Mid,  OutNodes);

		// Internal node — encode AABB + child indices. Children indices fit in int32 (cast to float bit pattern).
		OutNodes[NodeIdx * 2 + 0] = FVector4f((float)AABBMin.X, (float)AABBMin.Y, (float)AABBMin.Z, *reinterpret_cast<const float*>(&LeftChildIdx));
		OutNodes[NodeIdx * 2 + 1] = FVector4f((float)AABBMax.X, (float)AABBMax.Y, (float)AABBMax.Z, *reinterpret_cast<const float*>(&RightChildIdx));
		return NodeIdx;
	}
}
