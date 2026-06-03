#include "ConvexHullSDF.h"
#include "Math/UnrealMathUtility.h"

namespace
{
	// Low-discrepancy uniform sampling of S² — golden-angle azimuth +
	// equal-z strides. Avoids polar-density bias of lat/long sampling.
	constexpr float GoldenRatio = 1.6180339887498949f;  // (1 + sqrt(5)) / 2

	FVector3f FibonacciDirection(int32 k, int32 K)
	{
		const float z = 1.f - (2.f * k + 1.f) / float(K);
		const float r = FMath::Sqrt(FMath::Max(0.f, 1.f - z * z));
		const float a = float(k) * 2.f * PI / GoldenRatio;
		return FVector3f(r * FMath::Cos(a), r * FMath::Sin(a), z);
	}
}

FConvexHullSDF FConvexHullSDF::Build(TArrayView<const FVector3f> Positions, int32 K)
{
	FConvexHullSDF Out;
	if (Positions.Num() == 0 || K <= 0)
	{
		return Out;
	}

	Out.Directions.SetNumUninitialized(K);
	for (int32 k = 0; k < K; ++k)
	{
		Out.Directions[k] = FibonacciDirection(k, K);
	}

	// Lowest() seeds the max so directions pointing away from the cloud
	// yield negative support heights (correct); 0.f would be wrong here.
	Out.Heights.Init(TNumericLimits<float>::Lowest(), K);

	float MaxRSq = 0.f;
	for (const FVector3f& P : Positions)
	{
		MaxRSq = FMath::Max(MaxRSq, P.SizeSquared());
		for (int32 k = 0; k < K; ++k)
		{
			const float H = FVector3f::DotProduct(P, Out.Directions[k]);
			if (H > Out.Heights[k])
			{
				Out.Heights[k] = H;
			}
		}
	}
	Out.BoundRadius = 1.1f * FMath::Sqrt(MaxRSq);

	return Out;
}
