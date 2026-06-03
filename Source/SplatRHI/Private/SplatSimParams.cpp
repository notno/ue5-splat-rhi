#include "SplatSimParams.h"

// Registers the "SplatSim" uniform buffer with the shader system. The string is the
// name shaders reference its members through (SplatSim.Da, SplatSim.bEnableFade, …).
IMPLEMENT_UNIFORM_BUFFER_STRUCT(FSplatSimParams, "SplatSim");

FSplatSimParams MakeDefaultSplatSimParams()
{
    // Mirrors the UPROPERTY defaults on UReactiveSplatComponent. Only the defensive
    // null-component proxy path uses this; real proxies get MakeSimParams() from a
    // live component. Kept here because UB structs can't carry inline defaults.
    FSplatSimParams P;
    P.bEnableReactionDiffusion = 0u;
    P.Da = 0.16f;
    P.Db = 0.08f;
    P.FeedRate = 0.060f;
    P.KillRate = 0.062f;
    P.RDStepScale = 1.0f;
    P.InhibitorSeedProbability = 0.05f;
    P.BumpRadius = 50.0f;
    // Default 80 cm matches the legacy SmoothMinK default (0.02 × 4000-ish PLY size).
    // The proxy overwrites all three at create / live-CVar-change time with the
    // actual CVar × BoundRadius product.
    P.BevelSmoothness     = 80.0f;
    P.JointsSmoothness    = 80.0f;
    P.ProjectionBandWidth = 80.0f;
    P.RepulsionRadiusBase = 7.5f;
    P.RepulsionRadiusMin = 2.0f;
    P.RepulsionRadiusMax = 25.0f;
    P.TargetNeighborCount = 12.0f;
    P.RAdaptRate = 0.1f;
    P.NSmoothRate = 0.2f;
    P.RepulsionStrength = 50.0f;
    P.Damping = 0.999f;
    P.SigmaSmoothRate = 0.2f;
    P.AnisotropyFloor = 0.2f;
    P.bVoronoiFillMode = 0u;
    P.bWriteNewtonResidual = 0u;
    P.bReuseSurfaceN = 1u;
    P.bEnableFade = 1u;
    P.FadeRate = 1.0f / 2.0f;  // 1 / max(FadeDurationSeconds=2.0, 0.01)
    // SplatGrowth/Affectors Step (c) Capsule — none by default; TickComponent
    // overrides when valid AffectorActors are bound + r.SplatRHI.Affector_Enable is 1.
    P.NumAffectors = 0u;
    for (int32 i = 0; i < SplatMaxAffectors; ++i)
    {
        P.Affectors[i]  = FVector4f(ForceInitToZero);
        P.AffectorsB[i] = FVector4f(ForceInitToZero);
    }
    return P;
}
