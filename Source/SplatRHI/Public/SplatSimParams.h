#pragma once

#include "CoreMinimal.h"
#include "ShaderParameterMacros.h"

// Single declaration of the live-tunable simulation knobs, as a global uniform
// buffer ("SplatSim" on the HLSL side).
//
// Authored as individual UPROPERTYs on UReactiveSplatComponent (kept individual so
// the Details panel, per-field tooltips, categories, and Sequencer Setters keep
// working). UReactiveSplatComponent::MakeSimParams() packs them here; the proxy
// mirrors one instance; the view extension uploads it once per frame via
// CreateUniformBufferImmediate and binds it to the four sim passes. Because the
// struct generates *both* the C++ layout and the HLSL `SplatSim` cbuffer, the two
// sides can't silently desync — HLSL referencing a missing member, or C++ setting
// one, is a compile error.
//
// Notes:
//   - Bools are uint32 (HLSL cbuffers have no bool). MakeSimParams writes 0/1.
//   - FadeRate is stored pre-derived (1 / max(FadeDurationSeconds, 0.01)) — the
//     value the shader wants; MakeSimParams does the divide + clamp.
//   - F/K are named FeedRate/KillRate here (the cryptic single letters were unsafe
//     as HLSL identifiers once prefixed). The component UPROPERTYs stay F/K.
//   - bEnableReactionDiffusion (CPU dispatch gate) and InhibitorSeedProbability
//     (CPU spawn seed) are CPU-only; they ride along in the buffer but no shader
//     references them. Harmless.
//
// Scope is the sim knobs only — deliberately NOT here: buffer-sizing params
// (NumSplats, WorldExtent, NumCells, MaxNeighborsPerCell, NumInitialActive — editing
// them recreates the proxy) and vertex-factory viz knobs (SplatScale, bOrientToSurface,
// color ramp — a separate consumer, GetDynamicMeshElements).
//
// UB structs cannot carry C++ default member initializers; MakeDefaultSplatSimParams()
// supplies the defaults for the (defensive, never-hit in practice) null-component path.

// SplatGrowth/Affectors Step (c) Capsule — fixed cap on simultaneous affectors. The
// two arrays (endpoints A and B) ride the SplatSim uniform buffer (no new SRV binding),
// so the cost of unused slots is the upload of 2 × 8 × float4 = 256 bytes; the shader
// [loop]s to NumAffectors and skips the rest. Raise this if the pencil stage needs more;
// HLSL re-derives the array dimension from the struct reflection, so only this number changes.
static constexpr int32 SplatMaxAffectors = 8;

BEGIN_UNIFORM_BUFFER_STRUCT(FSplatSimParams, SPLATRHI_API)
    // Gray-Scott reaction-diffusion.
    SHADER_PARAMETER(uint32, bEnableReactionDiffusion)  // CPU dispatch gate; unread by shaders
    SHADER_PARAMETER(float,  Da)
    SHADER_PARAMETER(float,  Db)
    SHADER_PARAMETER(float,  FeedRate)                  // was F
    SHADER_PARAMETER(float,  KillRate)                  // was K
    SHADER_PARAMETER(float,  RDStepScale)
    SHADER_PARAMETER(float,  InhibitorSeedProbability)  // CPU spawn seed; unread by shaders

    // Runtime SDF — capsule thickness + the three role-split smooth-min knobs
    // (see docs/adr/0001-split-smoothmink-into-three-roles.md). All four values are
    // absolute (sim units = world cm under identity actor scale). The proxy holds
    // the absolute mirror; CVars feeding them are × PLY size fractions, multiplied
    // by the asset bounding radius at proxy-create / live-CVar-change time.
    //   BevelSmoothness     — bake-only smin for the splat-sphere union (SDFBakeCS).
    //                         Changes auto-trigger a re-bake via BakeCVarNames.
    //   JointsSmoothness    — live skeleton smin (SplatBVH.ush + SplatSDF.ush).
    //                         Also feeds the BVH skip-pad estimate and the act-4/5
    //                         skip-distance lower bound (RootDist - BumpRadius - K).
    //   ProjectionBandWidth — FadeConform: Gated Projection/5 projection band half-width kR. Replaces the
    //                         old kR = SmoothMinK · ProjBandReach chain with an
    //                         absolute knob in its own right (no more multiplier).
    SHADER_PARAMETER(float,  BumpRadius)
    SHADER_PARAMETER(float,  BevelSmoothness)
    SHADER_PARAMETER(float,  JointsSmoothness)
    SHADER_PARAMETER(float,  ProjectionBandWidth)

    // Repulsion + adaptive-radius homeostasis.
    SHADER_PARAMETER(float,  RepulsionRadiusBase)
    SHADER_PARAMETER(float,  RepulsionRadiusMin)
    SHADER_PARAMETER(float,  RepulsionRadiusMax)
    SHADER_PARAMETER(float,  TargetNeighborCount)
    SHADER_PARAMETER(float,  RAdaptRate)
    SHADER_PARAMETER(float,  NSmoothRate)
    SHADER_PARAMETER(float,  RepulsionStrength)
    SHADER_PARAMETER(float,  Damping)

    // Covariance / anisotropic shaping.
    SHADER_PARAMETER(float,  SigmaSmoothRate)
    SHADER_PARAMETER(float,  AnisotropyFloor)
    SHADER_PARAMETER(uint32, bVoronoiFillMode)

    // Perf knobs.
    SHADER_PARAMETER(uint32, bWriteNewtonResidual)
    SHADER_PARAMETER(uint32, bReuseSurfaceN)

    // Fade (FadeConform).
    SHADER_PARAMETER(uint32, bEnableFade)
    SHADER_PARAMETER(float,  FadeRate)                  // 1 / max(FadeDurationSeconds, 0.01)

    // SplatGrowth/Affectors Step (c) Capsule — up to SplatMaxAffectors capsule
    // affectors smin'd into the SDFSource==3 union as peers of Vol and Skel.
    // Component-local space: TickComponent reads each AffectorActors[i] world
    // location, applies ComponentTransform.InverseTransformPosition, and packs
    // it here. NumAffectors == 0 is the disabled state and also re-enables the
    // act-4 fast-reject (which is unsafe whenever any affector is live — the
    // SkelLow bound doesn't see the Aff operands).
    //
    // Each affector is a segment AB swept by radius r: Affectors[i] = (A.xyz, r.w)
    // and AffectorsB[i] = (B.xyz, _). The SDF is sdSegment(P,A,B) - r, which
    // degenerates to the sphere length(P-A)-r when B == A (the default — see
    // Affector_Length == 0). Endpoints are absolute (world cm): the proxy takes the
    // actor origin + a trail-length fraction along +X and writes the head A = origin,
    // the tail B = origin - fwd·Len (trailing behind), r = radiusFrac·Ref, where Ref
    // is the smoothness reference length (PLY bounding radius × actor scale).
    // AffectorsB is the motion seam — swapping the tail's source from the authored
    // -X trail to an actual last-frame position is then a single proxy-side change.
    SHADER_PARAMETER(uint32, NumAffectors)
    SHADER_PARAMETER_ARRAY(FVector4f, Affectors, [SplatMaxAffectors])
    SHADER_PARAMETER_ARRAY(FVector4f, AffectorsB, [SplatMaxAffectors])
END_UNIFORM_BUFFER_STRUCT()

// Canonical defaults for the null-component proxy branch (matches the UPROPERTY
// defaults on UReactiveSplatComponent). Defined in SplatSimParams.cpp.
SPLATRHI_API FSplatSimParams MakeDefaultSplatSimParams();
