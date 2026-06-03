#include "ReactiveSplatViewExtension.h"
#include "ReactiveSplatSceneProxy.h"
#include "SplatSimParams.h"
#include "GlobalShader.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RHICommandList.h"
#include "RHIStaticStates.h"
#include "RenderingThread.h"   // GFrameNumberRenderThread (once-per-frame sim gate)
#include "RHIGPUReadback.h"
#include "ShaderParameterUtils.h"
#include "DataDrivenShaderPlatformInfo.h"
#include "SceneView.h"
#include "ScreenPass.h"
#include "PostProcess/PostProcessMaterialInputs.h"
#include "HAL/IConsoleManager.h"
#include "GPUSort.h"   // SortGPUBuffers — used by Option 3 (SortStrategy=2)

// Per-pass GPU stat declarations. Surface SplatRHI pipeline phases in
// `stat gpu` so we can attribute the postprocess-time cost. Stat-name uniqueness
// is per translation unit; declarations live at file scope, scopes are pushed
// from inside the relevant blocks below.
//   Projection: T3_StaticPipeline lambda (project + cull + indirect-args + sort-pad + bitonic sort).
//   Sort:       DepthMinMax + PairGen + global radix sort + TileBoundary + TileRepack (strategy 2).
//   TileRaster: per-tile compute raster — currently the suspect for the 60 ms postprocess time.
//   Composite:  post-tonemap OVER blend of SplatRT onto scene color.
DECLARE_GPU_STAT_NAMED(SplatRHI_Projection, TEXT("SplatRHI Projection"));
DECLARE_GPU_STAT_NAMED(SplatRHI_Sort,       TEXT("SplatRHI Sort"));
DECLARE_GPU_STAT_NAMED(SplatRHI_TileRaster, TEXT("SplatRHI TileRaster"));
DECLARE_GPU_STAT_NAMED(SplatRHI_Composite,  TEXT("SplatRHI Composite"));

static TAutoConsoleVariable<int32> CVarSplatRHITonemapSpike(
    TEXT("r.SplatRHI.TonemapSpike"),
    0,
    TEXT("Option 3 plumbing gate. ")
    TEXT("If 1, allocates a gamma-space SplatRT and composites it over the post-tonemap ")
    TEXT("scene color via gamma-space OVER. Mode picked by r.SplatRHI.SpikeMode. ")
    TEXT("Default 0 (off, no-op)."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarSplatRHIMaxTilesPerSplatBudget(
    TEXT("r.SplatRHI.MaxTilesPerSplatBudget"),
    16,
    TEXT("Per-splat tile-AABB cap for the Option 3 raster. Each splat's contribution ")
    TEXT("is clamped symmetrically to at most this many tiles. Larger = better visual ")
    TEXT("fidelity for large splats but proportionally more global memory (TileSplatEntries ")
    TEXT("is sized NumSplats * MaxTilesPerSplatBudget * 8 bytes). Default 16 (≈ 4x4 max). ")
    TEXT("For 1.5M splats: 16 -> 192 MB; 32 -> 384 MB; 64 -> 768 MB; 128 -> 1.5 GB."),
    ECVF_RenderThreadSafe);

// AspectClamp (#2): per-splat AABB budget-clamp shape for the tile binning shaders.
static TAutoConsoleVariable<int32> CVarSplatRHIAspectClamp(
    TEXT("r.SplatRHI.AspectClamp"),
    0,
    TEXT("Per-splat AABB budget clamp shape for the tile binning shaders. ")
    TEXT("0 = symmetric square of radius floor((sqrt(Budget)-1)/2) (legacy). ")
    TEXT("1 = aspect-aware rectangle: splits the same Budget by the splat's pixel ")
    TEXT("aspect (sides sx*sy ~ Budget, sx/sy ~ extent ratio, aspect capped to [1/8,8]) ")
    TEXT("so anisotropic splats reach along their long axis instead of being cut to a ")
    TEXT("square - reduces the silhouette staircase / visible-square artifact at no extra ")
    TEXT("memory. Mode 1 also moves the clamp center to the AABB midpoint. Default 0."),
    ECVF_RenderThreadSafe);

// TileSize (#3): pixel edge of one tile / raster workgroup. The raster keeps
// [numthreads(16,16)] and each of the 256 threads strides over a (TileSize/16)^2
// pixel block (inner-block loop), so the tile count drops as TileSize^-2. Larger
// tiles = fewer/bigger workgroups (better occupancy, less dispatch overhead) and
// relieve the single-workgroup prefix scan's 8192-tile ceiling (1440p at 16 is
// ~14400 tiles > 8192), at the cost of longer per-pixel entry lists under the
// uncapped global radix sort. Clamped to a multiple of 16 in [16,64].
static TAutoConsoleVariable<int32> CVarSplatRHITileSize(
    TEXT("r.SplatRHI.TileSize"),
    16,
    TEXT("Tile edge in pixels for the Option 3 raster (one workgroup per tile). ")
    TEXT("Clamped to a multiple of 16 in [16,64]: 16/32/48/64. Default 16 is the ")
    TEXT("byte-identical baseline (1-pixel block loop). Larger reduces tile count ")
    TEXT("(better occupancy, relieves the 8192-tile prefix-scan ceiling at high res) ")
    TEXT("but lengthens per-pixel entry lists under SortStrategy 2. A/B under ")
    TEXT("SortStrategy 2 (global radix); SortStrategy 0 confounds it via the 1024 cap."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarSplatRHISpikeMode(
    TEXT("r.SplatRHI.SpikeMode"),
    0,
    TEXT("What the Option 3 callback writes into SplatRT (only when TonemapSpike=1). ")
    TEXT("0 = test pattern (centered cyan disc; no real data). ")
    TEXT("1 = tile-occupancy heatmap (reads existing Gaussian-raster-pipeline ProjectedData / VisibleIndices, ")
    TEXT("colors each pixel by its tile's splat count). ")
    TEXT("2 = real per-tile Gaussian splat raster (Option 3 ship target — splats appear in SplatRT ")
    TEXT("composited post-tonemap; note the existing scene-color VF draw still runs in parallel ")
    TEXT("until step (h) adds the suppression CVar). ")
    TEXT("Default 0."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarSplatRHISortStrategy(
    TEXT("r.SplatRHI.SortStrategy"),
    0,
    TEXT("Per-tile sort strategy for SpikeMode=2 raster. ")
    TEXT("0 = per-tile SORT_SIZE cap + bitonic sort. Non-deterministic drop at high ")
    TEXT("MaxTilesPerSplatBudget produces a visible grid pattern in dense regions. ")
    TEXT("1 = depth-aware drop (extra histogram + cutoff passes; drops far-most splats first, ")
    TEXT("bucket-aligned across tiles so the discontinuity vanishes). Bounded by depth-slice ")
    TEXT("coverage vs grid-suppression tradeoff — see project hub. ")
    TEXT("2 = global radix sort via UE 5.7 SortGPUBuffers. No per-tile cap, default-correct, ")
    TEXT("sub-millisecond at 1.5M splats x Budget=64. Shipped 2026-05-22. ")
    TEXT("Default 0; r.SplatRHI.RenderMode 1 sets this to 2."),
    ECVF_RenderThreadSafe);

// One-shot mode toggle. `r.SplatRHI.RenderMode 1` is the user-facing way
// to enable the post-tonemap tile-composite pipeline (Option 3 by default);
// `r.SplatRHI.RenderMode 0` returns to the legacy VF-draw path. The four
// underlying CVars stay individually adjustable for fine-tuning after the
// preset has been applied.
static void OnSplatRHIRenderModeChanged(IConsoleVariable* Var)
{
    const int32 Mode = Var->GetInt();
    IConsoleManager& CM = IConsoleManager::Get();

    auto SetIfPresent = [&CM](const TCHAR* Name, int32 Value)
    {
        if (IConsoleVariable* CVar = CM.FindConsoleVariable(Name))
        {
            CVar->Set(Value, ECVF_SetByConsole);
        }
    };

    if (Mode == 1)
    {
        // Tile-composite ON: post-tonemap raster + suppress legacy draw + Option 3 sort.
        SetIfPresent(TEXT("r.SplatRHI.TonemapSpike"),         1);
        SetIfPresent(TEXT("r.SplatRHI.SpikeMode"),            2);
        SetIfPresent(TEXT("r.SplatRHI.SuppressOriginalDraw"), 1);
        SetIfPresent(TEXT("r.SplatRHI.SortStrategy"),         2);
    }
    else
    {
        // Legacy VF-draw path. Disable the tonemap callback and the suppression.
        // SpikeMode / SortStrategy don't matter while TonemapSpike==0.
        SetIfPresent(TEXT("r.SplatRHI.TonemapSpike"),         0);
        SetIfPresent(TEXT("r.SplatRHI.SuppressOriginalDraw"), 0);
    }
}

static TAutoConsoleVariable<int32> CVarSplatRHIRenderMode(
    TEXT("r.SplatRHI.RenderMode"),
    0,
    TEXT("One-shot toggle between the two SplatRHI render pipelines. ")
    TEXT("0 = legacy: existing vertex-factory scene-color draw (default). ")
    TEXT("1 = tile composite: post-tonemap RT + suppress original + Option 3 ")
    TEXT("(global radix sort, no per-tile cap, depth-correct front-to-back). ")
    TEXT("Sets the underlying r.SplatRHI.TonemapSpike, r.SplatRHI.SpikeMode, ")
    TEXT("r.SplatRHI.SuppressOriginalDraw, r.SplatRHI.SortStrategy in concert. ")
    TEXT("Those CVars remain individually adjustable after the preset applies."),
    FConsoleVariableDelegate::CreateStatic(&OnSplatRHIRenderModeChanged),
    ECVF_RenderThreadSafe);

// Option 3 raster scene-geometry occlusion (step f). Samples UE scene depth
// inside the per-tile raster CS and attenuates per-splat contributions against
// opaque world geometry. Independent of sort strategy; works for SortStrategy 0/1/2.
//   0 = off (splats always overlay scene; legacy Option 3 behavior).
//   1 = soft (default): CDF-erf occlusion — each splat's depth distribution is
//       a 1D Gaussian with σ = view-space σ_z (computed in SplatProjectCS.usf
//       as the (z,z) element of Σ_view). Alpha is multiplied by the Gaussian
//       CDF Φ((z_scene − z_splat) / σ_z), giving smooth occlusion for splats
//       straddling opaque surfaces.
//   2 = visualize: bypass raster, write 1/depth-encoded scene depth to SplatRT.r
//       as a binding-sanity check (near = bright red, far/sky = dim).
//   3 = hard cutoff (legacy, A/B): binary discard when splatDepth > sceneDepth.
//       Pre-mode-1 behavior. Available for visual comparison against the soft path.
static TAutoConsoleVariable<int32> CVarSplatRHISceneDepthGate(
    TEXT("r.SplatRHI.SceneDepthGate"),
    1,
    TEXT("Option 3 raster scene-depth occlusion. ")
    TEXT("0 = off (splats overlay scene). ")
    TEXT("1 = soft CDF-erf (per-splat Gaussian-CDF attenuation; default). ")
    TEXT("2 = visualize (write linearized scene depth to SplatRT). ")
    TEXT("3 = hard cutoff (legacy A/B reference; binary discard at splat center)."),
    ECVF_RenderThreadSafe);

// Debug clamp on the maximum SH band evaluated in the projection pass.
// Separates "is the violet from higher-band ringing?" from "is it from the
// SHBasisInverse rotation?" — degree-0 strips view-dependence entirely;
// stepping back through 1→2→3 reveals which band introduces it.
// Effective degree = min(this, HasSHRest ? 3 : 0), so assets without f_rest_*
// are unaffected.
static TAutoConsoleVariable<int32> CVarSplatRHISHMaxDegree(
    TEXT("r.SplatRHI.SHMaxDegree"),
    3,
    TEXT("Max SH band evaluated in the splat projection pass (0..3). ")
    TEXT("0 = DC only (flat per-splat color, no view-dependence). ")
    TEXT("1 = + degree-1. 2 = + degree-2. 3 = + degree-3 (full Kerbl; default). ")
    TEXT("Diagnostic for view-dependent color artifacts (cavity violet etc.)."),
    ECVF_RenderThreadSafe);

// Debug viz for the per-channel SH eval post-processing (offset, clamp).
// Test: does the rim violet at SHMaxDegree=0 come from per-channel
// max(0.0, ...) interacting with an asymmetric f_dc (R more negative than
// G/B), or is it baked into the trained data?
static TAutoConsoleVariable<int32> CVarSplatRHISHDebug(
    TEXT("r.SplatRHI.SHDebug"),
    0,
    TEXT("Debug viz on the per-channel SH eval before premultiply. ")
    TEXT("0 = normal Kerbl: max(0, SH_eval + 0.5) per channel (default). ")
    TEXT("1 = no clamp: (SH_eval + 0.5) — lets negative channels through. ")
    TEXT("2 = signed viz: (SH_eval * 0.5 + 0.5) — 0.5 = zero eval, ")
    TEXT("bright = positive, dark = negative; shows sign spatially."),
    ECVF_RenderThreadSafe);

// SplatGrowth/PLYHull — route the Newton-projection SDF for static-asset (PLY)
// proxies through the convex-hull support-function SDF instead of the skeleton
// SDF. No effect on non-static-asset proxies (ConvexHullK = 0 there → SDF_AT
// falls through to the existing skeleton path even with this set).
static TAutoConsoleVariable<int32> CVarSplatRHIConvexHullTest(
    TEXT("r.SplatRHI.ConvexHullTest"),
    0,
    TEXT("0 = skeleton SDF (default). 1 = convex-hull SDF for PLY proxies. ")
    TEXT("Static-asset proxies only — no-op on procedural-growth proxies."),
    ECVF_RenderThreadSafe);

// SplatGrowth/PLYHull-Step-c — promote static-asset proxies to the full sim
// pipeline (Clear/Bin/RD/Repulsion) so their splats run RepulsionCS and
// Newton-project onto whichever SDF is active. Pair with ConvexHullTest=1 to
// see the strawberry's splats collapse onto its convex hull each frame. Loses
// the Gaussian raster pipeline's SH render path while active — splats render via standard VF mesh-batch.
// Kickstart of the "PLY-splats-as-particles" path; expect adjacent surprises.
static TAutoConsoleVariable<int32> CVarSplatRHIConvexHullTestPromoteStaticSplats(
    TEXT("r.SplatRHI.ConvexHullTest_PromoteStaticSplats"),
    0,
    TEXT("0 = static-asset proxies use Gaussian raster pipeline render only (default). ")
    TEXT("1 = also run the full sim pipeline on them (RepulsionCS Newton onto active SDF)."),
    ECVF_RenderThreadSafe);

// SplatGrowth/FadeConform — conform pacing. The Newton re-projection in RepulsionCS
// is a hard per-frame snap onto the iso-surface (DeltaTime-independent), so an
// interior splat reaches the surface in a few frames — too fast to watch. This caps
// the per-frame Newton displacement to ConformSpeed*DeltaTime (units/sec) on the
// baked-volume path (SDFSource==2) so the bloom-and-conform animates. Default sized
// so a ~400-unit strawberry-extent march takes ~3s; <= 0 disables (instant snap).
static TAutoConsoleVariable<float> CVarSplatRHIConformSpeed(
    TEXT("r.SplatRHI.ConformSpeed"),
    140.0f,
    TEXT("Max conform march speed in sim units/second for promoted PLY splats on the ")
    TEXT("baked sphere-union SDF (SDFSource==2). Caps per-frame Newton displacement so ")
    TEXT("the conform animates instead of snapping. ~140 => ~3s over a 400-unit extent. ")
    TEXT("<= 0 disables pacing (original instant snap). No effect on the skeleton SDF path."),
    ECVF_RenderThreadSafe);

// SplatGrowth/FadeConform FadeConform: Gated Projection — Gated Falloff Projection. On the static union path
// (SDFSource==3), promoted-PLY splats hold their EXACT original position until the
// growing skeleton reaches them, then lerp a falloff-controlled fraction toward the
// smin(volume,skeleton) surface — t = smoothstep(+kR,-kR, Skel-Vol)^p, kR =
// SplatSim.ProjectionBandWidth (driven by r.SplatRHI.ProjectionBandWidth). Master
// toggle default OFF so act-3 immediate-conform is unchanged until opted in.
// "How fast" reuses r.SplatRHI.ConformSpeed.
static TAutoConsoleVariable<int32> CVarSplatRHIGatedProjection(
    TEXT("r.SplatRHI.GatedProjection"),
    0,
    TEXT("1 = gated falloff projection on the static union path (SDFSource==3): splats hold ")
    TEXT("their original PLY position until the growing skeleton reaches them, then lerp toward ")
    TEXT("smin(volume,skeleton) by falloff(Skel-Vol). 0 = act-3 immediate conform."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarSplatRHIProjFalloffExp(
    TEXT("r.SplatRHI.ProjFalloffExp"),
    1.0f,
    TEXT("Gated-projection falloff curve exponent p: t = smoothstep(+kR,-kR,g)^p. >1 keeps splats ")
    TEXT("near home longer then releases faster as the branch envelops them; <1 lifts early. Default 1."),
    ECVF_RenderThreadSafe);

// SplatGrowth FadeConform: Branch Coverage — Branch Coverage appearance pass shape knobs. Replaces the
// Phase-1 debug-flat BranchSplatSigma with two-knob anisotropic sizing sourced at
// activation time. BaseSize is the base sigma as a fraction of the asset bounding
// radius (× PLY size); Anisotropy is the along-tangent / radial ratio (>=1 means
// the splat is longer along its tube than across). Local rotation written at
// activation aligns local +X with the activating edge's tangent, so Scales.x is
// the along-tangent extent.
static TAutoConsoleVariable<float> CVarSplatRHIBranchBaseSize(
    TEXT("r.SplatRHI.Branch.BaseSize"),
    0.01f,
    TEXT("Up = bigger branch splats; down = smaller. Base sigma as a fraction of the asset bounding radius (× PLY size). Sampled at activation; current value applies only to splats activated after a change."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarSplatRHIBranchAnisotropy(
    TEXT("r.SplatRHI.Branch.Anisotropy"),
    1.5f,
    TEXT("Up = branch splats stretch further along their tube; 1.0 = isotropic (round). Ratio of along-tangent extent to radial extent. Clamped to >=1e-3 at use site. Sampled at activation."),
    ECVF_RenderThreadSafe);

// SplatGrowth FadeConform: Branch Coverage — Branch Coverage appearance pass, Phase 2B jitter knobs.
// Position-keyed 3D value noise sampled in SplatProjectCS perturbs the activation-
// baked Scales / Rotations on a per-frame basis (so already-active splats also
// respond to live tweaks). Gated on idx >= BranchSplatStart — PLY splats are never
// jittered; their captured covariance stays untouched.
static TAutoConsoleVariable<float> CVarSplatRHIBranchNoiseFrequency(
    TEXT("r.SplatRHI.Branch.NoiseFrequency"),
    0.05f,
    TEXT("Spatial cycles per world cm of the branch-splat noise field. Up = finer noise (one bump every few cm); down = broader patches (one bump every meter). Sampled at the splat's local position."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarSplatRHIBranchSizeJitter(
    TEXT("r.SplatRHI.Branch.SizeJitter"),
    0.0f,
    TEXT("Up = noisier branch splat sizes; 0 = uniform per Branch.BaseSize. Multiplies sigma by (1 + Jitter·noise), where noise ∈ [-1,1]. Range [0,1]. Applies live to every frame, every branch splat."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarSplatRHIBranchTiltJitter(
    TEXT("r.SplatRHI.Branch.TiltJitter"),
    0.0f,
    TEXT("Up = branch splats wobble harder off their tangent; 0 = locked to edge tangent. Max tilt angle = Jitter·π/4 (45°) around an axis perpendicular to the tangent. Range [0,1]. Applies live."),
    ECVF_RenderThreadSafe);

// SplatGrowth/FadeConform FadeConform: Branch Coverage — Branch Coverage appearance pass.
// Mode CVar selects the per-branch-splat DC color source. BranchInheritColorCS
// populates the inherited-color buffer as splats activate; RepulsionCS routes the
// final write through ResolveBranchSplatDC() based on this mode.
//   0 = magenta diagnostic (default; preserves pre-appearance-pass behaviour)
//   1 = berry-flesh inherit (nearest-PLY DC sampled at activation)
//   2 = stem palette (r.SplatRHI.StemColor.{R,G,B} broadcast)
//   3 = Vol-driven lerp from inherited at the berry skin to stem palette outside;
//       transition distance set by r.SplatRHI.BranchColorTransitionDist.
static TAutoConsoleVariable<int32> CVarSplatRHIBranchColorMode(
    TEXT("r.SplatRHI.BranchColorMode"),
    0,
    TEXT("Branch-coverage (FadeConform: Branch Coverage) appearance-pass color source. ")
    TEXT("0 = magenta debug (default). 1 = inherited nearest-PLY DC. 2 = stem palette. ")
    TEXT("3 = lerp(inherited, stem, saturate(Vol/TransitionDist))."),
    ECVF_RenderThreadSafe);

// Stem palette in raw Kerbl f_dc encoding (decoded by VF as 0.5 + SH_C0*f_dc).
// To pick a target RGB visually, solve back: f_dc = (rgb - 0.5) / SH_C0, where
// SH_C0 ~ 0.282095. Defaults give a muted desaturated green; tweak live.
static TAutoConsoleVariable<float> CVarSplatRHIStemColorR(
    TEXT("r.SplatRHI.StemColor.R"),
    -0.886f,  // → ~0.25 decoded; muted
    TEXT("Stem palette R in raw Kerbl f_dc encoding (FadeConform: Branch Coverage BranchColorMode 2/3). ")
    TEXT("Decoded RGB = 0.5 + 0.282095 * f_dc."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarSplatRHIStemColorG(
    TEXT("r.SplatRHI.StemColor.G"),
    -0.354f,  // → ~0.40 decoded
    TEXT("Stem palette G in raw Kerbl f_dc encoding."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarSplatRHIStemColorB(
    TEXT("r.SplatRHI.StemColor.B"),
    -1.063f,  // → ~0.20 decoded
    TEXT("Stem palette B in raw Kerbl f_dc encoding."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarSplatRHIBranchColorTransitionDist(
    TEXT("r.SplatRHI.BranchColorTransitionDist"),
    5.0f,
    TEXT("World-units distance over which BranchColorMode 3 lerps from inherited (berry-skin) ")
    TEXT("to stem palette as a branch splat moves outward from the berry (Vol > 0). ")
    TEXT("Smaller = sharper transition; ~2× ProjectionBandWidth is a sane starting eyeball."),
    ECVF_RenderThreadSafe);

// SplatGrowth/FadeConform — falloff-gated Lomas repulsion. Master toggle that
// unifies FadeConform: Gated Projection and FadeConform: Branch Coverage into a
// single continuous mechanism: a pre-pass computes per-splat Engagement in [0,1]
// from the smin band falloff, and RepulsionCS routes every splat through the
// cell sweep + Newton with each pair contribution and the per-splat displacement
// scaled by that Engagement. Pristine PLY splats (Engagement=0) stay put;
// splats fully on the smin surface get full Lomas spacing. The "engagement"
// here is just the same falloff-gate value Gated Projection uses for its lerp t
// — pulled out into a buffer so the cell sweep can read it pairwise. Default 0
// preserves the deterministic Gated-Projection + static-per-splat behavior.
static TAutoConsoleVariable<int32> CVarSplatRHIFalloffGatedRepulsion(
    TEXT("r.SplatRHI.FalloffGatedRepulsion"),
    0,
    TEXT("0 = deterministic FadeConform: Gated Projection lerp + static-per-splat ")
    TEXT("FadeConform: Branch Coverage path (default). 1 = falloff-gated Lomas — every splat ")
    TEXT("participates in the repulsion sweep with its contribution scaled by the same ")
    TEXT("smin-band falloff Gated Projection uses for its lerp t. Uses the same ")
    TEXT("ProjFalloffExp / ProjectionBandWidth knobs; no new tuning surface."),
    ECVF_RenderThreadSafe);

// SplatGrowth/Affectors Step (b) Sphere N — up to SplatMaxAffectors sphere affectors
// smin'd into the SDFSource==3 union as peers of Vol + Skel. Master enable + radius
// live here; the actors that drive the affector positions are the AffectorActors
// UPROPERTY (array) on UReactiveSplatComponent. Both CVars are read game-thread inside
// TickComponent and pushed to the proxy via ENQUEUE_RENDER_COMMAND(SplatRHI_UpdateAffectors).
// Live; no proxy recreate.
static TAutoConsoleVariable<int32> CVarSplatRHIAffectorEnable(
    TEXT("r.SplatRHI.Affector_Enable"),
    0,
    TEXT("0 = no affectors (default). 1 = smin each bound AffectorActors entry into the ")
    TEXT("act-4 union as a sphere primitive. Requires the act-4 stack (GatedProjection ")
    TEXT("+ SDFUnion + a baked volume) and at least one actor in AffectorActors on the ")
    TEXT("component. Per-affector radius comes from r.SplatRHI.Affector_Radius (× PLY size) ")
    TEXT("× the actor's transform scale."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarSplatRHIAffectorRadius(
    TEXT("r.SplatRHI.Affector_Radius"),
    0.1f,
    TEXT("Sphere affector radius as a fraction of the asset bounding radius (× PLY size). ")
    TEXT("Up = bigger bulge; down = pinprick. Multiplied by the proxy's reference length ")
    TEXT("at use site so the absolute world-cm value tracks the asset's scale."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarSplatRHIAffectorLength(
    TEXT("r.SplatRHI.Affector_Length"),
    0.0f,
    TEXT("Capsule affector trail length as a fraction of the asset bounding radius ")
    TEXT("(× PLY size). The capsule head sits at the affector actor's origin and the ")
    TEXT("tail trails behind it along -X (opposite forward). 0 (default) = zero-length ")
    TEXT("segment = sphere (Affector_Radius unchanged). Up = longer trail. Multiplied ")
    TEXT("by the proxy's reference length × the actor's transform scale, then resolved ")
    TEXT("to endpoints A = origin, B = origin - fwd·Len."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarSplatRHIAffectorDebugMesh(
    TEXT("r.SplatRHI.Affector_DebugMesh"),
    0,
    TEXT("0 = no overlay (default). 1 = draw an orange wireframe capsule between the ")
    TEXT("affector's segment endpoints, sized to Affector_Radius/_Length, so you can ")
    TEXT("see the operand even when the bulge is faint or below the skin."),
    ECVF_RenderThreadSafe);

// SplatGrowth/FadeConform branch-out — union the baked berry volume with the skeleton
// SDF (SDFSource=3 = smin(volume, skeleton)) instead of the volume alone (SDFSource=2).
// The berry stays the floor surface; the seed/growing skeleton adds branches that
// fillet out of the skin. Requires a baked volume AND a skeleton present; otherwise
// falls back to the volume-only / skeleton paths. Off by default.
static TAutoConsoleVariable<int32> CVarSplatRHISDFUnion(
    TEXT("r.SplatRHI.SDFUnion"),
    0,
    TEXT("0 = baked volume alone when present (SDFSource 2, default). 1 = union the volume ")
    TEXT("with the skeleton SDF (SDFSource 3, smin) so the seed/growing skeleton adds branches ")
    TEXT("out of the berry surface. No-op without both a baked volume and skeleton edges."),
    ECVF_RenderThreadSafe);

// Stylized-rendering toy. Deliberately mis-reads the Kerbl per-channel-flattened
// f_rest layout to produce characteristic chromatic / dichroic looks. Originated
// in the 2026-05-21 strawberry/fly color debug: an Interleaved misread surfaces
// as rainbow-speckle iridescence. Modes worth keeping as art-direction levers.
static TAutoConsoleVariable<int32> CVarSplatRHISHPermutation(
    TEXT("r.SplatRHI.SHPermutation"),
    0,
    TEXT("f_rest load-time permutation in the projection pass (0..5). ")
    TEXT("0 = Canonical Kerbl per-channel-flattened (correct; default). ")
    TEXT("1 = Interleaved (3*k + {R,G,B}) — the original strawberry bug; rainbow chroma speckle. ")
    TEXT("2 = Random per-frame Wang-hashed shuffle — chaotic glitch. ")
    TEXT("3 = ChannelSwap (R↔B). ")
    TEXT("4 = ReverseSH (flip the 15 coefs within each channel). ")
    TEXT("5 = ChannelShift (channel offset rotates with coef index; view-dependent hue rotation)."),
    ECVF_RenderThreadSafe);

// Post-eval color transforms. Two families in one CVar (mutually exclusive):
// stylized view-driven hue (1..5) and gamma-uncorrection comparison (6..7).
// Composes with SHPermutation (load-time) and SHDebug (offset/clamp ladder).
// Layered on top of SHVolumeXform (position-driven volumetric).
static TAutoConsoleVariable<int32> CVarSplatRHISHColorXform(
    TEXT("r.SplatRHI.SHColorXform"),
    0,
    TEXT("Post-eval color transform on per-splat RGB (0..7). ")
    TEXT("0 = None (default). ")
    TEXT("1 = Iridescent — view-direction-driven luma-preserving hue rotation (oil-slick). ")
    TEXT("2 = ChromAb — per-channel 120°-phased angular modulation (color-fringed). ")
    TEXT("3 = Solarize — invert any premultiplied channel above 0.5 (anti-highlights). ")
    TEXT("4 = WaveColor — hue rotated by sin(dot(worldPos, k) + time); animated 3D rainbow. ")
    TEXT("5 = NegSHFlip — mirror channel where the raw SH eval was negative; ")
    TEXT("reveals SH zero-crossing surfaces as sharp color edges otherwise clamped away. ")
    TEXT("6 = Cheap2 — gamma uncorrection via c*c (classic gamma-2.0 approximation). ")
    TEXT("7 = PiecewiseSRGB — exact sRGB inverse OETF (true linear-space conversion). ")
    TEXT("Modes 6/7 are alternatives to a post-process Midtones Gamma — toggle to compare ")
    TEXT("runtime shader-side gamma uncorrection vs. grading-side."),
    ECVF_RenderThreadSafe);

// Position-driven volumetric color animation. Applied BEFORE SHColorXform.
// Couples with 3DGS subsurface-like depth integration through opacity.
static TAutoConsoleVariable<int32> CVarSplatRHISHVolumeXform(
    TEXT("r.SplatRHI.SHVolumeXform"),
    0,
    TEXT("Position-driven volumetric color animation on per-splat RGB (0..4). ")
    TEXT("0 = None (default). ")
    TEXT("1 = RadialPulse — sinusoidal wave emanating from asset origin; heartbeat aesthetic. ")
    TEXT("2 = LavaLamp — 3D value-noise field drifting upward; slow organic color drift. ")
    TEXT("3 = AnisotropicFlow — vertical color sweep along asset +Z; plane-wave through asset. ")
    TEXT("4 = FresnelInsideOut — near-side / far-side phase split via dot(view, radial); ")
    TEXT("exploits SSS-like depth integration to surface far-side hue through near-side splats. ")
    TEXT("Composes with SHColorXform (which layers view-driven effects on top)."),
    ECVF_RenderThreadSafe);

// Strength scaler for SHColorXform stylized modes (1..5), all SHVolumeXform modes,
// and all SHBandMod modes. Useful range typically 0.0 .. 3.0. Push UP when a
// downstream Midtones Gamma < 1 in a post-process volume crushes midtones (the
// visible-after-grading sweet spot shifts up; more modulation depth is needed).
static TAutoConsoleVariable<float> CVarSplatRHISHColorXformStrength(
    TEXT("r.SplatRHI.SHColorXformStrength"),
    1.0f,
    TEXT("Strength multiplier for SHColorXform stylized modes (1..5), all SHVolumeXform modes, ")
    TEXT("and all SHBandMod modes. Default 1.0. Range typically 0..3. Push up when downstream ")
    TEXT("PP-volume Midtones Gamma crushes midtones. ")
    TEXT("Gamma-uncorrection modes (SHColorXform 6..7) ignore this CVar — analytical transforms."),
    ECVF_RenderThreadSafe);

// Per-band SH amplitude modulation. The only xform that operates INSIDE the SH eval —
// changes the splat's view-dependent appearance pattern over time, not just its color.
static TAutoConsoleVariable<int32> CVarSplatRHISHBandMod(
    TEXT("r.SplatRHI.SHBandMod"),
    0,
    TEXT("Per-band SH amplitude modulation (0..6). Animates which SH bands contribute. ")
    TEXT("0 = None (default). ")
    TEXT("1 = PulseHighlights — degree-3 (specular) amplitude pulses sin(2t). ")
    TEXT("2 = BreatheBaseLight — degree-1 (directional gradient) amplitude breathes sin(t). ")
    TEXT("3 = SequentialBands — degrees 1/2/3 oscillate 120° out of phase. ")
    TEXT("4 = VerticalBandSweep — bands modulated by sin(posLocal.z·k - t + bandPhase). ")
    TEXT("5 = RippleFromCore — bands modulated by sin(|posLocal|·k - t + bandPhase). ")
    TEXT("6 = ContinuousDegreeSweep — effective degree d = 1.5 + 1.5·sin(t); bands fade in/out. ")
    TEXT("SHXformStrength lerps identity → mode."),
    ECVF_RenderThreadSafe);

// Diagnostic: surface PairGen's runtime TotalPairCount[0] so we can compare it
// against MaxPairCount (= NumSplats * MaxTilesPerSplatBudget). The ratio tells
// us whether the radix sort is wasting work on sentinel-filled empty slots
// (Fix A candidate) or whether actual coverage is close to budget.
//
// Single-slot async readback. Sample cadence is naturally throttled by GPU
// readback latency (~2-3 frames); a 1s log throttle on top keeps the output
// log readable when the CVar is left on for a multi-second tuning session.
static TAutoConsoleVariable<int32> CVarSplatRHIPrintPairCount(
    TEXT("r.SplatRHI.PrintPairCount"),
    0,
    TEXT("Diagnostic. If 1, asynchronously reads back PairGen's TotalPairCount[0] ")
    TEXT("and logs actual-vs-MaxPairCount once per second. Used to evaluate whether ")
    TEXT("r.SplatRHI.MaxTilesPerSplatBudget is over-allocated relative to actual ")
    TEXT("pair coverage. Active only in the SortStrategy=2 global-radix path."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarSplatRHILogNeighborGridDrops(
    TEXT("r.SplatRHI.LogNeighborGridDrops"),
    0,
    TEXT("Diagnostic. If 1, logs a per-readback warning when NeighborGridBin drops ")
    TEXT("particle bin-insertions (cell overflow past MaxNeighborsPerCell). Off by ")
    TEXT("default to avoid per-frame log spam. The drop count is mirrored to the ")
    TEXT("proxy for the HUD regardless of this CVar; it gates only the log line."),
    ECVF_RenderThreadSafe);

// Fix A — sort only the actual TotalPairCount[0] (plus safety margin) instead
// of the full MaxPairCount-sized buffer. Uses the same async readback as the
// diagnostic above; readback is always active in the global-radix-sort branch,
// the two CVars below gate only what we DO with the value.
//
// SortActualCount = 0 (legacy): sort whole MaxPairCount. Safe, slow.
// SortActualCount = 1 (Fix A): SortCount = clamp(LastValue * Multiplier, 1024, MaxPairCount).
//                              Lags by ~1 frame against the GPU readback; multiplier
//                              absorbs single-frame pair-count spikes (camera moves).
//                              Also skips sort + boundary + repack entirely when
//                              LastValue == 0 (camera looking away from splats).
static TAutoConsoleVariable<int32> CVarSplatRHISortActualCount(
    TEXT("r.SplatRHI.SortActualCount"),
    1,
    TEXT("Fix A: sort only the actual TotalPairCount[0] (with safety multiplier) ")
    TEXT("instead of the full MaxPairCount-sized buffer. Reads PairGen's atomic ")
    TEXT("counter back via an async GPU buffer readback, lagged by ~1 frame. ")
    TEXT("0 = off (sort the whole MaxPairCount buffer; legacy). ")
    TEXT("1 = on (default; SortCount = clamp(max(LastValue, RecentPeak) * Multiplier, ")
    TEXT("1024, MaxPairCount), using RecentPeak as the floor so look-back frames after ")
    TEXT("a camera pan are always covered without 1-frame stutter)."),
    ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarSplatRHISortSafetyMultiplier(
    TEXT("r.SplatRHI.SortSafetyMultiplier"),
    2.0f,
    TEXT("Headroom multiplier applied to the last-frame PairGen readback when ")
    TEXT("r.SplatRHI.SortActualCount=1. Higher = more resilient to sudden pair ")
    TEXT("count spikes from camera moves, but wastes more sort work. Default 2.0; ")
    TEXT("clamped to [1.0, 8.0] at use site."),
    ECVF_RenderThreadSafe);

// ReadbackAlloc (#1): size the Global Radix slot-space buffers to a readback-driven
// estimate instead of the worst-case NumSplats*Budget. Reuses the SortActualCount
// readback (GSplatRHIPairCountLastValue / RecentPeak) below.
static TAutoConsoleVariable<int32> CVarSplatRHIReadbackAlloc(
    TEXT("r.SplatRHI.ReadbackAlloc"),
    0,
    TEXT("Global Radix sort (SortStrategy 2) only. 0 = size the slot-space buffers ")
    TEXT("(TileSplatEntries + the four radix Key/Value buffers) to the worst case ")
    TEXT("NumSplats*Budget (legacy). 1 = size them to a readback-driven estimate ")
    TEXT("clamp(max(LastPairCount, RecentPeak) * SortSafetyMultiplier, 1024, worstcase), ")
    TEXT("reusing the SortActualCount readback. Safe because PairGen and TileRepack drop ")
    TEXT("overflow (an under-allocated frame degrades to dropped pairs, never an OOB ")
    TEXT("write). Bitonic Cap / Depth Drop keep worst-case sizing (no global write clamp). ")
    TEXT("Default 0."),
    ECVF_RenderThreadSafe);

// Legacy-raster bitonic depth sort toggle. File-scope so the panel sees it at
// startup (it was a static-local inside the render function previously, which
// only registered after the first render pass executed).
static TAutoConsoleVariable<int32> CVarSplatRHIGaussianRasterSort(
    TEXT("r.SplatRHI.GaussianRasterSort"),
    1,
    TEXT("Legacy raster only. 0 = skip bitonic depth sort (renders in cull-output order = identity idx). 1 = sort by depth (default)."),
    ECVF_RenderThreadSafe);

// Render-thread-only state for the pair-count readback. File-scope statics so
// they persist across View Extension setup invocations without needing a
// member on the extension class.
//
// GSplatRHIPersistentTotalPairCount is a pooled FRDGPooledBuffer for
// TotalPairCount[0]. Persistent (not RDG-transient) so we can EnqueueCopy on
// the immediate command list outside any RDG pass — the AddEnqueueCopyPass and
// custom-AddPass routes both got bucketed into RDG SetupParallelExecute and
// hit an IsCompleted() assert in FTaskBase::~FTaskBase from the internal
// sync-point race in FRHIGPUBufferReadback::EnqueueCopy. Lifting the readback
// out of any RDG-managed pass eliminates the race.
//
// GSplatRHIPairCountLastValue starts at the sentinel 0xFFFFFFFF, meaning "no
// readback has completed yet — fall back to MaxPairCount."
// GSplatRHIPairCountRecentPeak is the historical max of all readback values
// seen so far (no decay): used as the SortCount floor when LastValue=0 (camera
// looking away), so a look-back frame's PairGen output is always covered by
// the sort range — eliminating the 1-frame-lag tearing/lag that a zero-count
// skip would otherwise produce.
static TRefCountPtr<FRDGPooledBuffer> GSplatRHIPersistentTotalPairCount;
static TUniquePtr<FRHIGPUBufferReadback> GSplatRHIPairCountReadback;
static bool   GSplatRHIPairCountReadbackInFlight = false;
static double GSplatRHIPairCountLastLogTime = 0.0;
static uint32 GSplatRHIPairCountLastValue = 0xFFFFFFFFu;
static uint32 GSplatRHIPairCountRecentPeak = 0u;

// SphereUnion Step (b.5) diagnostic: one-shot readback of the baked SDF volume to
// tell a degenerate (constant / all-NaN / all-zero) bake apart from a valid field.
// Armed by r.SplatRHI.DebugSDFVolumeReadback; logs min/max/mean/NaN/zero over a
// strided sample, then idles until the CVar is toggled off→on again. Uses the
// immediate-list EnqueueCopy shape (outside any RDG pass) that escaped the
// FRHIGPUBufferReadback parallel-execute race — see GSplatRHIPairCountReadback.
static TUniquePtr<FRHIGPUBufferReadback> GSplatRHISDFVolumeReadback;
static int32  GSplatRHISDFVolumeReadbackState = 0;   // 0 idle, 1 in-flight, 2 done
static uint32 GSplatRHISDFVolumeReadbackBytes = 0;
static TAutoConsoleVariable<int32> CVarSplatRHIDebugSDFVolumeReadback(
    TEXT("r.SplatRHI.DebugSDFVolumeReadback"),
    0,
    TEXT("Diagnostic. 1 = read back the baked SphereUnion SDF volume once and log "
         "min/max/mean/NaN-count/zero-count over a strided sample (distinguishes a "
         "degenerate constant/NaN bake from a valid field). Toggle off→on to re-run."),
    ECVF_RenderThreadSafe);

// Per-tile depth-histogram bucket count for SortStrategy=1.
// This is the ONLY place NUM_BUCKETS is set — it's pushed to all three shaders
// (TileHistogram, TileCutoff, TileAssign with KEEP_THRESHOLD_GATE=1) via
// ModifyCompilationEnvironment SetDefine, which overrides any #define in the .usf.
//
// Tuning trade-off (no sweet spot — Option 2 is inherently bounded here):
//   - Finer buckets → narrower per-K variance, less visible grid, BUT thinner
//     kept depth slice per tile. At 256 buckets a tile's splats spread across
//     ~8-10 buckets, the cutoff keeps just the closest one (≈1/8 of depth
//     range), and broad-surface splat accumulation collapses → black interior
//     with only silhouette/specular glints.
//   - Coarser buckets → broader kept slice (proper surface coverage), BUT
//     coarser K-variance, more visible tile-boundary grid.
// 64 is empirically the broadest setting that still respects depth ordering
// for typical 3DGS scenes (~1.5M splats, ~5K tiles, ~15K entries/tile).
//
// To eliminate the grid entirely, move to Option 3 (global radix sort) — no
// per-tile clamp, fully deterministic per-pixel ordering.
//
// Memory cost: NumTiles * NUM_BUCKETS * 4 bytes per histogram (transient per-frame).
// 5000 tiles × 64 buckets × 4 B = 1.25 MB. Cheap.
static constexpr int32 GSplatTileHistogramBuckets = 64;

DEFINE_LOG_CATEGORY_STATIC(LogSplatRHIDiag, Log, All);


// Option 3 radix-sort pass parameters. RDG_BUFFER_ACCESS declares each pair
// buffer at UAVCompute mode — RDG transitions them in before the pass and
// trusts the pass to leave them in UAVCompute on exit. SortGPUBuffers does
// its own internal UAV<->SRV transitions across its 8 radix sub-passes; the
// lambda issues a final normalizing transition to UAVCompute to match
// RDG's declared post-state. (UseExternalAccessMode is the alternate
// pattern but only accepts read-only modes — UAVCompute is rejected.)
BEGIN_SHADER_PARAMETER_STRUCT(FSplatRadixSortPassParams, )
    RDG_BUFFER_ACCESS(KeyBufA,   ERHIAccess::UAVCompute)
    RDG_BUFFER_ACCESS(KeyBufB,   ERHIAccess::UAVCompute)
    RDG_BUFFER_ACCESS(ValueBufA, ERHIAccess::UAVCompute)
    RDG_BUFFER_ACCESS(ValueBufB, ERHIAccess::UAVCompute)
END_SHADER_PARAMETER_STRUCT()

namespace ReactiveSplat
{
    static TArray<FReactiveSplatSceneProxy*> GActiveProxies;

    void RegisterProxy_RenderThread(FReactiveSplatSceneProxy* Proxy)
    {
        check(IsInRenderingThread());
        GActiveProxies.AddUnique(Proxy);
    }

    void UnregisterProxy_RenderThread(FReactiveSplatSceneProxy* Proxy)
    {
        check(IsInRenderingThread());
        GActiveProxies.RemoveSingle(Proxy);
    }
}

// =============================================================================
// Compute shaders
// =============================================================================

class FNeighborGridClearCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FNeighborGridClearCS);

    FNeighborGridClearCS() = default;
    FNeighborGridClearCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        CellCountsParam.Bind(Initializer.ParameterMap, TEXT("CellCounts"));
        TotalCellsParam.Bind(Initializer.ParameterMap, TEXT("TotalCells"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, CellCountsParam);
    LAYOUT_FIELD(FShaderParameter,         TotalCellsParam);
};
IMPLEMENT_GLOBAL_SHADER(FNeighborGridClearCS, "/SplatRHI/Private/NeighborGridClearCS.usf", "MainCS", SF_Compute);


class FNeighborGridBinCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FNeighborGridBinCS);

    FNeighborGridBinCS() = default;
    FNeighborGridBinCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        PositionsParam.Bind(Initializer.ParameterMap, TEXT("Positions"));
        CellCountsParam.Bind(Initializer.ParameterMap, TEXT("CellCounts"));
        CellSlotsParam.Bind(Initializer.ParameterMap, TEXT("CellSlots"));
        DropCounterParam.Bind(Initializer.ParameterMap, TEXT("DropCounter"));
        NumCellsParam.Bind(Initializer.ParameterMap, TEXT("Grid_NumCells"));
        MaxNParam.Bind(Initializer.ParameterMap, TEXT("Grid_MaxN"));
        SimToUnitParam.Bind(Initializer.ParameterMap, TEXT("Grid_SimToUnit"));
        NumSplatsParam.Bind(Initializer.ParameterMap, TEXT("NumSplats"));
        FadeFlagsParam.Bind(Initializer.ParameterMap, TEXT("FadeFlags"));
        // bEnableFade now comes from the SplatSim uniform buffer.
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, PositionsParam);
    LAYOUT_FIELD(FShaderResourceParameter, CellCountsParam);
    LAYOUT_FIELD(FShaderResourceParameter, CellSlotsParam);
    LAYOUT_FIELD(FShaderResourceParameter, DropCounterParam);
    LAYOUT_FIELD(FShaderParameter,         NumCellsParam);
    LAYOUT_FIELD(FShaderParameter,         MaxNParam);
    LAYOUT_FIELD(FShaderParameter,         SimToUnitParam);
    LAYOUT_FIELD(FShaderParameter,         NumSplatsParam);
    LAYOUT_FIELD(FShaderResourceParameter, FadeFlagsParam);
};
IMPLEMENT_GLOBAL_SHADER(FNeighborGridBinCS, "/SplatRHI/Private/NeighborGridBinCS.usf", "MainCS", SF_Compute);


// SplatGrowth/FadeConform — engagement-weighted Lomas pre-pass. One thread per
// splat: computes Engagement in [0,1] from the smin band discriminant g = Skel -
// Vol, writes to a per-splat float buffer that RepulsionCS reads to weight every
// pair contribution and the per-splat displacement. See SplatComputeEngagementCS.usf.
// Bindings mirror RepulsionCS's SDF + skeleton bindings so the included SplatSDF.ush
// helpers (Skeleton_SDF, SDFVolume_Sample, SplatBVH_AABBDistance) resolve identically.
class FComputeEngagementCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FComputeEngagementCS);

    FComputeEngagementCS() = default;
    FComputeEngagementCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        EngagementWriteParam.Bind(Initializer.ParameterMap, TEXT("EngagementWrite"));
        PositionsParam.Bind(Initializer.ParameterMap, TEXT("Positions"));
        OriginalPositionsParam.Bind(Initializer.ParameterMap, TEXT("OriginalPositions"));
        NumSplatsParam.Bind(Initializer.ParameterMap, TEXT("NumSplats"));
        BranchSplatStartParam.Bind(Initializer.ParameterMap, TEXT("BranchSplatStart"));
        ActiveSplatCountParam.Bind(Initializer.ParameterMap, TEXT("ActiveSplatCount"));
        StaticAssetModeParam.Bind(Initializer.ParameterMap, TEXT("bStaticAssetMode"));
        SkeletonEdgesAParam.Bind(Initializer.ParameterMap, TEXT("SkeletonEdgesA"));
        SkeletonEdgesBParam.Bind(Initializer.ParameterMap, TEXT("SkeletonEdgesB"));
        BVHNodesParam.Bind(Initializer.ParameterMap, TEXT("BVHNodes"));
        NumBVHNodesParam.Bind(Initializer.ParameterMap, TEXT("NumBVHNodes"));
        NumEdgesParam.Bind(Initializer.ParameterMap, TEXT("NumEdges"));
        SDFSourceParam.Bind(Initializer.ParameterMap, TEXT("SDFSource"));
        ConvexHullDataParam.Bind(Initializer.ParameterMap, TEXT("ConvexHullData"));
        ConvexHullKParam.Bind(Initializer.ParameterMap, TEXT("ConvexHullK"));
        SDFVolumeParam.Bind(Initializer.ParameterMap, TEXT("SDFVolume"));
        SDFVolumeDimsParam.Bind(Initializer.ParameterMap, TEXT("SDFVolumeDims"));
        SDFVolumeMinParam.Bind(Initializer.ParameterMap, TEXT("SDFVolumeMin"));
        SDFVolumeInvCellParam.Bind(Initializer.ParameterMap, TEXT("SDFVolumeInvCell"));
        SkeletonNodePositionsParam.Bind(Initializer.ParameterMap, TEXT("SkeletonNodePositions"));
        NumNodesParam.Bind(Initializer.ParameterMap, TEXT("NumNodes"));
        ProjFalloffExpParam.Bind(Initializer.ParameterMap, TEXT("ProjFalloffExp"));
        // ProjectionBandWidth lives in the SplatSim uniform buffer; no separate param.
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, EngagementWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, PositionsParam);
    LAYOUT_FIELD(FShaderResourceParameter, OriginalPositionsParam);
    LAYOUT_FIELD(FShaderParameter,         NumSplatsParam);
    LAYOUT_FIELD(FShaderParameter,         BranchSplatStartParam);
    LAYOUT_FIELD(FShaderParameter,         ActiveSplatCountParam);
    LAYOUT_FIELD(FShaderParameter,         StaticAssetModeParam);
    LAYOUT_FIELD(FShaderResourceParameter, SkeletonEdgesAParam);
    LAYOUT_FIELD(FShaderResourceParameter, SkeletonEdgesBParam);
    LAYOUT_FIELD(FShaderResourceParameter, BVHNodesParam);
    LAYOUT_FIELD(FShaderParameter,         NumBVHNodesParam);
    LAYOUT_FIELD(FShaderParameter,         NumEdgesParam);
    LAYOUT_FIELD(FShaderParameter,         SDFSourceParam);
    LAYOUT_FIELD(FShaderResourceParameter, ConvexHullDataParam);
    LAYOUT_FIELD(FShaderParameter,         ConvexHullKParam);
    LAYOUT_FIELD(FShaderResourceParameter, SDFVolumeParam);
    LAYOUT_FIELD(FShaderParameter,         SDFVolumeDimsParam);
    LAYOUT_FIELD(FShaderParameter,         SDFVolumeMinParam);
    LAYOUT_FIELD(FShaderParameter,         SDFVolumeInvCellParam);
    LAYOUT_FIELD(FShaderResourceParameter, SkeletonNodePositionsParam);
    LAYOUT_FIELD(FShaderParameter,         NumNodesParam);
    LAYOUT_FIELD(FShaderParameter,         ProjFalloffExpParam);
};
IMPLEMENT_GLOBAL_SHADER(FComputeEngagementCS, "/SplatRHI/Private/SplatComputeEngagementCS.usf", "MainCS", SF_Compute);


// SplatGrowth/FadeConform FadeConform: Branch Coverage — Branch Coverage appearance pass.
// One-shot NN search over [RangeStart, RangeEnd) writing nearest-PLY DC color
// per newly-activated branch splat. Dispatched once per frame when the proxy's
// inherit-watermark trails NextFreeReserveIdx, then watermark advances so the
// same splats are never re-searched (total work scales with lifetime activations,
// not per-frame splat count). See BranchInheritColorCS.usf.
class FBranchInheritColorCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FBranchInheritColorCS);

    FBranchInheritColorCS() = default;
    FBranchInheritColorCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        PositionsReadParam.Bind(Initializer.ParameterMap, TEXT("PositionsRead"));
        CustomDataReadParam.Bind(Initializer.ParameterMap, TEXT("CustomDataRead"));
        BranchInheritedColorWriteParam.Bind(Initializer.ParameterMap, TEXT("BranchInheritedColorWrite"));
        RangeStartParam.Bind(Initializer.ParameterMap, TEXT("RangeStart"));
        RangeEndParam.Bind(Initializer.ParameterMap, TEXT("RangeEnd"));
        BranchSplatStartParam.Bind(Initializer.ParameterMap, TEXT("BranchSplatStart"));
        NumCustomDataFloatsParam.Bind(Initializer.ParameterMap, TEXT("NumCustomDataFloats"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, PositionsReadParam);
    LAYOUT_FIELD(FShaderResourceParameter, CustomDataReadParam);
    LAYOUT_FIELD(FShaderResourceParameter, BranchInheritedColorWriteParam);
    LAYOUT_FIELD(FShaderParameter,         RangeStartParam);
    LAYOUT_FIELD(FShaderParameter,         RangeEndParam);
    LAYOUT_FIELD(FShaderParameter,         BranchSplatStartParam);
    LAYOUT_FIELD(FShaderParameter,         NumCustomDataFloatsParam);
};
IMPLEMENT_GLOBAL_SHADER(FBranchInheritColorCS, "/SplatRHI/Private/BranchInheritColorCS.usf", "MainCS", SF_Compute);


class FReactionDiffusionCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FReactionDiffusionCS);

    FReactionDiffusionCS() = default;
    FReactionDiffusionCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        PositionsParam.Bind(Initializer.ParameterMap, TEXT("Positions"));
        ActivatorReadParam.Bind(Initializer.ParameterMap, TEXT("ActivatorRead"));
        InhibitorReadParam.Bind(Initializer.ParameterMap, TEXT("InhibitorRead"));
        ActivatorWriteParam.Bind(Initializer.ParameterMap, TEXT("ActivatorWrite"));
        InhibitorWriteParam.Bind(Initializer.ParameterMap, TEXT("InhibitorWrite"));
        CellCountsParam.Bind(Initializer.ParameterMap, TEXT("CellCounts"));
        CellSlotsParam.Bind(Initializer.ParameterMap, TEXT("CellSlots"));
        NumCellsParam.Bind(Initializer.ParameterMap, TEXT("Grid_NumCells"));
        MaxNParam.Bind(Initializer.ParameterMap, TEXT("Grid_MaxN"));
        SimToUnitParam.Bind(Initializer.ParameterMap, TEXT("Grid_SimToUnit"));
        NumSplatsParam.Bind(Initializer.ParameterMap, TEXT("NumSplats"));
        DeltaTimeParam.Bind(Initializer.ParameterMap, TEXT("DeltaTime"));
        // Da/Db/FeedRate/KillRate/RDStepScale now come from the SplatSim uniform buffer.
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, PositionsParam);
    LAYOUT_FIELD(FShaderResourceParameter, ActivatorReadParam);
    LAYOUT_FIELD(FShaderResourceParameter, InhibitorReadParam);
    LAYOUT_FIELD(FShaderResourceParameter, ActivatorWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, InhibitorWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, CellCountsParam);
    LAYOUT_FIELD(FShaderResourceParameter, CellSlotsParam);
    LAYOUT_FIELD(FShaderParameter,         NumCellsParam);
    LAYOUT_FIELD(FShaderParameter,         MaxNParam);
    LAYOUT_FIELD(FShaderParameter,         SimToUnitParam);
    LAYOUT_FIELD(FShaderParameter,         NumSplatsParam);
    LAYOUT_FIELD(FShaderParameter,         DeltaTimeParam);
    // Da/Db/FeedRate/KillRate/RDStepScale moved to the SplatSim uniform buffer.
};
IMPLEMENT_GLOBAL_SHADER(FReactionDiffusionCS, "/SplatRHI/Private/ReactionDiffusionCS.usf", "MainCS", SF_Compute);


class FRepulsionCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FRepulsionCS);

    FRepulsionCS() = default;
    FRepulsionCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        PositionsParam.Bind(Initializer.ParameterMap, TEXT("Positions"));
        VelocitiesParam.Bind(Initializer.ParameterMap, TEXT("Velocities"));
        SurfaceNormalsWriteParam.Bind(Initializer.ParameterMap, TEXT("SurfaceNormalsWrite"));
        ActivatorReadParam.Bind(Initializer.ParameterMap, TEXT("ActivatorRead"));
        RepulsionRadiusReadParam.Bind(Initializer.ParameterMap, TEXT("RepulsionRadiusRead"));
        RepulsionRadiusWriteParam.Bind(Initializer.ParameterMap, TEXT("RepulsionRadiusWrite"));
        NeighborCountReadParam.Bind(Initializer.ParameterMap, TEXT("NeighborCountRead"));
        NeighborCountWriteParam.Bind(Initializer.ParameterMap, TEXT("NeighborCountWrite"));
        NeighborCountRenderWriteParam.Bind(Initializer.ParameterMap, TEXT("NeighborCountRenderWrite"));
        CustomDataWriteParam.Bind(Initializer.ParameterMap, TEXT("CustomDataWrite"));
        MomentsReadParam.Bind(Initializer.ParameterMap, TEXT("MomentsRead"));
        MomentsWriteParam.Bind(Initializer.ParameterMap, TEXT("MomentsWrite"));
        CellCountsParam.Bind(Initializer.ParameterMap, TEXT("CellCounts"));
        CellSlotsParam.Bind(Initializer.ParameterMap, TEXT("CellSlots"));
        NumCellsParam.Bind(Initializer.ParameterMap, TEXT("Grid_NumCells"));
        MaxNParam.Bind(Initializer.ParameterMap, TEXT("Grid_MaxN"));
        SimToUnitParam.Bind(Initializer.ParameterMap, TEXT("Grid_SimToUnit"));
        NumSplatsParam.Bind(Initializer.ParameterMap, TEXT("NumSplats"));
        DeltaTimeParam.Bind(Initializer.ParameterMap, TEXT("DeltaTime"));
        // BumpRadius / RepulsionRadius* / TargetNeighborCount / RAdaptRate / NSmoothRate /
        // RepulsionStrength / Damping / SigmaSmoothRate / AnisotropyFloor / bVoronoiFillMode /
        // bWriteNewtonResidual / bReuseSurfaceN now come from the SplatSim uniform buffer.
        StaticAssetModeParam.Bind(Initializer.ParameterMap, TEXT("bStaticAssetMode"));
        SkeletonEdgesAParam.Bind(Initializer.ParameterMap, TEXT("SkeletonEdgesA"));
        SkeletonEdgesBParam.Bind(Initializer.ParameterMap, TEXT("SkeletonEdgesB"));
        NumEdgesParam.Bind(Initializer.ParameterMap, TEXT("NumEdges"));
        // Smooth-min K's (BevelSmoothness/JointsSmoothness/ProjectionBandWidth) all come
        // from the SplatSim uniform buffer.
        BVHNodesParam.Bind(Initializer.ParameterMap, TEXT("BVHNodes"));
        NumBVHNodesParam.Bind(Initializer.ParameterMap, TEXT("NumBVHNodes"));
        SkeletonNodePositionsParam.Bind(Initializer.ParameterMap, TEXT("SkeletonNodePositions"));
        NodeDensityWriteParam.Bind(Initializer.ParameterMap, TEXT("NodeDensityWrite"));
        NumNodesParam.Bind(Initializer.ParameterMap, TEXT("NumNodes"));
        ConvexHullDataParam.Bind(Initializer.ParameterMap, TEXT("ConvexHullData"));
        ConvexHullKParam.Bind(Initializer.ParameterMap, TEXT("ConvexHullK"));
        SDFSourceParam.Bind(Initializer.ParameterMap, TEXT("SDFSource"));
        SDFVolumeParam.Bind(Initializer.ParameterMap, TEXT("SDFVolume"));
        SDFVolumeDimsParam.Bind(Initializer.ParameterMap, TEXT("SDFVolumeDims"));
        SDFVolumeMinParam.Bind(Initializer.ParameterMap, TEXT("SDFVolumeMin"));
        SDFVolumeInvCellParam.Bind(Initializer.ParameterMap, TEXT("SDFVolumeInvCell"));
        FadeFlagsParam.Bind(Initializer.ParameterMap, TEXT("FadeFlags"));
        // bEnableFade + FadeRate now come from the SplatSim uniform buffer.
        ConformSpeedParam.Bind(Initializer.ParameterMap, TEXT("ConformSpeed"));
        // SplatGrowth/FadeConform FadeConform: Gated Projection — Gated Falloff Projection.
        OriginalPositionsParam.Bind(Initializer.ParameterMap, TEXT("OriginalPositions"));
        GatedProjectionParam.Bind(Initializer.ParameterMap, TEXT("bGatedProjection"));
        ProjFalloffExpParam.Bind(Initializer.ParameterMap, TEXT("ProjFalloffExp"));
        // ProjectionBandWidth lives in the SplatSim uniform buffer; no separate param.
        // SplatGrowth FadeConform: Branch Coverage — Branch Coverage.
        BranchSplatStartParam.Bind(Initializer.ParameterMap, TEXT("BranchSplatStart"));
        ActiveSplatCountParam.Bind(Initializer.ParameterMap, TEXT("ActiveSplatCount"));
        // SplatGrowth FadeConform: Branch Coverage — Branch Coverage appearance pass.
        BranchInheritedColorReadParam.Bind(Initializer.ParameterMap, TEXT("BranchInheritedColorRead"));
        BranchColorModeParam.Bind(Initializer.ParameterMap, TEXT("BranchColorMode"));
        StemColorParam.Bind(Initializer.ParameterMap, TEXT("StemColor"));
        BranchColorTransitionDistParam.Bind(Initializer.ParameterMap, TEXT("BranchColorTransitionDist"));
        // SplatGrowth/FadeConform — falloff-gated Lomas repulsion.
        EngagementReadParam.Bind(Initializer.ParameterMap, TEXT("EngagementRead"));
        FalloffGatedRepulsionParam.Bind(Initializer.ParameterMap, TEXT("bFalloffGatedRepulsion"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, PositionsParam);
    LAYOUT_FIELD(FShaderResourceParameter, VelocitiesParam);
    LAYOUT_FIELD(FShaderResourceParameter, SurfaceNormalsWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, ActivatorReadParam);
    LAYOUT_FIELD(FShaderResourceParameter, RepulsionRadiusReadParam);
    LAYOUT_FIELD(FShaderResourceParameter, RepulsionRadiusWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, NeighborCountReadParam);
    LAYOUT_FIELD(FShaderResourceParameter, NeighborCountWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, NeighborCountRenderWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, CustomDataWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, MomentsReadParam);
    LAYOUT_FIELD(FShaderResourceParameter, MomentsWriteParam);
    LAYOUT_FIELD(FShaderResourceParameter, CellCountsParam);
    LAYOUT_FIELD(FShaderResourceParameter, CellSlotsParam);
    LAYOUT_FIELD(FShaderParameter,         NumCellsParam);
    LAYOUT_FIELD(FShaderParameter,         MaxNParam);
    LAYOUT_FIELD(FShaderParameter,         SimToUnitParam);
    LAYOUT_FIELD(FShaderParameter,         NumSplatsParam);
    LAYOUT_FIELD(FShaderParameter,         DeltaTimeParam);
    // Repulsion / homeostasis / anisotropy / perf knobs moved to the SplatSim uniform buffer.
    LAYOUT_FIELD(FShaderParameter,         StaticAssetModeParam);
    LAYOUT_FIELD(FShaderResourceParameter, SkeletonEdgesAParam);
    LAYOUT_FIELD(FShaderResourceParameter, SkeletonEdgesBParam);
    LAYOUT_FIELD(FShaderParameter,         NumEdgesParam);
    LAYOUT_FIELD(FShaderResourceParameter, BVHNodesParam);
    LAYOUT_FIELD(FShaderParameter,         NumBVHNodesParam);
    LAYOUT_FIELD(FShaderResourceParameter, SkeletonNodePositionsParam);
    LAYOUT_FIELD(FShaderResourceParameter, NodeDensityWriteParam);
    LAYOUT_FIELD(FShaderParameter,         NumNodesParam);
    LAYOUT_FIELD(FShaderResourceParameter, ConvexHullDataParam);
    LAYOUT_FIELD(FShaderParameter,         ConvexHullKParam);
    LAYOUT_FIELD(FShaderParameter,         SDFSourceParam);
    LAYOUT_FIELD(FShaderResourceParameter, SDFVolumeParam);
    LAYOUT_FIELD(FShaderParameter,         SDFVolumeDimsParam);
    LAYOUT_FIELD(FShaderParameter,         SDFVolumeMinParam);
    LAYOUT_FIELD(FShaderParameter,         SDFVolumeInvCellParam);
    LAYOUT_FIELD(FShaderResourceParameter, FadeFlagsParam);
    LAYOUT_FIELD(FShaderParameter,         ConformSpeedParam);
    // SplatGrowth/FadeConform FadeConform: Gated Projection — Gated Falloff Projection.
    LAYOUT_FIELD(FShaderResourceParameter, OriginalPositionsParam);
    LAYOUT_FIELD(FShaderParameter,         GatedProjectionParam);
    LAYOUT_FIELD(FShaderParameter,         ProjFalloffExpParam);
    // SplatGrowth FadeConform: Branch Coverage — Branch Coverage.
    LAYOUT_FIELD(FShaderParameter,         BranchSplatStartParam);
    LAYOUT_FIELD(FShaderParameter,         ActiveSplatCountParam);
    // SplatGrowth FadeConform: Branch Coverage — Branch Coverage appearance pass.
    LAYOUT_FIELD(FShaderResourceParameter, BranchInheritedColorReadParam);
    LAYOUT_FIELD(FShaderParameter,         BranchColorModeParam);
    LAYOUT_FIELD(FShaderParameter,         StemColorParam);
    LAYOUT_FIELD(FShaderParameter,         BranchColorTransitionDistParam);
    // SplatGrowth/FadeConform — falloff-gated Lomas repulsion.
    LAYOUT_FIELD(FShaderResourceParameter, EngagementReadParam);
    LAYOUT_FIELD(FShaderParameter,         FalloffGatedRepulsionParam);
};
IMPLEMENT_GLOBAL_SHADER(FRepulsionCS, "/SplatRHI/Private/RepulsionCS.usf", "MainCS", SF_Compute);

// SplatGrowth/SphereUnion Step (b.5) — watchdog-safe bake pacing. The decimated-sphere
// union bake marches a ~50k-node BVH per voxel; a full ~1.7M-voxel one-shot dispatch
// overran the Windows GPU watchdog (~2s) and removed the device (DXGI_DEVICE_HUNG).
// The bake now walks this many voxels per frame across successive frames so no single
// submit hangs. Default lowered 32768 => 8192 after recurring DXGI_DEVICE_HUNG in the
// bake CS: per-slab cost scales with edge count + BVH-prune quality, and at ~25k edges a
// 32k-voxel slab sat close enough to the watchdog ceiling that a worse-pruning rebuild
// tipped over it. 8192 => ~3.6s to bake a 1.7M-voxel volume at 60fps (one-shot, fine).
// Raise on a beefier GPU for a faster bake, lower if the per-frame spike still hitches.
static TAutoConsoleVariable<int32> CVarSplatRHISDFBakeVoxelsPerFrame(
    TEXT("r.SplatRHI.SDFBake_VoxelsPerFrame"),
    8192,
    TEXT("Max SDF-bake voxels dispatched per frame (watchdog-safe slab bake). The bake ")
    TEXT("walks the volume across frames so no single GPU submit overruns the TDR timeout. ")
    TEXT("Higher = faster bake but longer per-frame GPU spikes; floored at 4096."),
    ECVF_RenderThreadSafe);

// SplatGrowth/SphereUnion Step (b.5) — GPU bake of the splat-sphere union SDF into the
// volume buffer, paced across frames (see CVarSplatRHISDFBakeVoxelsPerFrame). Reuses
// SplatBVH.ush (the bake source = decimated spheres uploaded to the skeleton edge/BVH
// buffers).
class FSDFBakeCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSDFBakeCS);

    FSDFBakeCS() = default;
    FSDFBakeCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        SkeletonEdgesAParam.Bind(Initializer.ParameterMap, TEXT("SkeletonEdgesA"));
        SkeletonEdgesBParam.Bind(Initializer.ParameterMap, TEXT("SkeletonEdgesB"));
        BVHNodesParam.Bind(Initializer.ParameterMap, TEXT("BVHNodes"));
        NumEdgesParam.Bind(Initializer.ParameterMap, TEXT("NumEdges"));
        NumBVHNodesParam.Bind(Initializer.ParameterMap, TEXT("NumBVHNodes"));
        // BumpRadius + BevelSmoothness now come from the SplatSim uniform buffer.
        SDFVolumeOutParam.Bind(Initializer.ParameterMap, TEXT("SDFVolumeOut"));
        BakeDimsParam.Bind(Initializer.ParameterMap, TEXT("BakeDims"));
        BakeMinParam.Bind(Initializer.ParameterMap, TEXT("BakeMin"));
        BakeInvCellParam.Bind(Initializer.ParameterMap, TEXT("BakeInvCell"));
        BakeVoxelOffsetParam.Bind(Initializer.ParameterMap, TEXT("BakeVoxelOffset"));
        BakeVoxelCountParam.Bind(Initializer.ParameterMap, TEXT("BakeVoxelCount"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, SkeletonEdgesAParam);
    LAYOUT_FIELD(FShaderResourceParameter, SkeletonEdgesBParam);
    LAYOUT_FIELD(FShaderResourceParameter, BVHNodesParam);
    LAYOUT_FIELD(FShaderParameter,         NumEdgesParam);
    LAYOUT_FIELD(FShaderParameter,         NumBVHNodesParam);
    LAYOUT_FIELD(FShaderResourceParameter, SDFVolumeOutParam);
    LAYOUT_FIELD(FShaderParameter,         BakeDimsParam);
    LAYOUT_FIELD(FShaderParameter,         BakeMinParam);
    LAYOUT_FIELD(FShaderParameter,         BakeInvCellParam);
    LAYOUT_FIELD(FShaderParameter,         BakeVoxelOffsetParam);
    LAYOUT_FIELD(FShaderParameter,         BakeVoxelCountParam);
};
IMPLEMENT_GLOBAL_SHADER(FSDFBakeCS, "/SplatRHI/Private/SDFBakeCS.usf", "MainCS", SF_Compute);


// =============================================================================
// Gaussian raster pipeline — 3DGS compute shaders (project → cull → indirect-args → sort).
// =============================================================================

class FSplatProjectCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatProjectCS);

    FSplatProjectCS() = default;
    FSplatProjectCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        PositionsParam.Bind(Initializer.ParameterMap, TEXT("Positions"));
        RotationsParam.Bind(Initializer.ParameterMap, TEXT("Rotations"));
        ScalesParam.Bind(Initializer.ParameterMap, TEXT("Scales"));
        CustomDataParam.Bind(Initializer.ParameterMap, TEXT("CustomData"));
        SHRestCoefsParam.Bind(Initializer.ParameterMap, TEXT("SHRestCoefs"));
        ProjectedDataParam.Bind(Initializer.ParameterMap, TEXT("ProjectedData"));
        ColorEvaluatedParam.Bind(Initializer.ParameterMap, TEXT("ColorEvaluated"));
        LocalToWorldParam.Bind(Initializer.ParameterMap, TEXT("LocalToWorld"));
        ViewMatrixParam.Bind(Initializer.ParameterMap, TEXT("ViewMatrix"));
        ProjMatrixParam.Bind(Initializer.ParameterMap, TEXT("ProjMatrix"));
        ViewportSizeParam.Bind(Initializer.ParameterMap, TEXT("ViewportSize"));
        FocalLengthParam.Bind(Initializer.ParameterMap, TEXT("FocalLength"));
        NumSplatsParam.Bind(Initializer.ParameterMap, TEXT("NumSplats"));
        NumCustomDataFloatsParam.Bind(Initializer.ParameterMap, TEXT("NumCustomDataFloats"));
        // Phase 2B: BranchSplatStart re-bound on FSplatProjectCS as the gate for the
        // noise-jitter path. PLY splats (idx < BranchSplatStart) never get jittered;
        // their captured covariance stays untouched. Only branch-coverage splats
        // (idx >= BranchSplatStart) consult the jitter CVars.
        BranchSplatStartParam.Bind(Initializer.ParameterMap, TEXT("BranchSplatStart"));
        BranchNoiseFrequencyParam.Bind(Initializer.ParameterMap, TEXT("BranchNoiseFrequency"));
        BranchSizeJitterParam.Bind(Initializer.ParameterMap, TEXT("BranchSizeJitter"));
        BranchTiltJitterParam.Bind(Initializer.ParameterMap, TEXT("BranchTiltJitter"));
        HasSHRestParam.Bind(Initializer.ParameterMap, TEXT("HasSHRest"));
        SHMaxDegreeParam.Bind(Initializer.ParameterMap, TEXT("SHMaxDegree"));
        SHDebugModeParam.Bind(Initializer.ParameterMap, TEXT("SHDebugMode"));
        SHPermutationParam.Bind(Initializer.ParameterMap, TEXT("SHPermutation"));
        SHPermutationSeedParam.Bind(Initializer.ParameterMap, TEXT("SHPermutationSeed"));
        SHColorXformParam.Bind(Initializer.ParameterMap, TEXT("SHColorXform"));
        ColorXformTimeParam.Bind(Initializer.ParameterMap, TEXT("ColorXformTime"));
        SHVolumeXformParam.Bind(Initializer.ParameterMap, TEXT("SHVolumeXform"));
        SHXformStrengthParam.Bind(Initializer.ParameterMap, TEXT("SHXformStrength"));
        SHBandModParam.Bind(Initializer.ParameterMap, TEXT("SHBandMod"));
        CameraPosWorldParam.Bind(Initializer.ParameterMap, TEXT("CameraPosWorld"));
        SHBasisInverseParam.Bind(Initializer.ParameterMap, TEXT("SHBasisInverse"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, PositionsParam);
    LAYOUT_FIELD(FShaderResourceParameter, RotationsParam);
    LAYOUT_FIELD(FShaderResourceParameter, ScalesParam);
    LAYOUT_FIELD(FShaderResourceParameter, CustomDataParam);
    LAYOUT_FIELD(FShaderResourceParameter, SHRestCoefsParam);
    LAYOUT_FIELD(FShaderResourceParameter, ProjectedDataParam);
    LAYOUT_FIELD(FShaderResourceParameter, ColorEvaluatedParam);
    LAYOUT_FIELD(FShaderParameter,         LocalToWorldParam);
    LAYOUT_FIELD(FShaderParameter,         ViewMatrixParam);
    LAYOUT_FIELD(FShaderParameter,         ProjMatrixParam);
    LAYOUT_FIELD(FShaderParameter,         ViewportSizeParam);
    LAYOUT_FIELD(FShaderParameter,         FocalLengthParam);
    LAYOUT_FIELD(FShaderParameter,         NumSplatsParam);
    LAYOUT_FIELD(FShaderParameter,         NumCustomDataFloatsParam);
    LAYOUT_FIELD(FShaderParameter,         BranchSplatStartParam);
    LAYOUT_FIELD(FShaderParameter,         BranchNoiseFrequencyParam);
    LAYOUT_FIELD(FShaderParameter,         BranchSizeJitterParam);
    LAYOUT_FIELD(FShaderParameter,         BranchTiltJitterParam);
    LAYOUT_FIELD(FShaderParameter,         HasSHRestParam);
    LAYOUT_FIELD(FShaderParameter,         SHMaxDegreeParam);
    LAYOUT_FIELD(FShaderParameter,         SHDebugModeParam);
    LAYOUT_FIELD(FShaderParameter,         SHPermutationParam);
    LAYOUT_FIELD(FShaderParameter,         SHPermutationSeedParam);
    LAYOUT_FIELD(FShaderParameter,         SHColorXformParam);
    LAYOUT_FIELD(FShaderParameter,         ColorXformTimeParam);
    LAYOUT_FIELD(FShaderParameter,         SHVolumeXformParam);
    LAYOUT_FIELD(FShaderParameter,         SHXformStrengthParam);
    LAYOUT_FIELD(FShaderParameter,         SHBandModParam);
    LAYOUT_FIELD(FShaderParameter,         CameraPosWorldParam);
    LAYOUT_FIELD(FShaderParameter,         SHBasisInverseParam);
};
IMPLEMENT_GLOBAL_SHADER(FSplatProjectCS, "/SplatRHI/Private/SplatProjectCS.usf", "MainCS", SF_Compute);


class FSplatCullCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatCullCS);

    FSplatCullCS() = default;
    FSplatCullCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        ProjectedDataParam.Bind(Initializer.ParameterMap, TEXT("ProjectedData"));
        VisibleIndicesParam.Bind(Initializer.ParameterMap, TEXT("VisibleIndices"));
        DepthKeysParam.Bind(Initializer.ParameterMap, TEXT("DepthKeys"));
        VisibleCountParam.Bind(Initializer.ParameterMap, TEXT("VisibleCount"));
        ViewportSizeParam.Bind(Initializer.ParameterMap, TEXT("ViewportSize"));
        MinScreenSizePxParam.Bind(Initializer.ParameterMap, TEXT("MinScreenSizePx"));
        NumSplatsParam.Bind(Initializer.ParameterMap, TEXT("NumSplats"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, ProjectedDataParam);
    LAYOUT_FIELD(FShaderResourceParameter, VisibleIndicesParam);
    LAYOUT_FIELD(FShaderResourceParameter, DepthKeysParam);
    LAYOUT_FIELD(FShaderResourceParameter, VisibleCountParam);
    LAYOUT_FIELD(FShaderParameter,         ViewportSizeParam);
    LAYOUT_FIELD(FShaderParameter,         MinScreenSizePxParam);
    LAYOUT_FIELD(FShaderParameter,         NumSplatsParam);
};
IMPLEMENT_GLOBAL_SHADER(FSplatCullCS, "/SplatRHI/Private/SplatCullCS.usf", "MainCS", SF_Compute);


class FSplatBuildIndirectArgsCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatBuildIndirectArgsCS);

    FSplatBuildIndirectArgsCS() = default;
    FSplatBuildIndirectArgsCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        VisibleCountParam.Bind(Initializer.ParameterMap, TEXT("VisibleCount"));
        IndirectArgsParam.Bind(Initializer.ParameterMap, TEXT("IndirectArgs"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, VisibleCountParam);
    LAYOUT_FIELD(FShaderResourceParameter, IndirectArgsParam);
};
IMPLEMENT_GLOBAL_SHADER(FSplatBuildIndirectArgsCS, "/SplatRHI/Private/SplatBuildIndirectArgsCS.usf", "MainCS", SF_Compute);


class FSplatSortPadCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatSortPadCS);

    FSplatSortPadCS() = default;
    FSplatSortPadCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        KeysParam.Bind(Initializer.ParameterMap, TEXT("Keys"));
        ValuesParam.Bind(Initializer.ParameterMap, TEXT("Values"));
        VisibleCountParam.Bind(Initializer.ParameterMap, TEXT("VisibleCount"));
        PaddedCountParam.Bind(Initializer.ParameterMap, TEXT("PaddedCount"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, KeysParam);
    LAYOUT_FIELD(FShaderResourceParameter, ValuesParam);
    LAYOUT_FIELD(FShaderResourceParameter, VisibleCountParam);
    LAYOUT_FIELD(FShaderParameter,         PaddedCountParam);
};
IMPLEMENT_GLOBAL_SHADER(FSplatSortPadCS, "/SplatRHI/Private/SplatSortPadCS.usf", "MainCS", SF_Compute);


class FSplatSortBitonicCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatSortBitonicCS);

    FSplatSortBitonicCS() = default;
    FSplatSortBitonicCS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
        : FGlobalShader(Initializer)
    {
        KeysParam.Bind(Initializer.ParameterMap, TEXT("Keys"));
        ValuesParam.Bind(Initializer.ParameterMap, TEXT("Values"));
        VisibleCountParam.Bind(Initializer.ParameterMap, TEXT("VisibleCount"));
        SortChunkParam.Bind(Initializer.ParameterMap, TEXT("SortChunk"));
        SubChunkParam.Bind(Initializer.ParameterMap, TEXT("SubChunk"));
        PaddedCountParam.Bind(Initializer.ParameterMap, TEXT("PaddedCount"));
    }

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    LAYOUT_FIELD(FShaderResourceParameter, KeysParam);
    LAYOUT_FIELD(FShaderResourceParameter, ValuesParam);
    LAYOUT_FIELD(FShaderResourceParameter, VisibleCountParam);
    LAYOUT_FIELD(FShaderParameter,         SortChunkParam);
    LAYOUT_FIELD(FShaderParameter,         SubChunkParam);
    LAYOUT_FIELD(FShaderParameter,         PaddedCountParam);
};
IMPLEMENT_GLOBAL_SHADER(FSplatSortBitonicCS, "/SplatRHI/Private/SplatSortBitonicCS.usf", "MainCS", SF_Compute);


// =============================================================================
// View extension
// =============================================================================

FReactiveSplatViewExtension::FReactiveSplatViewExtension(const FAutoRegister& AutoRegister)
    : FSceneViewExtensionBase(AutoRegister)
{
}

void FReactiveSplatViewExtension::PreRenderViewFamily_RenderThread(FRDGBuilder& GraphBuilder, FSceneViewFamily& InViewFamily)
{
    if (ReactiveSplat::GActiveProxies.IsEmpty())
    {
        return;
    }

    // Snapshot proxy pointers by value so the AddPass lambda doesn't capture the
    // mutable global registry. The proxies themselves are guaranteed alive for
    // the duration of this frame's render commands because DestroyRenderThreadResources
    // (which unregisters them) is itself enqueued on the render thread.
    // Two routes: sim proxies (existing pipeline) + static-asset proxies running the Gaussian raster pipeline.
    // Static proxies with the Gaussian raster pipeline disabled fall through neither dispatch (they use the
    // billboard fallback direct draw with no per-frame compute).
    TArray<FReactiveSplatSceneProxy*> Snapshot;
    TArray<FReactiveSplatSceneProxy*> StaticSnapshot;
    const bool bPromoteStatic =
        CVarSplatRHIConvexHullTestPromoteStaticSplats.GetValueOnRenderThread() != 0;
    for (FReactiveSplatSceneProxy* P : ReactiveSplat::GActiveProxies)
    {
        // Filter stale entries out of the snapshot here so every downstream loop over
        // Snapshot/StaticSnapshot is guaranteed live. A teardown path that skipped
        // UnregisterProxy would leave a dangling pointer in the registry; the destructor
        // now unregisters too, so this read only ever touches live memory.
        if (!P || !P->IsRegisteredAndAlive()) continue;
        // Mode-1 freeze fix: GActiveProxies is a global static shared across worlds.
        // During PIE the editor-world proxy and the PIE-world proxy both register; the
        // editor-world copy never ticks (static affectors) and, with no world scoping,
        // got composited over the live PIE splats — reading as a freeze. Only enlist
        // proxies belonging to the world this view family is actually rendering.
        if (InViewFamily.Scene && &P->GetScene() != InViewFamily.Scene) continue;
        if (P->GetStaticAssetMode() && !bPromoteStatic)
        {
            if (P->GetUseGaussianRasterPipeline())
            {
                StaticSnapshot.Add(P);
            }
            // Else: Gaussian raster pipeline off, skip per-frame compute; the proxy renders direct from
            // CreateRTR-baked buffers (camera-facing billboards, local-σ sized).
        }
        else
        {
            Snapshot.Add(P);
            // SplatGrowth/SphereUnion: a PROMOTED static-asset proxy runs the sim
            // (above, to update its 3D Positions) but still renders through the
            // project→cull→sort→raster render path (the Gaussian raster pipeline)
            // — its project pass fills the ProjectedData that the VF mesh-batch and
            // the composite both read. Without also enlisting it in StaticSnapshot
            // that project pass never runs for it, ProjectedData stays stale, and
            // every splat draws off-screen (invisible). Those render passes are
            // submitted after the sim pass below, so they read this frame's
            // sim-updated positions (worst case a 1-frame lag — still visible).
            if (P->GetStaticAssetMode() && P->GetUseGaussianRasterPipeline())
            {
                StaticSnapshot.Add(P);
            }
        }
    }
    if (Snapshot.IsEmpty() && StaticSnapshot.IsEmpty())
    {
        return;
    }
    // SplatGrowth/FadeConform — clamp the sim step. The sphere-union bake stalls the
    // frame ~2.3s at proxy creation; feeding that raw delta into the Verlet step flings
    // splats far enough that Newton yanks them back through a twisted path. Cap at 1/30s
    // so any hitch (bake, hot-reload, breakpoint) advances the sim by at most one ~normal
    // frame. Real per-frame deltas are well under this, so steady-state is unchanged.
    const float DeltaSeconds = FMath::Min(InViewFamily.Time.GetDeltaWorldTimeSeconds(), 1.0f / 30.0f);

    // Phase 4.4.1 — poll the drop-counter readback on the rendering thread.
    // FRHIGPUBufferReadback::Lock asserts IsInRenderingThread(); RDG pass
    // lambdas can run on worker threads when ParallelExecute is on, so the
    // Lock must happen OUTSIDE any AddPass lambda. PreRenderViewFamily_RenderThread
    // itself is on the rendering thread, so this is the right place.
    for (FReactiveSplatSceneProxy* Proxy : Snapshot)
    {
        if (!Proxy || !Proxy->IsRegisteredAndAlive()) continue;
        // ----- Phase 4.4.4 node-density readback poll -----
        if (FRHIGPUBufferReadback* NDR = Proxy->GetNodeDensityReadback())
        {
            if (Proxy->IsNodeDensityReadbackPending() && NDR->IsReady())
            {
                const uint32 N = Proxy->GetNumNodes();
                if (N > 0)
                {
                    if (const void* Raw = NDR->Lock(N * sizeof(uint32)))
                    {
                        TArray<uint32> Densities;
                        Densities.SetNumUninitialized((int32)N);
                        FMemory::Memcpy(Densities.GetData(), Raw, N * sizeof(uint32));
                        NDR->Unlock();
                        Proxy->SetLastNodeDensities_RT(MoveTemp(Densities));
                    }
                }
                Proxy->SetNodeDensityReadbackPending(false);
            }
        }
        // ----- Phase 4.4.1 drop-counter readback poll -----
        FRHIGPUBufferReadback* Readback = Proxy->GetDropReadback();
        if (!Readback) continue;
        if (!Proxy->IsDropReadbackPending() || !Readback->IsReady()) continue;
        if (const void* Raw = Readback->Lock(sizeof(uint32)))
        {
            const uint32 DropCount = *(const uint32*)Raw;
            Readback->Unlock();
            Proxy->SetDropReadbackPending(false);
            Proxy->SetLastDropCount(DropCount);  // mirror for game-thread HUD
            if (DropCount > 0 && CVarSplatRHILogNeighborGridDrops.GetValueOnRenderThread() != 0)
            {
                UE_LOG(LogSplatRHIDiag, Warning,
                    TEXT("NeighborGridBin dropped %u particle bin-insertions ")
                    TEXT("(cell overflow past MaxNeighborsPerCell). "
                         "Raise MaxN or NumCells if these splats are physics-critical."),
                    DropCount);
            }
        }
        else
        {
            Proxy->SetDropReadbackPending(false);  // bail cleanly
        }
    }

    // ----- SphereUnion Step (b.5) SDF-volume readback (diagnostic) -----
    // Poll a completed readback, or arm a new one, on the immediate command list
    // OUTSIDE any RDG pass (Lock asserts IsInRenderingThread; this function is on
    // the rendering thread). Distinguishes a degenerate bake from a valid field.
    {
        const bool bArmed = CVarSplatRHIDebugSDFVolumeReadback.GetValueOnRenderThread() != 0;
        if (!bArmed)
        {
            GSplatRHISDFVolumeReadbackState = 0;  // disarm → re-armable on next off→on toggle
        }
        else if (GSplatRHISDFVolumeReadbackState == 1 &&
                 GSplatRHISDFVolumeReadback && GSplatRHISDFVolumeReadback->IsReady())
        {
            const uint32 Bytes = GSplatRHISDFVolumeReadbackBytes;
            if (const void* Raw = GSplatRHISDFVolumeReadback->Lock(Bytes))
            {
                const float* V = (const float*)Raw;
                const int32  N = (int32)(Bytes / sizeof(float));
                const int32  Stride = FMath::Max(1, N / 4096);  // ~4k strided samples
                float MinV = +3.4e38f, MaxV = -3.4e38f;
                double Sum = 0.0;
                int32 Count = 0, NaNCount = 0, ZeroCount = 0;
                for (int32 i = 0; i < N; i += Stride)
                {
                    const float x = V[i];
                    if (!FMath::IsFinite(x)) { ++NaNCount; continue; }
                    MinV = FMath::Min(MinV, x);
                    MaxV = FMath::Max(MaxV, x);
                    Sum += x;
                    if (x == 0.f) ++ZeroCount;
                    ++Count;
                }
                GSplatRHISDFVolumeReadback->Unlock();
                UE_LOG(LogSplatRHIDiag, Warning,
                    TEXT("[SDFVolume readback] N=%d sampled=%d min=%.4f max=%.4f mean=%.4f NaN/Inf=%d zeros=%d%s"),
                    N, Count, MinV, MaxV, Count > 0 ? (float)(Sum / Count) : 0.f, NaNCount, ZeroCount,
                    (Count > 0 && MinV == MaxV) ? TEXT(" [CONSTANT]") : TEXT(""));
            }
            GSplatRHISDFVolumeReadbackState = 2;  // done; idles until CVar toggled off
        }
        else if (GSplatRHISDFVolumeReadbackState == 0)
        {
            for (FReactiveSplatSceneProxy* Proxy : Snapshot)
            {
                if (!Proxy) continue;
                FRHIBuffer* VolBuf = Proxy->GetSDFVolumeBuffer();
                const FIntVector VD = Proxy->GetSDFVolumeDims();
                if (!VolBuf || VD.X <= 0) continue;  // VD.X==0 => dummy, not yet baked
                const uint32 Bytes = (uint32)(VD.X * VD.Y * VD.Z) * sizeof(float);
                if (!GSplatRHISDFVolumeReadback)
                {
                    GSplatRHISDFVolumeReadback = MakeUnique<FRHIGPUBufferReadback>(TEXT("SplatRHI_SDFVolumeReadback"));
                }
                FRHICommandListImmediate& ImmCmdList = FRHICommandListImmediate::Get();
                ImmCmdList.Transition(FRHITransitionInfo(VolBuf, ERHIAccess::Unknown, ERHIAccess::CopySrc));
                GSplatRHISDFVolumeReadback->EnqueueCopy(ImmCmdList, VolBuf, Bytes);
                ImmCmdList.Transition(FRHITransitionInfo(VolBuf, ERHIAccess::CopySrc, ERHIAccess::SRVMask));
                GSplatRHISDFVolumeReadbackBytes = Bytes;
                GSplatRHISDFVolumeReadbackState = 1;
                break;  // one volume per run
            }
        }
    }

    // Upload each proxy's sim knobs as a per-frame uniform buffer here on the render
    // thread — the pass lambda below may run on a worker thread under ParallelExecute,
    // where immediate UB creation isn't safe (same reason the Lock()/readback poll
    // can't live inside it). Bound to all four sim passes via SetUniformBufferParameter.
    TMap<FReactiveSplatSceneProxy*, TUniformBufferRef<FSplatSimParams>> SimUBs;
    for (FReactiveSplatSceneProxy* Proxy : Snapshot)
    {
        if (Proxy)
        {
            SimUBs.Add(Proxy, TUniformBufferRef<FSplatSimParams>::CreateUniformBufferImmediate(
                Proxy->GetSimParams(), UniformBuffer_SingleFrame));
        }
    }

    // Parameterless AddPass forbids Copy/Compute/AsyncCompute/Raster flags
    // (RenderGraphValidation.cpp:596). We do our own UAV transitions inside the
    // lambda; RDG flag is only used for graph-level scheduling.
    GraphBuilder.AddPass(
        RDG_EVENT_NAME("ReactiveSplatFrame"),
        ERDGPassFlags::None,
        [Snapshot, SimUBs, DeltaSeconds](FRDGAsyncTask, FRHIComputeCommandList& RHICmdList)
        {
            TShaderMapRef<FNeighborGridClearCS> ClearCS(GetGlobalShaderMap(GMaxRHIFeatureLevel));
            TShaderMapRef<FNeighborGridBinCS>   BinCS  (GetGlobalShaderMap(GMaxRHIFeatureLevel));
            TShaderMapRef<FReactionDiffusionCS> RDCS   (GetGlobalShaderMap(GMaxRHIFeatureLevel));
            TShaderMapRef<FRepulsionCS>         RepulCS(GetGlobalShaderMap(GMaxRHIFeatureLevel));
            TShaderMapRef<FComputeEngagementCS> EngCS  (GetGlobalShaderMap(GMaxRHIFeatureLevel));
            TShaderMapRef<FBranchInheritColorCS> BranchInhCS(GetGlobalShaderMap(GMaxRHIFeatureLevel));
            FRHIComputeShader* ClearRHI  = ClearCS.GetComputeShader();
            FRHIComputeShader* BinRHI    = BinCS.GetComputeShader();
            FRHIComputeShader* RDRHI     = RDCS.GetComputeShader();
            FRHIComputeShader* RepulRHI  = RepulCS.GetComputeShader();
            FRHIComputeShader* EngRHI    = EngCS.GetComputeShader();
            FRHIComputeShader* BranchInhRHI = BranchInhCS.GetComputeShader();
            const int32 EngagementOn = CVarSplatRHIFalloffGatedRepulsion.GetValueOnRenderThread();

            for (FReactiveSplatSceneProxy* Proxy : Snapshot)
            {
                if (!Proxy) continue;
                FRHIUnorderedAccessView* PosUAV     = Proxy->GetPositionsUAV();
                FRHIShaderResourceView*  VelSRV     = Proxy->GetVelocitiesSRV();
                FRHIUnorderedAccessView* CountsUAV  = Proxy->GetCellCountsUAV();
                FRHIShaderResourceView*  CountsSRV  = Proxy->GetCellCountsSRV();
                FRHIUnorderedAccessView* SlotsUAV   = Proxy->GetCellSlotsUAV();
                FRHIShaderResourceView*  SlotsSRV   = Proxy->GetCellSlotsSRV();
                const int32   N         = Proxy->GetNumSplats();
                const int32   TotalCells = Proxy->GetTotalCells();
                const FIntVector NumCells = Proxy->GetNumCells();
                const int32   MaxN      = Proxy->GetMaxNeighborsPerCell();
                const FMatrix44f SimToUnit = Proxy->GetSimToUnit();
                if (!PosUAV || !VelSRV || !CountsUAV || !SlotsUAV || N <= 0) continue;

                // Once-per-frame sim gate. PreRenderViewFamily_RenderThread runs once per view
                // family; PIE-in-editor renders >=2 (editor + PIE viewports), each iterating the
                // global proxy list. Without this, every dispatch below (neighbor grid, RD,
                // repulsion, engagement, bake) AND the RD ping-pong flip ran per view family —
                // multiplying GPU load past the watchdog (DXGI_DEVICE_HUNG, seen first in the bake
                // CS, then the engagement CS) and double-stepping the sim. Positions are shared
                // across views, so a later view family reads the already-stepped state. Per-view-
                // family graph executes are sequential on the render thread, so this stamp is
                // race-free.
                if (Proxy->GetLastSimFrame() == GFrameNumberRenderThread) { continue; }
                Proxy->SetLastSimFrame_RT(GFrameNumberRenderThread);

                // Shared sim-knob uniform buffer for this proxy (built render-thread above).
                const TUniformBufferRef<FSplatSimParams> SimUB = SimUBs.FindChecked(Proxy);

                // Drop-counter readback poll has already happened on the rendering
                // thread before this AddPass — see top of PreRenderViewFamily_RenderThread.
                // Lock() asserts IsInRenderingThread() and RDG pass lambdas may run
                // on worker threads under ParallelExecute, so the poll cannot live here.
                FRHIUnorderedAccessView* DropUAV = Proxy->GetDropCounterUAV();

                // -------- Boundary 1: ready Counts + Slots + DropCounter for UAV writes --------
                {
                    const FRHITransitionInfo Transitions[] = {
                        FRHITransitionInfo(CountsUAV, ERHIAccess::SRVMask,  ERHIAccess::UAVCompute),
                        FRHITransitionInfo(SlotsUAV,  ERHIAccess::SRVMask,  ERHIAccess::UAVCompute),
                        FRHITransitionInfo(DropUAV,   ERHIAccess::Unknown,  ERHIAccess::UAVCompute),
                    };
                    RHICmdList.Transition(Transitions);
                }

                // Zero the drop counter for this frame before bin dispatch.
                if (DropUAV)
                {
                    RHICmdList.ClearUAVUint(DropUAV, FUintVector4(0, 0, 0, 0));
                    // Clear → bin: UAV→UAV write-write barrier.
                    RHICmdList.Transition(FRHITransitionInfo(DropUAV, ERHIAccess::UAVCompute, ERHIAccess::UAVCompute));
                }

                // -------- Pass 1: NeighborGridClear --------
                {
                    SetComputePipelineState(RHICmdList, ClearRHI);
                    FRHIBatchedShaderParameters& Batched = RHICmdList.GetScratchShaderParameters();
                    SetShaderValue(Batched, ClearCS->TotalCellsParam, (uint32)TotalCells);
                    SetUAVParameter(Batched, ClearCS->CellCountsParam, CountsUAV);
                    RHICmdList.SetBatchedShaderParameters(ClearRHI, Batched);
                    RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(TotalCells, 64), 1, 1);
                    if (RHICmdList.NeedsShaderUnbinds())
                    {
                        FRHIBatchedShaderUnbinds& Unbinds = RHICmdList.GetScratchShaderUnbinds();
                        UnsetUAVParameter(Unbinds, ClearCS->CellCountsParam);
                        RHICmdList.SetBatchedShaderUnbinds(ClearRHI, Unbinds);
                    }
                }

                // UAV→UAV write-write hazard between Clear and Bin (both touch
                // CountsUAV): RDG would handle this via SyncFences; manual route is
                // a no-op Transition (UAV→UAV) which expands to a UAV barrier.
                RHICmdList.Transition(FRHITransitionInfo(CountsUAV, ERHIAccess::UAVCompute, ERHIAccess::UAVCompute));

                // -------- Pass 2: NeighborGridBin --------
                {
                    SetComputePipelineState(RHICmdList, BinRHI);
                    FRHIBatchedShaderParameters& Batched = RHICmdList.GetScratchShaderParameters();
                    const FUintVector3 NumCellsU((uint32)NumCells.X, (uint32)NumCells.Y, (uint32)NumCells.Z);
                    SetShaderValue(Batched, BinCS->NumCellsParam, NumCellsU);
                    SetShaderValue(Batched, BinCS->MaxNParam, (uint32)MaxN);
                    SetShaderValue(Batched, BinCS->SimToUnitParam, SimToUnit);
                    SetShaderValue(Batched, BinCS->NumSplatsParam, (uint32)N);
                    SetSRVParameter(Batched, BinCS->PositionsParam, Proxy->GetPositionsSRV());
                    // SplatGrowth/FadeConform Step (c) — gate fading splats out of the grid.
                    SetSRVParameter(Batched, BinCS->FadeFlagsParam, Proxy->GetFadeFlagsSRV());
                    SetUniformBufferParameter(Batched, BinCS->GetUniformBufferParameter<FSplatSimParams>(), SimUB);  // bEnableFade
                    SetUAVParameter(Batched, BinCS->CellCountsParam, CountsUAV);
                    SetUAVParameter(Batched, BinCS->CellSlotsParam, SlotsUAV);
                    SetUAVParameter(Batched, BinCS->DropCounterParam, DropUAV);
                    RHICmdList.SetBatchedShaderParameters(BinRHI, Batched);
                    RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(N, 64), 1, 1);
                    if (RHICmdList.NeedsShaderUnbinds())
                    {
                        FRHIBatchedShaderUnbinds& Unbinds = RHICmdList.GetScratchShaderUnbinds();
                        UnsetUAVParameter(Unbinds, BinCS->CellCountsParam);
                        UnsetUAVParameter(Unbinds, BinCS->CellSlotsParam);
                        UnsetUAVParameter(Unbinds, BinCS->DropCounterParam);
                        UnsetSRVParameter(Unbinds, BinCS->PositionsParam);
                        UnsetSRVParameter(Unbinds, BinCS->FadeFlagsParam);
                        RHICmdList.SetBatchedShaderUnbinds(BinRHI, Unbinds);
                    }
                }

                // Drop-counter readback EnqueueCopy is issued in a separate
                // Copy-flagged AddPass below (it needs FRHICommandList&, which
                // this compute-only pass doesn't expose). The transition from
                // UAVCompute → CopySrc happens inside that pass.

                // -------- Boundary 3: bin output → SRV; RD write side → UAV --------
                const int32 RDRead  = Proxy->GetRDReadIndex();
                const int32 RDWrite = Proxy->GetRDWriteIndex();
                FRHIUnorderedAccessView* ActWriteUAV = Proxy->GetActivatorUAV(RDWrite);
                FRHIUnorderedAccessView* InhWriteUAV = Proxy->GetInhibitorUAV(RDWrite);
                FRHIShaderResourceView*  ActReadSRV  = Proxy->GetActivatorSRV(RDRead);
                FRHIShaderResourceView*  InhReadSRV  = Proxy->GetInhibitorSRV(RDRead);
                {
                    const FRHITransitionInfo Transitions[] = {
                        FRHITransitionInfo(CountsUAV,    ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(SlotsUAV,     ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(ActWriteUAV,  ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(InhWriteUAV,  ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                    };
                    RHICmdList.Transition(Transitions);
                }

                // -------- Pass 3: ReactionDiffusion (skipped when disabled on the component) --------
                // bEnableReactionDiffusion=false: skip the dispatch only. Transitions on
                // Act/Inh still cycle SRV→UAV→SRV via the surrounding boundaries — RHI
                // accepts a barrier round-trip with no intervening write as a no-op.
                // Activator stays at init (1.0), Inhibitor at seeded values, so Repulsion's
                // post-RD Activator read returns the initial values forever.
                if (Proxy->GetSimParams().bEnableReactionDiffusion)
                {
                    SetComputePipelineState(RHICmdList, RDRHI);
                    FRHIBatchedShaderParameters& Batched = RHICmdList.GetScratchShaderParameters();
                    const FUintVector3 NumCellsU((uint32)NumCells.X, (uint32)NumCells.Y, (uint32)NumCells.Z);
                    SetShaderValue(Batched, RDCS->NumCellsParam, NumCellsU);
                    SetShaderValue(Batched, RDCS->MaxNParam, (uint32)MaxN);
                    SetShaderValue(Batched, RDCS->SimToUnitParam, SimToUnit);
                    SetShaderValue(Batched, RDCS->NumSplatsParam, (uint32)N);
                    SetShaderValue(Batched, RDCS->DeltaTimeParam, DeltaSeconds);
                    // Da/Db/FeedRate/KillRate/RDStepScale now ride the shared SplatSim uniform buffer.
                    SetUniformBufferParameter(Batched, RDCS->GetUniformBufferParameter<FSplatSimParams>(), SimUB);
                    SetSRVParameter(Batched, RDCS->PositionsParam, Proxy->GetPositionsSRV());
                    SetSRVParameter(Batched, RDCS->ActivatorReadParam, ActReadSRV);
                    SetSRVParameter(Batched, RDCS->InhibitorReadParam, InhReadSRV);
                    SetSRVParameter(Batched, RDCS->CellCountsParam, CountsSRV);
                    SetSRVParameter(Batched, RDCS->CellSlotsParam, SlotsSRV);
                    SetUAVParameter(Batched, RDCS->ActivatorWriteParam, ActWriteUAV);
                    SetUAVParameter(Batched, RDCS->InhibitorWriteParam, InhWriteUAV);
                    RHICmdList.SetBatchedShaderParameters(RDRHI, Batched);
                    RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(N, 64), 1, 1);
                    if (RHICmdList.NeedsShaderUnbinds())
                    {
                        FRHIBatchedShaderUnbinds& Unbinds = RHICmdList.GetScratchShaderUnbinds();
                        UnsetUAVParameter(Unbinds, RDCS->ActivatorWriteParam);
                        UnsetUAVParameter(Unbinds, RDCS->InhibitorWriteParam);
                        UnsetSRVParameter(Unbinds, RDCS->PositionsParam);
                        UnsetSRVParameter(Unbinds, RDCS->ActivatorReadParam);
                        UnsetSRVParameter(Unbinds, RDCS->InhibitorReadParam);
                        UnsetSRVParameter(Unbinds, RDCS->CellCountsParam);
                        UnsetSRVParameter(Unbinds, RDCS->CellSlotsParam);
                        RHICmdList.SetBatchedShaderUnbinds(RDRHI, Unbinds);
                    }
                }

                // -------- Boundary 3b: RD write side → SRV (Repulsion reads post-RD Activator);
                //                       Positions + Velocities + RR/NC/Moments Write → UAV --------
                FRHIUnorderedAccessView* RRWriteUAV = Proxy->GetRepulsionRadiusUAV(RDWrite);
                FRHIShaderResourceView*  RRReadSRV  = Proxy->GetRepulsionRadiusSRV(RDRead);
                FRHIUnorderedAccessView* NCWriteUAV = Proxy->GetNeighborCountUAV(RDWrite);
                FRHIShaderResourceView*  NCReadSRV  = Proxy->GetNeighborCountSRV(RDRead);
                FRHIUnorderedAccessView* MomWriteUAV = Proxy->GetMomentsUAV(RDWrite);
                FRHIShaderResourceView*  MomReadSRV  = Proxy->GetMomentsSRV(RDRead);
                FRHIUnorderedAccessView* VelUAV     = Proxy->GetVelocitiesUAV();
                FRHIUnorderedAccessView* SurfaceNormalsUAV_   = Proxy->GetSurfaceNormalsUAV();
                FRHIUnorderedAccessView* NCRenderUAV           = Proxy->GetNeighborCountRenderUAV();
                FRHIUnorderedAccessView* CustomDataUAV_        = Proxy->GetCustomDataUAV();
                {
                    const FRHITransitionInfo Transitions[] = {
                        FRHITransitionInfo(ActWriteUAV,         ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(InhWriteUAV,         ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(PosUAV,              ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(VelUAV,              ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(RRWriteUAV,          ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(NCWriteUAV,          ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(MomWriteUAV,         ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(SurfaceNormalsUAV_,  ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(NCRenderUAV,         ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(CustomDataUAV_,      ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                    };
                    RHICmdList.Transition(Transitions);
                }

                // -------- Phase 4.4.4: clear NodeDensity UAV before RepulsionCS writes --------
                if (FRHIUnorderedAccessView* NDUAV = Proxy->GetNodeDensityUAV())
                {
                    RHICmdList.Transition(FRHITransitionInfo(NDUAV, ERHIAccess::Unknown, ERHIAccess::UAVCompute));
                    RHICmdList.ClearUAVUint(NDUAV, FUintVector4(0, 0, 0, 0));
                    RHICmdList.Transition(FRHITransitionInfo(NDUAV, ERHIAccess::UAVCompute, ERHIAccess::UAVCompute));
                }

                // SphereUnion Step (b.5): when the volume bakes this frame, defer the
                // Repulsion dispatch by one frame so the freshly-written + transitioned
                // volume settles in SRVMask before RepulsionCS samples it. Mirrors the
                // working promote-0 -> respawn -> promote-1 sequence; immune to whatever
                // first-frame UAV<->SRV hazard makes a same-frame sample read zeros (-> NaN).
                bool bDeferRepulThisFrame = false;
                // -------- SplatGrowth/SphereUnion Step (b.5): watchdog-safe GPU SDF bake --------
                // Bake the decimated splat-sphere union SDF into the volume before Pass 4
                // samples it (SDFSource 2). A full one-shot dispatch over the ~50k-node
                // BVH overran the GPU TDR watchdog (DXGI_DEVICE_HUNG), so the bake walks a
                // per-proxy voxel cursor in slabs across frames; the flag clears on the
                // slab that finishes the volume.
                // The sim loop is gated to once per proxy per render-thread frame (the
                // GFrameNumberRenderThread guard at the top of this loop), so this bake block —
                // like the rest of the sim — advances at most one slab per frame even with
                // multiple view families (PIE-in-editor). That keeps each slab dispatch under the
                // GPU watchdog (the per-view-family multiply previously hung the bake CS).
                if (Proxy->NeedsSDFBake() && Proxy->GetSDFVolumeUAV() && Proxy->GetBakeNumBVHNodes() > 0)
                {
                    TShaderMapRef<FSDFBakeCS> BakeCS(GetGlobalShaderMap(GMaxRHIFeatureLevel));
                    FRHIComputeShader* BakeRHI = BakeCS.GetComputeShader();
                    const FIntVector VD = Proxy->GetSDFVolumeDims();
                    const uint32 TotalVox = (uint32)(VD.X * VD.Y * VD.Z);

                    // This frame's slab = linear voxel range [Cursor, Cursor + Count).
                    // Cursor is always < TotalVox at entry (it's reset to 0 once the bake
                    // completes or a re-bake is armed), so TotalVox - Cursor never underflows.
                    const uint32 Cursor   = Proxy->GetSDFBakeCursor();
                    const uint32 PerFrame = (uint32)FMath::Max(4096, CVarSplatRHISDFBakeVoxelsPerFrame.GetValueOnRenderThread());
                    const uint32 Count    = FMath::Min(PerFrame, TotalVox - Cursor);

                    // SRVMask <-> UAVCompute each frame (not just first/last) so the volume
                    // is always a coherent SRV between frames for Engagement (Pass 3.5) and
                    // the debug readback. Engagement reads a partial field on in-progress
                    // frames, but its output is overwritten by the full-volume pass on the
                    // completion frame before Repulsion (deferred throughout) consumes it.
                    RHICmdList.Transition(FRHITransitionInfo(Proxy->GetSDFVolumeBuffer(),
                        ERHIAccess::SRVMask, ERHIAccess::UAVCompute));

                    SetComputePipelineState(RHICmdList, BakeRHI);
                    FRHIBatchedShaderParameters& BB = RHICmdList.GetScratchShaderParameters();
                    // Bake reads the dedicated bake-input buffers (decimated splat-spheres
                    // + their BVH), NOT the conform skeleton buffers — those now carry only
                    // a real skeleton, so the union path no longer marches the sphere set.
                    SetSRVParameter(BB, BakeCS->SkeletonEdgesAParam, Proxy->GetBakeEdgesASRV());
                    SetSRVParameter(BB, BakeCS->SkeletonEdgesBParam, Proxy->GetBakeEdgesBSRV());
                    SetSRVParameter(BB, BakeCS->BVHNodesParam, Proxy->GetBakeBVHNodesSRV());
                    SetShaderValue(BB, BakeCS->NumEdgesParam, (uint32)Proxy->GetBakeNumEdges());
                    SetShaderValue(BB, BakeCS->NumBVHNodesParam, (uint32)Proxy->GetBakeNumBVHNodes());
                    SetUniformBufferParameter(BB, BakeCS->GetUniformBufferParameter<FSplatSimParams>(), SimUB);  // BumpRadius + BevelSmoothness
                    SetUAVParameter(BB, BakeCS->SDFVolumeOutParam, Proxy->GetSDFVolumeUAV());
                    SetShaderValue(BB, BakeCS->BakeDimsParam, FUintVector3((uint32)VD.X, (uint32)VD.Y, (uint32)VD.Z));
                    SetShaderValue(BB, BakeCS->BakeMinParam, Proxy->GetSDFVolumeMin());
                    SetShaderValue(BB, BakeCS->BakeInvCellParam, Proxy->GetSDFVolumeInvCell());
                    SetShaderValue(BB, BakeCS->BakeVoxelOffsetParam, Cursor);
                    SetShaderValue(BB, BakeCS->BakeVoxelCountParam, Count);
                    RHICmdList.SetBatchedShaderParameters(BakeRHI, BB);
                    RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(Count, 64u), 1, 1);
                    if (RHICmdList.NeedsShaderUnbinds())
                    {
                        FRHIBatchedShaderUnbinds& BU = RHICmdList.GetScratchShaderUnbinds();
                        UnsetUAVParameter(BU, BakeCS->SDFVolumeOutParam);
                        RHICmdList.SetBatchedShaderUnbinds(BakeRHI, BU);
                    }

                    RHICmdList.Transition(FRHITransitionInfo(Proxy->GetSDFVolumeBuffer(),
                        ERHIAccess::UAVCompute, ERHIAccess::SRVMask));

                    const uint32 NextCursor   = Cursor + Count;
                    const bool   bBakeComplete = (NextCursor >= TotalVox);
                    Proxy->SetSDFBakeCursor_RT(bBakeComplete ? 0u : NextCursor);
                    if (bBakeComplete)
                    {
                        Proxy->ClearNeedsSDFBake_RT();  // last slab; volume now fully baked
                    }
                    bDeferRepulThisFrame = true;  // never let Repulsion sample a half-baked volume

                    UE_LOG(LogSplatRHIDiag, Warning, TEXT("[SDFBake] slab [%u,%u) of %u voxels over %u edges%s"),
                        Cursor, NextCursor, TotalVox, (uint32)Proxy->GetBakeNumEdges(),
                        bBakeComplete ? TEXT(" (complete)") : TEXT(""));

                    // SphereUnion Step (b.5) bake-input diagnostic. The GPU bake reads
                    // the proxy's BumpRadius/BevelSmoothness (NOT the SphereUnion_* CVars),
                    // so log them alongside the baked volume's world extent: comparing
                    // the sphere radius to the extent tells us whether the union is a
                    // degenerate blob/constant field (which NaNs the Newton projection).
                    // First slab only — avoid spamming every frame of the multi-frame ramp.
                    if (Cursor == 0)
                    {
                        const FVector3f VMin = Proxy->GetSDFVolumeMin();
                        const FVector3f VInv = Proxy->GetSDFVolumeInvCell();
                        const FVector3f Extent(
                            VInv.X != 0.f ? VD.X / VInv.X : 0.f,
                            VInv.Y != 0.f ? VD.Y / VInv.Y : 0.f,
                            VInv.Z != 0.f ? VD.Z / VInv.Z : 0.f);
                        UE_LOG(LogSplatRHIDiag, Warning,
                            TEXT("[SDFBake inputs] NumEdges=%u NumBVH=%u BumpRadius=%.3f BevelSmoothness=%.3f "
                                 "Dims=%dx%dx%d Min=(%.1f,%.1f,%.1f) Extent=(%.1f,%.1f,%.1f)"),
                            (uint32)Proxy->GetBakeNumEdges(), (uint32)Proxy->GetBakeNumBVHNodes(),
                            Proxy->GetBumpRadius(), Proxy->GetBevelSmoothness(),
                            VD.X, VD.Y, VD.Z,
                            VMin.X, VMin.Y, VMin.Z,
                            Extent.X, Extent.Y, Extent.Z);
                    }
                }

                // -------- Pass 3.5: ComputeEngagement (engagement-weighted Lomas pre-pass) --------
                // Writes per-splat Engagement in [0,1] for RepulsionCS to weight pair
                // contributions and per-splat displacement. Only meaningful + dispatched
                // when the master CVar is on; otherwise the buffer keeps its init value
                // (1.0 = full participation), the early returns in RepulsionCS's act-4 /
                // act-5 blocks fire as today, and engagement is never read. Reads
                // Positions SRV (set by last frame's Repulsion) + OriginalPositions +
                // the SDF/skeleton/BVH bindings; writes EngagementUAV.
                if (EngagementOn != 0)
                {
                    FRHIUnorderedAccessView* EngUAV = Proxy->GetEngagementUAV();
                    if (EngUAV)
                    {
                        // Boundary 3b above left PosUAV in UAVCompute for Repulsion;
                        // the pre-pass reads PositionsSRV, so flip to SRVMask for the
                        // dispatch and flip back at the end before Repulsion runs.
                        const FRHITransitionInfo PreEng[] = {
                            FRHITransitionInfo(PosUAV, ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(EngUAV, ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        };
                        RHICmdList.Transition(PreEng);

                        SetComputePipelineState(RHICmdList, EngRHI);
                        FRHIBatchedShaderParameters& Eatched = RHICmdList.GetScratchShaderParameters();
                        SetUAVParameter(Eatched, EngCS->EngagementWriteParam, EngUAV);
                        SetSRVParameter(Eatched, EngCS->PositionsParam, Proxy->GetPositionsSRV());
                        SetSRVParameter(Eatched, EngCS->OriginalPositionsParam, Proxy->GetOriginalPositionsSRV());
                        SetShaderValue(Eatched, EngCS->NumSplatsParam, (uint32)N);
                        SetShaderValue(Eatched, EngCS->BranchSplatStartParam,
                            (uint32)Proxy->GetNumInitialActiveAtSpawn());
                        SetShaderValue(Eatched, EngCS->ActiveSplatCountParam,
                            (uint32)Proxy->GetNextFreeReserveIdx());
                        SetShaderValue(Eatched, EngCS->StaticAssetModeParam,
                            (uint32)(Proxy->GetStaticAssetMode() ? 1u : 0u));
                        SetUniformBufferParameter(Eatched, EngCS->GetUniformBufferParameter<FSplatSimParams>(), SimUB);

                        // Mirror the RepulsionCS SDF/skeleton bindings (same fallback
                        // pattern so D3D12's non-null SRV assert is satisfied; shader
                        // gates on SDFSource / SDFVolumeDims).
                        FRHIShaderResourceView* SkelAE = Proxy->GetSkeletonEdgesASRV();
                        FRHIShaderResourceView* SkelBE = Proxy->GetSkeletonEdgesBSRV();
                        SetSRVParameter(Eatched, EngCS->SkeletonEdgesAParam, SkelAE);
                        SetSRVParameter(Eatched, EngCS->SkeletonEdgesBParam, SkelBE);
                        SetShaderValue(Eatched, EngCS->NumEdgesParam, (uint32)Proxy->GetNumEdges());
                        FRHIShaderResourceView* BVHE = Proxy->GetBVHNodesSRV();
                        if (!BVHE) { BVHE = SkelAE; }
                        SetSRVParameter(Eatched, EngCS->BVHNodesParam, BVHE);
                        SetShaderValue(Eatched, EngCS->NumBVHNodesParam,
                            (uint32)(Proxy->GetBVHNodesSRV() ? Proxy->GetNumBVHNodes() : 0u));
                        FRHIShaderResourceView* HullE = Proxy->GetConvexHullSRV();
                        if (!HullE) { HullE = SkelAE; }
                        SetSRVParameter(Eatched, EngCS->ConvexHullDataParam, HullE);
                        SetShaderValue(Eatched, EngCS->ConvexHullKParam,
                            (uint32)(Proxy->GetConvexHullSRV() ? Proxy->GetConvexHullK() : 0u));
                        const bool bHasSDFVolumeE = Proxy->HasSDFVolume();
                        FRHIShaderResourceView* VolE = Proxy->GetSDFVolumeSRV();
                        if (!VolE) { VolE = SkelAE; }
                        SetSRVParameter(Eatched, EngCS->SDFVolumeParam, VolE);
                        const FIntVector VDimsE = bHasSDFVolumeE ? Proxy->GetSDFVolumeDims() : FIntVector::ZeroValue;
                        SetShaderValue(Eatched, EngCS->SDFVolumeDimsParam,
                            FUintVector3((uint32)VDimsE.X, (uint32)VDimsE.Y, (uint32)VDimsE.Z));
                        SetShaderValue(Eatched, EngCS->SDFVolumeMinParam, Proxy->GetSDFVolumeMin());
                        SetShaderValue(Eatched, EngCS->SDFVolumeInvCellParam, Proxy->GetSDFVolumeInvCell());
                        const bool bSDFUnionE = CVarSplatRHISDFUnion.GetValueOnRenderThread() != 0
                            && bHasSDFVolumeE && (Proxy->GetNumEdges() > 0 || CVarSplatRHIAffectorEnable.GetValueOnRenderThread() != 0);
                        const uint32 SDFSrcE = bSDFUnionE ? 3u
                            : (bHasSDFVolumeE ? 2u
                            : (CVarSplatRHIConvexHullTest.GetValueOnRenderThread() != 0 ? 1u : 0u));
                        SetShaderValue(Eatched, EngCS->SDFSourceParam, SDFSrcE);
                        FRHIShaderResourceView* NodePosE = Proxy->GetNodePositionsSRV();
                        if (!NodePosE) { NodePosE = SkelAE; }
                        SetSRVParameter(Eatched, EngCS->SkeletonNodePositionsParam, NodePosE);
                        SetShaderValue(Eatched, EngCS->NumNodesParam,
                            (uint32)(Proxy->GetNodePositionsSRV() ? Proxy->GetNumNodes() : 0u));
                        SetShaderValue(Eatched, EngCS->ProjFalloffExpParam,
                            CVarSplatRHIProjFalloffExp.GetValueOnRenderThread());
                        // ProjectionBandWidth is in the SplatSim uniform buffer.

                        RHICmdList.SetBatchedShaderParameters(EngRHI, Eatched);
                        RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(N, 64), 1, 1);
                        if (RHICmdList.NeedsShaderUnbinds())
                        {
                            FRHIBatchedShaderUnbinds& Unbinds = RHICmdList.GetScratchShaderUnbinds();
                            UnsetUAVParameter(Unbinds, EngCS->EngagementWriteParam);
                            UnsetSRVParameter(Unbinds, EngCS->PositionsParam);
                            UnsetSRVParameter(Unbinds, EngCS->OriginalPositionsParam);
                            UnsetSRVParameter(Unbinds, EngCS->SkeletonEdgesAParam);
                            UnsetSRVParameter(Unbinds, EngCS->SkeletonEdgesBParam);
                            UnsetSRVParameter(Unbinds, EngCS->BVHNodesParam);
                            UnsetSRVParameter(Unbinds, EngCS->ConvexHullDataParam);
                            UnsetSRVParameter(Unbinds, EngCS->SDFVolumeParam);
                            UnsetSRVParameter(Unbinds, EngCS->SkeletonNodePositionsParam);
                            RHICmdList.SetBatchedShaderUnbinds(EngRHI, Unbinds);
                        }

                        // Engagement UAV → SRV so RepulsionCS can read it; PosUAV
                        // back to UAVCompute so Repulsion can write to it.
                        const FRHITransitionInfo PostEng[] = {
                            FRHITransitionInfo(EngUAV, ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(PosUAV, ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        };
                        RHICmdList.Transition(PostEng);
                    }
                }

                // -------- Pass 3.6: BranchInheritColorCS (act-5 appearance pass) --------
                // Compute nearest-PLY DC color for any reserve splats activated since
                // the last dispatch — RepulsionCS reads BranchInheritedColor on the
                // next pass when BranchColorMode != 0. Gated to fire only when there's
                // a backlog (Watermark < NextFree); typical activation throttle yields
                // ~200 splats × ~50k PLY = 10M ops, trivial. Advances Watermark =
                // NextFree on the proxy so already-computed splats are never re-searched.
                FRHIUnorderedAccessView* BranchInhUAV = Proxy->GetBranchInheritedColorUAV();
                const int32 BranchStart = Proxy->GetNumInitialActiveAtSpawn();
                const int32 BranchEnd   = Proxy->GetNextFreeReserveIdx();
                const int32 BranchWmk   = Proxy->GetBranchInheritWatermark();
                if (BranchInhUAV && BranchEnd > BranchWmk && BranchStart > 0)
                {
                    FRHIUnorderedAccessView* CustomDataUAVForInh = Proxy->GetCustomDataUAV();
                    // PosUAV is currently UAVCompute (engagement pass restored it, or
                    // boundary 3b set it). CustomDataUAV is UAVCompute (boundary 3b).
                    // Flip both to SRVMask for the NN scan; BranchInheritedColor enters
                    // SRVMask (init state or post-last-dispatch) → UAVCompute for write.
                    const FRHITransitionInfo PreInh[] = {
                        FRHITransitionInfo(PosUAV,              ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(CustomDataUAVForInh, ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(BranchInhUAV,        ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                    };
                    RHICmdList.Transition(PreInh);

                    SetComputePipelineState(RHICmdList, BranchInhRHI);
                    FRHIBatchedShaderParameters& InhBatched = RHICmdList.GetScratchShaderParameters();
                    SetSRVParameter(InhBatched, BranchInhCS->PositionsReadParam, Proxy->GetPositionsSRV());
                    SetSRVParameter(InhBatched, BranchInhCS->CustomDataReadParam, Proxy->GetCustomDataSRV());
                    SetUAVParameter(InhBatched, BranchInhCS->BranchInheritedColorWriteParam, BranchInhUAV);
                    SetShaderValue(InhBatched, BranchInhCS->RangeStartParam, (uint32)BranchWmk);
                    SetShaderValue(InhBatched, BranchInhCS->RangeEndParam,   (uint32)BranchEnd);
                    SetShaderValue(InhBatched, BranchInhCS->BranchSplatStartParam, (uint32)BranchStart);
                    SetShaderValue(InhBatched, BranchInhCS->NumCustomDataFloatsParam, Proxy->GetNumCustomDataFloats());
                    RHICmdList.SetBatchedShaderParameters(BranchInhRHI, InhBatched);
                    const int32 InhCount = BranchEnd - BranchWmk;
                    RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(InhCount, 64), 1, 1);
                    if (RHICmdList.NeedsShaderUnbinds())
                    {
                        FRHIBatchedShaderUnbinds& Unbinds = RHICmdList.GetScratchShaderUnbinds();
                        UnsetSRVParameter(Unbinds, BranchInhCS->PositionsReadParam);
                        UnsetSRVParameter(Unbinds, BranchInhCS->CustomDataReadParam);
                        UnsetUAVParameter(Unbinds, BranchInhCS->BranchInheritedColorWriteParam);
                        RHICmdList.SetBatchedShaderUnbinds(BranchInhRHI, Unbinds);
                    }

                    // Restore: PosUAV + CustomDataUAV back to UAVCompute (Repulsion will
                    // write them); BranchInheritedColor → SRVMask so Repulsion can read.
                    const FRHITransitionInfo PostInh[] = {
                        FRHITransitionInfo(PosUAV,              ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(CustomDataUAVForInh, ERHIAccess::SRVMask,    ERHIAccess::UAVCompute),
                        FRHITransitionInfo(BranchInhUAV,        ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                    };
                    RHICmdList.Transition(PostInh);

                    Proxy->SetBranchInheritWatermark_RT(BranchEnd);
                }

                // -------- Pass 4: Repulsion (also position+viz writer) --------
                FRHIShaderResourceView* ActReadForRepul = Proxy->GetActivatorSRV(RDWrite); // post-RD

                // Defensive guard: log and skip dispatch if any SRV the RepulsionCS
                // dispatch will bind is null. Prevents the D3D12 IsInitialized() crash
                // in SetShaderResourceView (D3D12View.h:254) and tells us in the log
                // which buffer didn't initialize. Once we identify the culprit and
                // fix its allocation path, this guard can stay as a belt-and-suspenders.
                {
                    auto NameOrNull = [](FRHIShaderResourceView* SRV) { return SRV ? TEXT("ok") : TEXT("NULL"); };
                    FRHIShaderResourceView* SkelA   = Proxy->GetSkeletonEdgesASRV();
                    FRHIShaderResourceView* SkelB   = Proxy->GetSkeletonEdgesBSRV();
                    FRHIShaderResourceView* BVH     = Proxy->GetBVHNodesSRV();
                    const bool bNullSRV = (!ActReadForRepul || !RRReadSRV || !NCReadSRV || !MomReadSRV ||
                        !CountsSRV || !SlotsSRV || !SkelA || !SkelB || !BVH);
                    if (bNullSRV || bDeferRepulThisFrame)
                    {
                        if (bNullSRV)
                        {
                            UE_LOG(LogSplatRHIDiag, Error,
                                TEXT("RepulsionCS dispatch skipped — null SRV: "
                                     "Act=%s RR=%s NC=%s Mom=%s Counts=%s Slots=%s SkelA=%s SkelB=%s BVH=%s"),
                                NameOrNull(ActReadForRepul), NameOrNull(RRReadSRV),
                                NameOrNull(NCReadSRV), NameOrNull(MomReadSRV),
                                NameOrNull(CountsSRV), NameOrNull(SlotsSRV),
                                NameOrNull(SkelA), NameOrNull(SkelB), NameOrNull(BVH));
                        }
                        // Reverse the transitions we did in boundary 3b so the next frame
                        // doesn't see partial state. (Same path serves the one-shot
                        // SphereUnion bake-defer: skip Repulsion this frame so the volume settles.)
                        const FRHITransitionInfo Restore[] = {
                            FRHITransitionInfo(PosUAV,              ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(VelUAV,              ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(RRWriteUAV,          ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(NCWriteUAV,          ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(MomWriteUAV,         ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(SurfaceNormalsUAV_,  ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(NCRenderUAV,         ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                            FRHITransitionInfo(CustomDataUAV_,      ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        };
                        RHICmdList.Transition(Restore);
                        Proxy->FlipRDPingPong();
                        continue;
                    }
                }

                {
                    SetComputePipelineState(RHICmdList, RepulRHI);
                    FRHIBatchedShaderParameters& Batched = RHICmdList.GetScratchShaderParameters();
                    const FUintVector3 NumCellsU((uint32)NumCells.X, (uint32)NumCells.Y, (uint32)NumCells.Z);
                    SetShaderValue(Batched, RepulCS->NumCellsParam, NumCellsU);
                    SetShaderValue(Batched, RepulCS->MaxNParam, (uint32)MaxN);
                    SetShaderValue(Batched, RepulCS->SimToUnitParam, SimToUnit);
                    SetShaderValue(Batched, RepulCS->NumSplatsParam, (uint32)N);
                    SetShaderValue(Batched, RepulCS->DeltaTimeParam, DeltaSeconds);
                    // All the repulsion / homeostasis / anisotropy / perf / fade / SDF knobs
                    // (BumpRadius, RepulsionRadius*, TargetNeighborCount, RAdaptRate, NSmoothRate,
                    // RepulsionStrength, Damping, SigmaSmoothRate, AnisotropyFloor, bVoronoiFillMode,
                    // bWriteNewtonResidual, bReuseSurfaceN, BevelSmoothness/JointsSmoothness/ProjectionBandWidth, bEnableFade, FadeRate) now
                    // ride the shared SplatSim uniform buffer.
                    SetUniformBufferParameter(Batched, RepulCS->GetUniformBufferParameter<FSplatSimParams>(), SimUB);
                    // Promoted static PLY: CustomData[0..6] holds PLY render data
                    // (f_dc color, opacity, σx/σy) that the projection pass reads.
                    // The flag tells RepulsionCS to NOT overwrite those slots with
                    // sim state-viz (which zeroed opacity → invisible splats).
                    SetShaderValue(Batched, RepulCS->StaticAssetModeParam, (uint32)(Proxy->GetStaticAssetMode() ? 1u : 0u));
                    SetShaderValue(Batched, RepulCS->NumEdgesParam, (uint32)Proxy->GetNumEdges());
                    SetSRVParameter(Batched, RepulCS->SkeletonEdgesAParam, Proxy->GetSkeletonEdgesASRV());
                    SetSRVParameter(Batched, RepulCS->SkeletonEdgesBParam, Proxy->GetSkeletonEdgesBSRV());
                    // Defensive fallback: if BVHNodesSRV is null (e.g. proxy created
                    // before dummy-alloc was added, or some path missed it), bind the
                    // SkeletonEdgesA SRV instead. The shader never reads BVHNodes when
                    // NumBVHNodes == 0 (falls back to linear loop in SplatSDF.ush), so
                    // the SRV just needs to be a valid float4 buffer to satisfy D3D12's
                    // SetShaderResourceView assert.
                    FRHIShaderResourceView* BVHSRV = Proxy->GetBVHNodesSRV();
                    if (!BVHSRV) { BVHSRV = Proxy->GetSkeletonEdgesASRV(); }
                    SetSRVParameter(Batched, RepulCS->BVHNodesParam, BVHSRV);
                    SetShaderValue(Batched, RepulCS->NumBVHNodesParam,
                        (uint32)(Proxy->GetBVHNodesSRV() ? Proxy->GetNumBVHNodes() : 0u));
                    // Phase 4.4.4 — bind node positions + density UAV (or fall back if not yet alloc'd).
                    FRHIShaderResourceView*   NodePosSRV = Proxy->GetNodePositionsSRV();
                    FRHIUnorderedAccessView*  NodeDensUAV = Proxy->GetNodeDensityUAV();
                    if (!NodePosSRV)  { NodePosSRV  = Proxy->GetSkeletonEdgesASRV(); }
                    SetSRVParameter(Batched, RepulCS->SkeletonNodePositionsParam, NodePosSRV);
                    if (NodeDensUAV) { SetUAVParameter(Batched, RepulCS->NodeDensityWriteParam, NodeDensUAV); }
                    SetShaderValue(Batched, RepulCS->NumNodesParam,
                        (uint32)((NodePosSRV == Proxy->GetNodePositionsSRV() && NodeDensUAV) ? Proxy->GetNumNodes() : 0u));
                    // SplatGrowth/PLYHull — convex-hull SDF source. Fallback to
                    // SkeletonEdgesA SRV if the proxy has no convex hull (procedural
                    // growth proxies); shader gates on ConvexHullK > 0 + SDFSource == 1.
                    FRHIShaderResourceView* HullSRV = Proxy->GetConvexHullSRV();
                    if (!HullSRV) { HullSRV = Proxy->GetSkeletonEdgesASRV(); }
                    SetSRVParameter(Batched, RepulCS->ConvexHullDataParam, HullSRV);
                    SetShaderValue(Batched, RepulCS->ConvexHullKParam,
                        (uint32)(Proxy->GetConvexHullSRV() ? Proxy->GetConvexHullK() : 0u));
                    // SplatGrowth/SphereUnion Step (b.5) — baked SDF volume (SDFSource 2)
                    // takes precedence when the proxy baked one. Fallback SRV satisfies
                    // D3D12's non-null assert; shader gates on SDFVolumeDims.x > 0.
                    const bool bHasSDFVolume = Proxy->HasSDFVolume();
                    FRHIShaderResourceView* VolSRV = Proxy->GetSDFVolumeSRV();
                    if (!VolSRV) { VolSRV = Proxy->GetSkeletonEdgesASRV(); }
                    SetSRVParameter(Batched, RepulCS->SDFVolumeParam, VolSRV);
                    const FIntVector VDims = bHasSDFVolume ? Proxy->GetSDFVolumeDims() : FIntVector::ZeroValue;
                    SetShaderValue(Batched, RepulCS->SDFVolumeDimsParam,
                        FUintVector3((uint32)VDims.X, (uint32)VDims.Y, (uint32)VDims.Z));
                    SetShaderValue(Batched, RepulCS->SDFVolumeMinParam, Proxy->GetSDFVolumeMin());
                    SetShaderValue(Batched, RepulCS->SDFVolumeInvCellParam, Proxy->GetSDFVolumeInvCell());
                    // SplatGrowth/FadeConform branch-out — union the volume with the
                    // skeleton (SDFSource 3) when r.SplatRHI.SDFUnion is on and both a
                    // baked volume and skeleton edges exist; else volume alone (2) /
                    // convex hull (1) / skeleton (0).
                    const bool bSDFUnion = CVarSplatRHISDFUnion.GetValueOnRenderThread() != 0
                        && bHasSDFVolume && (Proxy->GetNumEdges() > 0 || CVarSplatRHIAffectorEnable.GetValueOnRenderThread() != 0);
                    const uint32 SDFSrc = bSDFUnion ? 3u
                        : (bHasSDFVolume ? 2u
                        : (CVarSplatRHIConvexHullTest.GetValueOnRenderThread() != 0 ? 1u : 0u));
                    SetShaderValue(Batched, RepulCS->SDFSourceParam, SDFSrc);
                    if (Proxy->GetStaticAssetMode())
                    {
                        static int32 SDFDiagThrottle = 0;
                        if ((SDFDiagThrottle++ % 120) == 0)
                        {
                            UE_LOG(LogSplatRHIDiag, Warning,
                                TEXT("[RepulsionCS SDF] HasVol=%d SDFSrc=%u VolDims=%dx%dx%d NumEdges=%u NumBVH=%u ConvexHullK=%u"),
                                bHasSDFVolume ? 1 : 0, SDFSrc, VDims.X, VDims.Y, VDims.Z,
                                Proxy->GetNumEdges(), Proxy->GetNumBVHNodes(),
                                (uint32)(Proxy->GetConvexHullSRV() ? Proxy->GetConvexHullK() : 0u));
                        }
                    }
                    SetUAVParameter(Batched, RepulCS->PositionsParam, PosUAV);
                    SetUAVParameter(Batched, RepulCS->VelocitiesParam, VelUAV);
                    SetUAVParameter(Batched, RepulCS->SurfaceNormalsWriteParam, SurfaceNormalsUAV_);
                    SetUAVParameter(Batched, RepulCS->RepulsionRadiusWriteParam, RRWriteUAV);
                    SetUAVParameter(Batched, RepulCS->NeighborCountWriteParam, NCWriteUAV);
                    SetUAVParameter(Batched, RepulCS->NeighborCountRenderWriteParam, NCRenderUAV);
                    SetUAVParameter(Batched, RepulCS->CustomDataWriteParam, CustomDataUAV_);
                    SetUAVParameter(Batched, RepulCS->MomentsWriteParam, MomWriteUAV);
                    SetSRVParameter(Batched, RepulCS->ActivatorReadParam, ActReadForRepul);
                    SetSRVParameter(Batched, RepulCS->RepulsionRadiusReadParam, RRReadSRV);
                    SetSRVParameter(Batched, RepulCS->NeighborCountReadParam, NCReadSRV);
                    SetSRVParameter(Batched, RepulCS->MomentsReadParam, MomReadSRV);
                    SetSRVParameter(Batched, RepulCS->CellCountsParam, CountsSRV);
                    SetSRVParameter(Batched, RepulCS->CellSlotsParam, SlotsSRV);
                    // SplatGrowth/FadeConform Step (b) — fade flag + ramp rate. FadeFlags
                    // is always-allocated (zero in sim mode), so no fallback needed.
                    SetSRVParameter(Batched, RepulCS->FadeFlagsParam, Proxy->GetFadeFlagsSRV());
                    // bEnableFade + FadeRate come from the SplatSim uniform buffer bound above.
                    // SplatGrowth/FadeConform — conform pacing (CVar, live-tunable).
                    // Caps per-frame Newton displacement on the volume path so the
                    // conform animates; <= 0 = instant snap (shader-side gated).
                    SetShaderValue(Batched, RepulCS->ConformSpeedParam,
                        CVarSplatRHIConformSpeed.GetValueOnRenderThread());
                    // SplatGrowth/FadeConform FadeConform: Gated Projection — Gated Falloff Projection (CVars,
                    // live-tunable). OriginalPositions is always-allocated (zero in sim
                    // mode); the shader gates the branch on bStaticAssetMode && SDFSource==3.
                    SetSRVParameter(Batched, RepulCS->OriginalPositionsParam, Proxy->GetOriginalPositionsSRV());
                    SetShaderValue(Batched, RepulCS->GatedProjectionParam,
                        (uint32)(CVarSplatRHIGatedProjection.GetValueOnRenderThread() != 0 ? 1u : 0u));
                    SetShaderValue(Batched, RepulCS->ProjFalloffExpParam,
                        CVarSplatRHIProjFalloffExp.GetValueOnRenderThread());
                    // ProjectionBandWidth is in the SplatSim uniform buffer.
                    // SplatGrowth FadeConform: Branch Coverage — Branch Coverage. Reserve window [start, active);
                    // shader gates on bStaticAssetMode && SDFSource==3 && idx>=start. In sim
                    // mode / when Max Num Splats == PLY count, start == NumSplats so the block
                    // never fires.
                    SetShaderValue(Batched, RepulCS->BranchSplatStartParam,
                        (uint32)Proxy->GetNumInitialActiveAtSpawn());
                    SetShaderValue(Batched, RepulCS->ActiveSplatCountParam,
                        (uint32)Proxy->GetNextFreeReserveIdx());
                    // SplatGrowth FadeConform: Branch Coverage — Branch Coverage appearance pass. Inherited-color
                    // buffer may be null in sim mode / when reserve == 0; bind a fallback
                    // float4 SRV so D3D12's non-null assert is satisfied (shader never
                    // reads it when BranchColorMode == 0, and the act-5 block itself
                    // never fires unless idx >= BranchSplatStart which requires a reserve).
                    FRHIShaderResourceView* InhSRV = Proxy->GetBranchInheritedColorSRV();
                    if (!InhSRV) { InhSRV = Proxy->GetSkeletonEdgesASRV(); }
                    SetSRVParameter(Batched, RepulCS->BranchInheritedColorReadParam, InhSRV);
                    SetShaderValue(Batched, RepulCS->BranchColorModeParam,
                        (uint32)CVarSplatRHIBranchColorMode.GetValueOnRenderThread());
                    SetShaderValue(Batched, RepulCS->StemColorParam,
                        FVector3f(
                            CVarSplatRHIStemColorR.GetValueOnRenderThread(),
                            CVarSplatRHIStemColorG.GetValueOnRenderThread(),
                            CVarSplatRHIStemColorB.GetValueOnRenderThread()));
                    SetShaderValue(Batched, RepulCS->BranchColorTransitionDistParam,
                        CVarSplatRHIBranchColorTransitionDist.GetValueOnRenderThread());
                    // SplatGrowth/FadeConform — falloff-gated Lomas repulsion. Engagement
                    // is always-allocated (init 1.0); the master toggle gates whether
                    // RepulsionCS bypasses the Gated-Projection + Branch-Coverage early
                    // returns and consults it.
                    SetSRVParameter(Batched, RepulCS->EngagementReadParam, Proxy->GetEngagementSRV());
                    SetShaderValue(Batched, RepulCS->FalloffGatedRepulsionParam,
                        (uint32)(EngagementOn != 0 ? 1u : 0u));
                    RHICmdList.SetBatchedShaderParameters(RepulRHI, Batched);
                    RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(N, 64), 1, 1);
                    if (RHICmdList.NeedsShaderUnbinds())
                    {
                        FRHIBatchedShaderUnbinds& Unbinds = RHICmdList.GetScratchShaderUnbinds();
                        UnsetUAVParameter(Unbinds, RepulCS->PositionsParam);
                        UnsetUAVParameter(Unbinds, RepulCS->VelocitiesParam);
                        UnsetUAVParameter(Unbinds, RepulCS->SurfaceNormalsWriteParam);
                        UnsetUAVParameter(Unbinds, RepulCS->RepulsionRadiusWriteParam);
                        UnsetUAVParameter(Unbinds, RepulCS->NeighborCountWriteParam);
                        UnsetUAVParameter(Unbinds, RepulCS->NeighborCountRenderWriteParam);
                        UnsetUAVParameter(Unbinds, RepulCS->CustomDataWriteParam);
                        UnsetUAVParameter(Unbinds, RepulCS->MomentsWriteParam);
                        UnsetSRVParameter(Unbinds, RepulCS->ActivatorReadParam);
                        UnsetSRVParameter(Unbinds, RepulCS->RepulsionRadiusReadParam);
                        UnsetSRVParameter(Unbinds, RepulCS->NeighborCountReadParam);
                        UnsetSRVParameter(Unbinds, RepulCS->MomentsReadParam);
                        UnsetSRVParameter(Unbinds, RepulCS->CellCountsParam);
                        UnsetSRVParameter(Unbinds, RepulCS->CellSlotsParam);
                        UnsetSRVParameter(Unbinds, RepulCS->SkeletonEdgesAParam);
                        UnsetSRVParameter(Unbinds, RepulCS->SkeletonEdgesBParam);
                        UnsetSRVParameter(Unbinds, RepulCS->FadeFlagsParam);
                        UnsetSRVParameter(Unbinds, RepulCS->OriginalPositionsParam);
                        UnsetSRVParameter(Unbinds, RepulCS->BranchInheritedColorReadParam);
                        UnsetSRVParameter(Unbinds, RepulCS->EngagementReadParam);
                        RHICmdList.SetBatchedShaderUnbinds(RepulRHI, Unbinds);
                    }
                }

                // -------- Boundary 4: Positions + Velocities + RR/NC/Moments + SurfaceNormals + NCRender + CustomData back to SRV --------
                {
                    const FRHITransitionInfo Transitions[] = {
                        FRHITransitionInfo(PosUAV,              ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(VelUAV,              ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(RRWriteUAV,          ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(NCWriteUAV,          ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(MomWriteUAV,         ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(SurfaceNormalsUAV_,  ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(NCRenderUAV,         ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(CustomDataUAV_,      ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                    };
                    RHICmdList.Transition(Transitions);
                }

                // Ping-pong: next frame's reads pull what this frame wrote
                // (RD's A/B + Repulsion's RR/NC all share the same index).
                Proxy->FlipRDPingPong();
            }
        });

    // Phase 4.4.1 / 4.4.4 — drop-counter and node-density readbacks.
    //
    // These EnqueueCopy on the IMMEDIATE command list, OUTSIDE any RDG pass —
    // the same escape used by the SDF-volume readback above and the pair-count
    // readback in the tonemap composite. The main sim pass (below) runs as an
    // FRDGAsyncTask under RDG ParallelExecute, and FRHIGPUBufferReadback's
    // internal sync-point asserts in ~FTaskBase when EnqueueCopy is bucketed
    // into a parallel-executed pass (PIE / Movie Render Queue). Recording the
    // copy here, at graph-build time, lands it in the command stream before
    // GraphBuilder.Execute() flushes this frame's sim pass — so it reads the
    // PREVIOUS frame's accumulated counts (before this frame's ClearUAV). For a
    // diagnostic that's polled a frame later anyway (top of this function), the
    // extra frame of lag is invisible.
    //
    // The sim pass transitions both buffers from ERHIAccess::Unknown each frame,
    // so leaving them in UAVCompute here is harmless; we restore to UAVCompute
    // (matching pair-count) for state consistency. Per-proxy *ReadbackPending
    // flags gate re-enqueue until the poll completes.
    {
        FRHICommandListImmediate& ImmCmdList = FRHICommandListImmediate::Get();
        for (FReactiveSplatSceneProxy* Proxy : Snapshot)
        {
            if (!Proxy) continue;
            FRHIBuffer* DropBuf = Proxy->GetDropCounterBuffer();
            FRHIGPUBufferReadback* Readback = Proxy->GetDropReadback();
            if (!DropBuf || !Readback || Proxy->IsDropReadbackPending()) continue;

            ImmCmdList.Transition(FRHITransitionInfo(DropBuf, ERHIAccess::Unknown, ERHIAccess::CopySrc));
            Readback->EnqueueCopy(ImmCmdList, DropBuf, sizeof(uint32));
            ImmCmdList.Transition(FRHITransitionInfo(DropBuf, ERHIAccess::CopySrc, ERHIAccess::UAVCompute));
            Proxy->SetDropReadbackPending(true);
        }

        for (FReactiveSplatSceneProxy* Proxy : Snapshot)
        {
            if (!Proxy) continue;
            FRHIBuffer*            NDBuf      = Proxy->GetNodeDensityBuffer();
            FRHIGPUBufferReadback* NDReadback = Proxy->GetNodeDensityReadback();
            const uint32           NumN       = Proxy->GetNumNodes();
            if (!NDBuf || !NDReadback || NumN == 0 || Proxy->IsNodeDensityReadbackPending()) continue;

            ImmCmdList.Transition(FRHITransitionInfo(NDBuf, ERHIAccess::Unknown, ERHIAccess::CopySrc));
            NDReadback->EnqueueCopy(ImmCmdList, NDBuf, NumN * sizeof(uint32));
            ImmCmdList.Transition(FRHITransitionInfo(NDBuf, ERHIAccess::CopySrc, ERHIAccess::UAVCompute));
            Proxy->SetNodeDensityReadbackPending(true);
        }
    }

    // =============================================================================
    // Gaussian raster pipeline — Canonical 3DGS for static-asset proxies.
    // Per frame, for each static proxy: project 3D Gaussians to screen-space 2D
    // covariance + depth, cull off-screen / sub-pixel splats into a compact list,
    // bitonic-sort the visible list by depth (ascending — drawn back-to-front
    // by indexing from the end), build indirect-args from final visible count.
    // The proxy's GetDynamicMeshElements consumes the indirect args + sorted
    // indices for the actual raster.
    // =============================================================================
    // Skip non-main view families (scene captures, reflection probes, planar
    // reflections, thumbnails). They share proxy buffers with the main view but
    // use different cameras — last-writer-wins races would scramble the sort.
    const FSceneView* PrimaryView = InViewFamily.Views.Num() > 0 ? InViewFamily.Views[0] : nullptr;
    const bool bIsAuxiliaryView = PrimaryView && (
        PrimaryView->bIsSceneCapture
        || PrimaryView->bIsReflectionCapture
        || PrimaryView->bIsPlanarReflection);
    if (!StaticSnapshot.IsEmpty() && PrimaryView && !bIsAuxiliaryView)
    {
        // Use Translated World Space (TWS) view matrix so the projection compute pass operates in the
        // same coordinate frame as Mode 0's vertex factory (which uses TransformLocalToTranslatedWorld)
        // and as the scene-depth gate (whose InvDeviceZToWorldZTransform decodes to TWS-linear depth).
        // Mismatched frames produced a ~150 UU position offset and broke the scene-depth occlusion gate.
        const FMatrix44f ViewMatrixF = FMatrix44f(PrimaryView->ViewMatrices.GetTranslatedViewMatrix());
        const FMatrix44f ProjMatrixF = FMatrix44f(PrimaryView->ViewMatrices.GetProjectionMatrix());
        const FIntRect ViewRect = PrimaryView->UnscaledViewRect;
        const FVector2f ViewportSizeF((float)ViewRect.Width(), (float)ViewRect.Height());
        const FMatrix& ProjFull = PrimaryView->ViewMatrices.GetProjectionMatrix();
        const FVector2f FocalLengthF(
            0.5f * ViewportSizeF.X * (float)ProjFull.M[0][0],
            0.5f * ViewportSizeF.Y * (float)ProjFull.M[1][1]);
        // SH color: camera position for SH view-direction calc. In TWS the camera origin lives at
        // ViewLocation + PreViewTranslation (typically (0,0,0) since PreViewTranslation = -ViewLocation,
        // but compute it explicitly so any view that overrides PreViewTranslation still works).
        const FVector PreViewTranslationD = PrimaryView->ViewMatrices.GetPreViewTranslation();
        const FVector CameraPosTWSD = FVector(PrimaryView->ViewLocation) + PreViewTranslationD;
        const FVector3f CameraPosWorldF(CameraPosTWSD);
        constexpr float MinScreenSizePxF = 0.0f;  // diagnostic: disable min-size cull to test flicker hypothesis
        const uint32 FrameNumberU = InViewFamily.FrameNumber;  // seed for r.SplatRHI.SHPermutation=2 Random
        const float WorldTimeF = (float)InViewFamily.Time.GetWorldTimeSeconds();  // animator for r.SplatRHI.SHColorXform=4 WaveColor

        GraphBuilder.AddPass(
            RDG_EVENT_NAME("SplatRHI_T3_StaticPipeline"),
            ERDGPassFlags::None,
            [StaticSnapshot, ViewMatrixF, ProjMatrixF, ViewportSizeF, FocalLengthF, MinScreenSizePxF, CameraPosWorldF, PreViewTranslationD, FrameNumberU, WorldTimeF]
            (FRDGAsyncTask, FRHIComputeCommandList& RHICmdList)
            {
                RHI_BREADCRUMB_EVENT_STAT(RHICmdList, SplatRHI_Projection, "SplatRHI Projection");

                TShaderMapRef<FSplatProjectCS>            ProjCS  (GetGlobalShaderMap(GMaxRHIFeatureLevel));
                TShaderMapRef<FSplatCullCS>               CullCS  (GetGlobalShaderMap(GMaxRHIFeatureLevel));
                TShaderMapRef<FSplatBuildIndirectArgsCS>  ArgsCS  (GetGlobalShaderMap(GMaxRHIFeatureLevel));
                TShaderMapRef<FSplatSortPadCS>            PadCS   (GetGlobalShaderMap(GMaxRHIFeatureLevel));
                TShaderMapRef<FSplatSortBitonicCS>        SortCS  (GetGlobalShaderMap(GMaxRHIFeatureLevel));
                FRHIComputeShader* ProjRHI  = ProjCS.GetComputeShader();
                FRHIComputeShader* CullRHI  = CullCS.GetComputeShader();
                FRHIComputeShader* ArgsRHI  = ArgsCS.GetComputeShader();
                FRHIComputeShader* PadRHI   = PadCS.GetComputeShader();
                FRHIComputeShader* SortRHI  = SortCS.GetComputeShader();

                for (FReactiveSplatSceneProxy* Proxy : StaticSnapshot)
                {
                    if (!Proxy) continue;
                    const int32 N = Proxy->GetNumSplats();
                    if (N <= 0) continue;

                    FRHIShaderResourceView*  PosSRV   = Proxy->GetPositionsSRV();
                    FRHIShaderResourceView*  RotSRV   = Proxy->GetRotationsSRV();
                    FRHIShaderResourceView*  ScaleSRV = Proxy->GetScalesSRV();
                    FRHIShaderResourceView*  CDSRV    = Proxy->GetCustomDataSRV();
                    FRHIShaderResourceView*  SHSRV    = Proxy->GetSHRestCoefsSRV();
                    FRHIUnorderedAccessView* CEUAV    = Proxy->GetColorEvaluatedUAV();
                    FRHIUnorderedAccessView* ProjUAV  = Proxy->GetProjectedDataUAV();
                    FRHIShaderResourceView*  ProjSRV  = Proxy->GetProjectedDataSRV();
                    FRHIUnorderedAccessView* VisIdxUAV = Proxy->GetVisibleIndicesUAV();
                    FRHIUnorderedAccessView* DepthKeysUAV = Proxy->GetDepthKeysUAV();
                    FRHIUnorderedAccessView* VisCntUAV = Proxy->GetVisibleCountUAV();
                    FRHIShaderResourceView*  VisCntSRV = Proxy->GetVisibleCountSRV();
                    FRHIUnorderedAccessView* IAUAV    = Proxy->GetIndirectArgsUAV();
                    if (!PosSRV || !RotSRV || !ScaleSRV || !CDSRV ||
                        !ProjUAV || !ProjSRV || !VisIdxUAV || !DepthKeysUAV ||
                        !VisCntUAV || !VisCntSRV || !IAUAV)
                    {
                        continue;
                    }

                    // Compose LocalToTranslatedWorld in double precision before float cast.
                    // The translation row of absolute-world LocalToWorld can carry large values;
                    // adding PreViewTranslation (typically -ViewLocation) in double then casting
                    // produces a small TWS translation that survives single-precision cleanly.
                    FMatrix LocalToTranslatedWorldD = Proxy->GetLocalToWorld();
                    LocalToTranslatedWorldD.M[3][0] += PreViewTranslationD.X;
                    LocalToTranslatedWorldD.M[3][1] += PreViewTranslationD.Y;
                    LocalToTranslatedWorldD.M[3][2] += PreViewTranslationD.Z;
                    const FMatrix44f LocalToWorldF = FMatrix44f(LocalToTranslatedWorldD);

                    // -------- Clear VisibleCount to 0 --------
                    {
                        RHICmdList.Transition(FRHITransitionInfo(VisCntUAV, ERHIAccess::Unknown, ERHIAccess::UAVCompute));
                        RHICmdList.ClearUAVUint(VisCntUAV, FUintVector4(0, 0, 0, 0));
                        RHICmdList.Transition(FRHITransitionInfo(VisCntUAV, ERHIAccess::UAVCompute, ERHIAccess::UAVCompute));
                    }

                    // -------- Pass 1: Project (+ SH eval + ColorEvaluated write) --------
                    {
                        const FRHITransitionInfo ProjTrans[] = {
                            FRHITransitionInfo(ProjUAV, ERHIAccess::Unknown, ERHIAccess::UAVCompute),
                            FRHITransitionInfo(CEUAV,   ERHIAccess::Unknown, ERHIAccess::UAVCompute),
                        };
                        RHICmdList.Transition(ProjTrans);
                        SetComputePipelineState(RHICmdList, ProjRHI);
                        FRHIBatchedShaderParameters& B = RHICmdList.GetScratchShaderParameters();
                        SetSRVParameter(B, ProjCS->PositionsParam, PosSRV);
                        SetSRVParameter(B, ProjCS->RotationsParam, RotSRV);
                        SetSRVParameter(B, ProjCS->ScalesParam, ScaleSRV);
                        SetSRVParameter(B, ProjCS->CustomDataParam, CDSRV);
                        // SH SRV may be null if asset had no f_rest_*; bind CustomData SRV as
                        // stand-in — format must match (Buffer<float>), so PosSRV (Buffer<float4>)
                        // would D3D12-validation-fail and silently break the dispatch.
                        SetSRVParameter(B, ProjCS->SHRestCoefsParam, SHSRV ? SHSRV : CDSRV);
                        SetUAVParameter(B, ProjCS->ProjectedDataParam, ProjUAV);
                        SetUAVParameter(B, ProjCS->ColorEvaluatedParam, CEUAV);
                        SetShaderValue(B, ProjCS->LocalToWorldParam, LocalToWorldF);
                        SetShaderValue(B, ProjCS->ViewMatrixParam, ViewMatrixF);
                        SetShaderValue(B, ProjCS->ProjMatrixParam, ProjMatrixF);
                        SetShaderValue(B, ProjCS->ViewportSizeParam, ViewportSizeF);
                        SetShaderValue(B, ProjCS->FocalLengthParam, FocalLengthF);
                        SetShaderValue(B, ProjCS->NumSplatsParam, (uint32)N);
                        SetShaderValue(B, ProjCS->NumCustomDataFloatsParam, (uint32)Proxy->GetNumCustomDataFloats());
                        // Phase 2B: BranchSplatStart gates the noise-jitter path. Mirror the
                        // same SDFSrc==3 check the activation pipeline uses — if the union
                        // feature isn't live, set start = N so the test never fires.
                        const bool bBranchActive = Proxy->GetStaticAssetMode()
                            && CVarSplatRHISDFUnion.GetValueOnRenderThread() != 0
                            && Proxy->HasSDFVolume() && Proxy->GetNumEdges() > 0;
                        SetShaderValue(B, ProjCS->BranchSplatStartParam,
                            bBranchActive ? (uint32)Proxy->GetNumInitialActiveAtSpawn() : (uint32)N);
                        SetShaderValue(B, ProjCS->BranchNoiseFrequencyParam,
                            FMath::Max(CVarSplatRHIBranchNoiseFrequency.GetValueOnRenderThread(), 0.f));
                        SetShaderValue(B, ProjCS->BranchSizeJitterParam,
                            FMath::Clamp(CVarSplatRHIBranchSizeJitter.GetValueOnRenderThread(), 0.f, 1.f));
                        SetShaderValue(B, ProjCS->BranchTiltJitterParam,
                            FMath::Clamp(CVarSplatRHIBranchTiltJitter.GetValueOnRenderThread(), 0.f, 1.f));
                        SetShaderValue(B, ProjCS->HasSHRestParam, Proxy->HasSHRest() ? 1u : 0u);
                        const uint32 SHMaxDegree = (uint32)FMath::Clamp(
                            CVarSplatRHISHMaxDegree.GetValueOnRenderThread(), 0, 3);
                        SetShaderValue(B, ProjCS->SHMaxDegreeParam, SHMaxDegree);
                        const uint32 SHDebugMode = (uint32)FMath::Clamp(
                            CVarSplatRHISHDebug.GetValueOnRenderThread(), 0, 2);
                        SetShaderValue(B, ProjCS->SHDebugModeParam, SHDebugMode);
                        const uint32 SHPermutation = (uint32)FMath::Clamp(
                            CVarSplatRHISHPermutation.GetValueOnRenderThread(), 0, 5);
                        SetShaderValue(B, ProjCS->SHPermutationParam, SHPermutation);
                        SetShaderValue(B, ProjCS->SHPermutationSeedParam, FrameNumberU);
                        const uint32 SHColorXform = (uint32)FMath::Clamp(
                            CVarSplatRHISHColorXform.GetValueOnRenderThread(), 0, 7);
                        SetShaderValue(B, ProjCS->SHColorXformParam, SHColorXform);
                        SetShaderValue(B, ProjCS->ColorXformTimeParam, WorldTimeF);
                        const uint32 SHVolumeXform = (uint32)FMath::Clamp(
                            CVarSplatRHISHVolumeXform.GetValueOnRenderThread(), 0, 4);
                        SetShaderValue(B, ProjCS->SHVolumeXformParam, SHVolumeXform);
                        const float SHXformStrength =
                            CVarSplatRHISHColorXformStrength.GetValueOnRenderThread();
                        SetShaderValue(B, ProjCS->SHXformStrengthParam, SHXformStrength);
                        const uint32 SHBandMod = (uint32)FMath::Clamp(
                            CVarSplatRHISHBandMod.GetValueOnRenderThread(), 0, 6);
                        SetShaderValue(B, ProjCS->SHBandModParam, SHBandMod);
                        SetShaderValue(B, ProjCS->CameraPosWorldParam, CameraPosWorldF);
                        SetShaderValue(B, ProjCS->SHBasisInverseParam, Proxy->GetSHBasisInverseMatrix());
                        RHICmdList.SetBatchedShaderParameters(ProjRHI, B);
                        RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(N, 64), 1, 1);
                        if (RHICmdList.NeedsShaderUnbinds())
                        {
                            FRHIBatchedShaderUnbinds& U = RHICmdList.GetScratchShaderUnbinds();
                            UnsetSRVParameter(U, ProjCS->PositionsParam);
                            UnsetSRVParameter(U, ProjCS->RotationsParam);
                            UnsetSRVParameter(U, ProjCS->ScalesParam);
                            UnsetSRVParameter(U, ProjCS->CustomDataParam);
                            UnsetSRVParameter(U, ProjCS->SHRestCoefsParam);
                            UnsetUAVParameter(U, ProjCS->ProjectedDataParam);
                            UnsetUAVParameter(U, ProjCS->ColorEvaluatedParam);
                            RHICmdList.SetBatchedShaderUnbinds(ProjRHI, U);
                        }
                        // ColorEvaluated → SRV for VF read.
                        RHICmdList.Transition(FRHITransitionInfo(CEUAV, ERHIAccess::UAVCompute, ERHIAccess::SRVMask));
                    }

                    // Project → Cull: ProjUAV becomes SRV input.
                    RHICmdList.Transition(FRHITransitionInfo(ProjUAV, ERHIAccess::UAVCompute, ERHIAccess::SRVCompute));

                    // -------- Pass 2: Cull --------
                    {
                        const FRHITransitionInfo CullTrans[] = {
                            FRHITransitionInfo(VisIdxUAV,    ERHIAccess::Unknown, ERHIAccess::UAVCompute),
                            FRHITransitionInfo(DepthKeysUAV, ERHIAccess::Unknown, ERHIAccess::UAVCompute),
                        };
                        RHICmdList.Transition(CullTrans);

                        SetComputePipelineState(RHICmdList, CullRHI);
                        FRHIBatchedShaderParameters& B = RHICmdList.GetScratchShaderParameters();
                        SetSRVParameter(B, CullCS->ProjectedDataParam, ProjSRV);
                        SetUAVParameter(B, CullCS->VisibleIndicesParam, VisIdxUAV);
                        SetUAVParameter(B, CullCS->DepthKeysParam, DepthKeysUAV);
                        SetUAVParameter(B, CullCS->VisibleCountParam, VisCntUAV);
                        SetShaderValue(B, CullCS->ViewportSizeParam, ViewportSizeF);
                        SetShaderValue(B, CullCS->MinScreenSizePxParam, MinScreenSizePxF);
                        SetShaderValue(B, CullCS->NumSplatsParam, (uint32)N);
                        RHICmdList.SetBatchedShaderParameters(CullRHI, B);
                        RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp(N, 64), 1, 1);
                        if (RHICmdList.NeedsShaderUnbinds())
                        {
                            FRHIBatchedShaderUnbinds& U = RHICmdList.GetScratchShaderUnbinds();
                            UnsetSRVParameter(U, CullCS->ProjectedDataParam);
                            UnsetUAVParameter(U, CullCS->VisibleIndicesParam);
                            UnsetUAVParameter(U, CullCS->DepthKeysParam);
                            UnsetUAVParameter(U, CullCS->VisibleCountParam);
                            RHICmdList.SetBatchedShaderUnbinds(CullRHI, U);
                        }
                    }

                    // Cull → BuildArgs: VisCntUAV becomes SRV input.
                    RHICmdList.Transition(FRHITransitionInfo(VisCntUAV, ERHIAccess::UAVCompute, ERHIAccess::SRVCompute));

                    // -------- Pass 3: Build indirect args --------
                    {
                        RHICmdList.Transition(FRHITransitionInfo(IAUAV, ERHIAccess::IndirectArgs, ERHIAccess::UAVCompute));
                        SetComputePipelineState(RHICmdList, ArgsRHI);
                        FRHIBatchedShaderParameters& B = RHICmdList.GetScratchShaderParameters();
                        SetSRVParameter(B, ArgsCS->VisibleCountParam, VisCntSRV);
                        SetUAVParameter(B, ArgsCS->IndirectArgsParam, IAUAV);
                        RHICmdList.SetBatchedShaderParameters(ArgsRHI, B);
                        RHICmdList.DispatchComputeShader(1, 1, 1);
                        if (RHICmdList.NeedsShaderUnbinds())
                        {
                            FRHIBatchedShaderUnbinds& U = RHICmdList.GetScratchShaderUnbinds();
                            UnsetSRVParameter(U, ArgsCS->VisibleCountParam);
                            UnsetUAVParameter(U, ArgsCS->IndirectArgsParam);
                            RHICmdList.SetBatchedShaderUnbinds(ArgsRHI, U);
                        }
                        RHICmdList.Transition(FRHITransitionInfo(IAUAV, ERHIAccess::UAVCompute, ERHIAccess::IndirectArgs));
                    }

                    // -------- Pass 4: Bitonic sort --------
                    // Padded slots [NumSplats, PaddedCount) initialized with sentinel
                    // at CreateRTR (one-time). Cull writes deterministic keys to
                    // slots [0, NumSplats). Sort operates over full PaddedCount.
                    const bool bDoSort = CVarSplatRHIGaussianRasterSort.GetValueOnRenderThread() != 0;
                    uint32 PaddedCount = 1;
                    while ((int32)PaddedCount < N) PaddedCount <<= 1;
                    if (bDoSort)
                    for (uint32 ChunkSize = 2; ChunkSize <= PaddedCount; ChunkSize <<= 1)
                    {
                        for (uint32 SubChunk = ChunkSize >> 1; SubChunk > 0; SubChunk >>= 1)
                        {
                            // Each pass writes to VisIdx/DepthKeys; insert UAV barriers.
                            const FRHITransitionInfo SortTrans[] = {
                                FRHITransitionInfo(VisIdxUAV,    ERHIAccess::UAVCompute, ERHIAccess::UAVCompute),
                                FRHITransitionInfo(DepthKeysUAV, ERHIAccess::UAVCompute, ERHIAccess::UAVCompute),
                            };
                            RHICmdList.Transition(SortTrans);

                            SetComputePipelineState(RHICmdList, SortRHI);
                            FRHIBatchedShaderParameters& B = RHICmdList.GetScratchShaderParameters();
                            SetUAVParameter(B, SortCS->KeysParam, DepthKeysUAV);
                            SetUAVParameter(B, SortCS->ValuesParam, VisIdxUAV);
                            SetSRVParameter(B, SortCS->VisibleCountParam, VisCntSRV);
                            SetShaderValue(B, SortCS->SortChunkParam, ChunkSize);
                            SetShaderValue(B, SortCS->SubChunkParam, SubChunk);
                            SetShaderValue(B, SortCS->PaddedCountParam, PaddedCount);
                            RHICmdList.SetBatchedShaderParameters(SortRHI, B);
                            RHICmdList.DispatchComputeShader(FMath::DivideAndRoundUp((int32)PaddedCount, 256), 1, 1);
                            if (RHICmdList.NeedsShaderUnbinds())
                            {
                                FRHIBatchedShaderUnbinds& U = RHICmdList.GetScratchShaderUnbinds();
                                UnsetUAVParameter(U, SortCS->KeysParam);
                                UnsetUAVParameter(U, SortCS->ValuesParam);
                                UnsetSRVParameter(U, SortCS->VisibleCountParam);
                                RHICmdList.SetBatchedShaderUnbinds(SortRHI, U);
                            }
                        }
                    }

                    // Sort done — release VisIdx + DepthKeys for raster consumption.
                    const FRHITransitionInfo FinalTrans[] = {
                        FRHITransitionInfo(VisIdxUAV,    ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(DepthKeysUAV, ERHIAccess::UAVCompute, ERHIAccess::SRVMask),
                        FRHITransitionInfo(ProjUAV,      ERHIAccess::SRVCompute, ERHIAccess::SRVMask),
                    };
                    RHICmdList.Transition(FinalTrans);
                }
            });
    }
}

// =============================================================================
// Option 3 plumbing — gamma-space SplatRT + post-tonemap composite
// =============================================================================
//
// Step (a) (shipped): subscribe to EPostProcessingPass::Tonemap, verify the
// callback fires AFTER the tonemap pass by clearing to magenta. PIE went fully
// magenta -> architecture viable.
//
// Step (b) (this commit): allocate a view-sized R16G16B16A16_FLOAT SplatRT,
// dispatch a test-pattern compute (a centered cyan disc, premultiplied, in
// gamma space) into it, composite over post-tonemap scene color via
// gamma-space OVER blend. Proves the RT-allocation -> compute-raster ->
// pixel-composite plumbing works end-to-end before real splat data is wired
// up in step (c)+.

// -- Test-pattern compute shader (placeholder for the real splat raster, c-e) --
class FSplatTestPatternCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTestPatternCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTestPatternCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, OutSplatRT)
        SHADER_PARAMETER(FIntPoint, SplatRTResolution)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTestPatternCS, "/SplatRHI/Private/SplatRHI_TestPattern.usf", "MainCS", SF_Compute);


// -- Gamma-space OVER composite pixel shader --
class FSplatCompositePS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatCompositePS);
    SHADER_USE_PARAMETER_STRUCT(FSplatCompositePS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, SplatRTTexture)
        SHADER_PARAMETER_SAMPLER(SamplerState,  SplatRTSampler)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, SceneColorTexture)
        SHADER_PARAMETER_SAMPLER(SamplerState,  SceneColorSampler)
        RENDER_TARGET_BINDING_SLOTS()
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatCompositePS, "/SplatRHI/Private/SplatRHI_Composite.usf", "MainPS", SF_Pixel);


// -- Step (e.2): per-splat tile assignment with COUNT_ONLY / WRITE permutation --
// Two-pass Kerbl-style architecture. COUNT_ONLY=true counts per-tile entries
// (no writes); COUNT_ONLY=false uses TileSplatOffsets from the prefix-scan to
// write entries into the flat global TileSplatEntries buffer at slot
// (Offset[t] + atomic-allocated cursor).
class FSplatTileAssignCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTileAssignCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTileAssignCS, FGlobalShader);

    class FCountOnlyDim          : SHADER_PERMUTATION_BOOL("COUNT_ONLY");
    class FKeepThresholdGateDim  : SHADER_PERMUTATION_BOOL("KEEP_THRESHOLD_GATE");
    using FPermutationDomain = TShaderPermutationDomain<FCountOnlyDim, FKeepThresholdGateDim>;

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_SRV(Buffer<float>,           ProjectedData)
        SHADER_PARAMETER_SRV(Buffer<uint>,            VisibleIndices)
        SHADER_PARAMETER_SRV(Buffer<uint>,            DepthKeys)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>,  TileSplatCounts)
        // SRV used only by COUNT_ONLY=false; bound to a dummy buffer in the
        // count pass so the parameter struct stays uniform across permutations.
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,    TileSplatOffsets)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint2>, TileSplatEntries)
        // SRVs used only by KEEP_THRESHOLD_GATE=true (Option 2 WRITE pass). Other
        // permutations bind a 1-element dummy. Declared unconditionally in the
        // shader so the parameter slot is uniform across permutations.
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,    TileKeepThresholds)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,    DepthMinMax)
        SHADER_PARAMETER(uint32,    NumSplats)
        SHADER_PARAMETER(int32,     TileSize)
        SHADER_PARAMETER(FIntPoint, TileGridSize)
        SHADER_PARAMETER(uint32,    MaxTilesPerSplatBudget)
        SHADER_PARAMETER(int32,     MaxTilesPerSplatRadius)
        SHADER_PARAMETER(float,     FocalLengthX)
        SHADER_PARAMETER(int32,     AspectClamp)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        if (!IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5))
        {
            return false;
        }
        // KEEP_THRESHOLD_GATE only makes sense on the WRITE pass (COUNT_ONLY=false).
        // Skip the (COUNT_ONLY=true, KEEP_THRESHOLD_GATE=true) cell.
        FPermutationDomain Perm(Parameters.PermutationId);
        if (Perm.Get<FCountOnlyDim>() && Perm.Get<FKeepThresholdGateDim>())
        {
            return false;
        }
        return true;
    }

    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
        OutEnvironment.SetDefine(TEXT("NUM_BUCKETS"), GSplatTileHistogramBuckets);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTileAssignCS, "/SplatRHI/Private/SplatRHI_TileAssign.usf", "MainCS", SF_Compute);


// -- Step (e.2): exclusive prefix-sum scan over TileSplatCounts --
// Workgroup-parallel two-level scan. Handles up to 8192 tiles in a single
// workgroup; sufficient for 1080p/1440p. 4K+ would need a multi-workgroup variant.
class FSplatTilePrefixScanCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTilePrefixScanCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTilePrefixScanCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,   TileSplatCounts)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>, TileSplatOffsets)
        SHADER_PARAMETER(uint32, NumTiles)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTilePrefixScanCS, "/SplatRHI/Private/SplatRHI_TilePrefixScan.usf", "MainCS", SF_Compute);


// -- Option 2 (depth-aware drop) Pass 0: per-splat min/max DepthKey --
// Atomic-min/max over all non-culled DepthKeys into a 2-element buffer.
// Used by the histogram + gated-write passes to normalize DepthKey into
// [0, NUM_BUCKETS-1] across the actual scene range. Bucketing by raw bit
// extraction (e.g. top 6 bits of DepthKey) fails for typical scenes — the
// float bit pattern's high bits are constant over narrow octave ranges,
// collapsing the histogram into one bucket and triggering the cutoff to
// drop everything.
class FSplatDepthMinMaxCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatDepthMinMaxCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatDepthMinMaxCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_SRV(Buffer<uint>, DepthKeys)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>, DepthMinMax)
        SHADER_PARAMETER(uint32, NumSplats)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatDepthMinMaxCS, "/SplatRHI/Private/SplatRHI_DepthMinMax.usf", "MainCS", SF_Compute);


// -- Option 2 (depth-aware drop) Pass 1a: per-splat count + bucket histogram --
// Replaces FSplatTileAssignCS COUNT_ONLY pass when r.SplatRHI.SortStrategy==1.
// Writes TileSplatCounts (raw totals) AND TileDepthHist (per-tile 64-bucket
// depth distribution) in one AABB-iteration sweep. The cutoff pass then walks
// the histogram per tile to find a per-tile keep-threshold.
class FSplatTileHistogramCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTileHistogramCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTileHistogramCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_SRV(Buffer<float>, ProjectedData)
        SHADER_PARAMETER_SRV(Buffer<uint>,  VisibleIndices)
        SHADER_PARAMETER_SRV(Buffer<uint>,  DepthKeys)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>, TileSplatCounts)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>, TileDepthHist)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,   DepthMinMax)
        SHADER_PARAMETER(uint32,    NumSplats)
        SHADER_PARAMETER(int32,     TileSize)
        SHADER_PARAMETER(FIntPoint, TileGridSize)
        SHADER_PARAMETER(uint32,    MaxTilesPerSplatBudget)
        SHADER_PARAMETER(int32,     MaxTilesPerSplatRadius)
        SHADER_PARAMETER(float,     FocalLengthX)
        SHADER_PARAMETER(int32,     AspectClamp)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
        OutEnvironment.SetDefine(TEXT("NUM_BUCKETS"), GSplatTileHistogramBuckets);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTileHistogramCS, "/SplatRHI/Private/SplatRHI_TileHistogram.usf", "MainCS", SF_Compute);


// -- Option 2 (depth-aware drop) Pass 1b: per-tile keep-threshold scan --
// Per tile, scans the histogram from close-to-far buckets and finds the
// lowest bucket K whose cumulative count fits in SORT_SIZE. Writes
// TileKeepThresholds[t] = K AND overwrites TileSplatCounts[t] with the
// post-drop cumulative — so the subsequent prefix-sum scan sizes the flat
// entry buffer to the post-drop totals.
class FSplatTileCutoffCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTileCutoffCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTileCutoffCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>, TileSplatCounts)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,   TileDepthHist)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>, TileKeepThresholds)
        SHADER_PARAMETER(uint32, NumTiles)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }

    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
        OutEnvironment.SetDefine(TEXT("NUM_BUCKETS"), GSplatTileHistogramBuckets);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTileCutoffCS, "/SplatRHI/Private/SplatRHI_TileCutoff.usf", "MainCS", SF_Compute);


// -- Option 3 (global radix sort) Pass 1: per-splat pair generation --
// Each visible splat iterates its tile-AABB and emits one
// (CompositeKey, SplatIdx) pair per touched tile into a globally-atomic-
// allocated slot in typed (RWBuffer<uint>) Key/Value buffers. Typed buffers
// are required by FGPUSort.cpp's SortGPUBuffers — it operates on
// FRHIBuffer with BUF_VertexBuffer | BUF_ShaderResource | BUF_UnorderedAccess
// (i.e. RDG CreateVertexBuffer + CreateSRV/CreateUAV with PF_R32_UINT).
class FSplatPairGenCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatPairGenCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatPairGenCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_SRV(Buffer<float>, ProjectedData)
        SHADER_PARAMETER_SRV(Buffer<uint>,  VisibleIndices)
        SHADER_PARAMETER_SRV(Buffer<uint>,  DepthKeys)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,    DepthMinMax)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>,            OutKeys)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>,            OutValues)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>,  TotalPairCount)
        SHADER_PARAMETER(uint32,    NumSplats)
        SHADER_PARAMETER(int32,     TileSize)
        SHADER_PARAMETER(FIntPoint, TileGridSize)
        SHADER_PARAMETER(uint32,    MaxTilesPerSplatBudget)
        SHADER_PARAMETER(int32,     MaxTilesPerSplatRadius)
        SHADER_PARAMETER(float,     FocalLengthX)
        SHADER_PARAMETER(int32,     AspectClamp)
        SHADER_PARAMETER(uint32,    TileShift)
        SHADER_PARAMETER(uint32,    MaxPairCount)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatPairGenCS, "/SplatRHI/Private/SplatRHI_PairGen.usf", "MainCS", SF_Compute);


// -- Option 3 (global radix sort) Pass 3a: per-tile binary-search boundary --
// Once SortGPUBuffers has sorted the (Key, Value) stream globally, each tile
// is a contiguous run. One thread per tile performs lower_bound + upper_bound
// over the sorted key stream to extract [Start, End). Empty tiles get
// Count = 0 naturally (Start == End).
class FSplatTileBoundaryCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTileBoundaryCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTileBoundaryCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>,             SortedKeys)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>, TileSplatCounts)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>, TileSplatOffsets)
        SHADER_PARAMETER(uint32, NumTiles)
        SHADER_PARAMETER(uint32, MaxPairCount)
        SHADER_PARAMETER(uint32, DepthBits)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTileBoundaryCS, "/SplatRHI/Private/SplatRHI_TileBoundary.usf", "MainCS", SF_Compute);


// -- Option 3 (global radix sort) Pass 3b: re-pack sorted stream into uint2 --
// Writes TileSplatEntries[Slot] = uint2(SplatIdx, CompositeKey) so the
// existing FSplatTileRasterCS path consumes the strategy-2 output unchanged
// (raster reads .x = SplatIdx; .y is informational under strategy 2).
class FSplatTileRepackCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTileRepackCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTileRepackCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>,              SortedKeys)
        SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>,              SortedValues)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint2>, TileSplatEntries)
        SHADER_PARAMETER(uint32, NumTiles)
        SHADER_PARAMETER(uint32, MaxPairCount)
        SHADER_PARAMETER(uint32, DepthBits)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTileRepackCS, "/SplatRHI/Private/SplatRHI_TileRepack.usf", "MainCS", SF_Compute);


// -- Step (d): per-tile depth sort --
// One thread per tile; insertion-sorts that tile's entry list by depth key
// ascending (== back-to-front given the cull's 0xFFFFFFFF - asuint(z) idiom).
// V1 sacrifices peak performance for shader simplicity; revisit with a
// workgroup-shared-memory bitonic if profiling shows it's hot.
class FSplatTileSortCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTileSortCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTileSortCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,    TileSplatCounts)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,    TileSplatOffsets)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint2>, TileSplatEntries)
        SHADER_PARAMETER(uint32, NumTiles)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTileSortCS, "/SplatRHI/Private/SplatRHI_TileSort.usf", "MainCS", SF_Compute);


// -- Step (e): per-tile Gaussian splat raster --
// One workgroup per tile (16x16 threads, one per pixel). Each thread iterates
// its tile's sorted entry list back-to-front, evaluates the 2D Gaussian, and
// OVER-blends premultiplied contributions into SplatRT. No atomics needed —
// each thread owns its pixel exclusively. Early-outs at alpha > 0.99.
class FSplatTileRasterCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTileRasterCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTileRasterCS, FGlobalShader);

    class FUncappedDim       : SHADER_PERMUTATION_BOOL("UNCAPPED");
    class FSceneDepthGateDim : SHADER_PERMUTATION_BOOL("SCENE_DEPTH_GATE");
    using FPermutationDomain = TShaderPermutationDomain<FUncappedDim, FSceneDepthGateDim>;

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_SRV(Buffer<float>, ProjectedData)
        SHADER_PARAMETER_SRV(Buffer<float>, ColorEvaluated)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,  TileSplatCounts)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,  TileSplatOffsets)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint2>, TileSplatEntries)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>,    OutSplatRT)
        // Step (f) — loose scene depth + InvDeviceZ params. Avoids
        // FSceneTextureShaderParameters (which forces both desktop+mobile UBs to
        // be bound) and SceneTexturesCommon.ush (which needs the View UB for
        // ConvertFromDeviceZ). We sample the texture directly and inline the
        // 4-float Z-conversion formula from Common.ush:1382.
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D,  SceneDepthTexture)
        SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
        SHADER_PARAMETER(FIntPoint, SplatRTResolution)
        // UnscaledViewRect.Min within the SplatRT (= scene-color extent). SplatCenter
        // in ProjectedData lives in view-rect-relative coords ([0, ViewRect.Size)), but
        // the composite samples SplatRT at texture-absolute UVs derived from
        // InputColor.ViewRect via FScreenPassVS. Offsetting the write by ViewRectMin
        // lands splats at the same texture coords the composite reads from. Editor PIE
        // windows + split-screen + post-resize states all hit ViewRect.Min != (0, 0).
        SHADER_PARAMETER(FIntPoint, ViewRectMin)
        SHADER_PARAMETER(int32,     TileSize)
        SHADER_PARAMETER(FIntPoint, TileGridSize)
        SHADER_PARAMETER(float,     FocalLengthX)
        // Runtime flag (not a permutation) — when SCENE_DEPTH_GATE=1 and this is
        // nonzero, bypass raster and emit linearized scene depth for binding viz.
        SHADER_PARAMETER(int32,     VisualizeSceneDepth)
        // Runtime flag — 0 = soft CDF-erf attenuation (uses σ_z = ProjectedData[8]),
        // 1 = hard binary cutoff at splat center. Permutation count stays at 4
        // (UNCAPPED × SCENE_DEPTH_GATE); the soft/hard difference is a branch.
        SHADER_PARAMETER(int32,     HardGateMode)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTileRasterCS, "/SplatRHI/Private/SplatRHI_TileRaster.usf", "MainCS", SF_Compute);


// -- Step (c): tile-occupancy heatmap visualization --
// Reads TileSplatCounts (built by FSplatTileAssignCS) and writes a per-pixel
// heatmap into SplatRT. Cold-to-warm colormap + thin tile-border tint.
class FSplatTileDebugCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSplatTileDebugCS);
    SHADER_USE_PARAMETER_STRUCT(FSplatTileDebugCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, TileSplatCounts)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>,   OutSplatRT)
        SHADER_PARAMETER(FIntPoint, SplatRTResolution)
        SHADER_PARAMETER(int32,     TileSize)
        SHADER_PARAMETER(FIntPoint, TileGridSize)
        SHADER_PARAMETER(float,     CountColorScale)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};
IMPLEMENT_GLOBAL_SHADER(FSplatTileDebugCS, "/SplatRHI/Private/SplatRHI_TileDebug.usf", "MainCS", SF_Compute);


void FReactiveSplatViewExtension::SubscribeToPostProcessingPass(
    EPostProcessingPass Pass,
    const FSceneView& InView,
    FPostProcessingPassDelegateArray& InOutPassCallbacks,
    bool bIsPassEnabled)
{
    if (Pass != EPostProcessingPass::Tonemap || !bIsPassEnabled)
    {
        return;
    }
    if (CVarSplatRHITonemapSpike.GetValueOnRenderThread() == 0)
    {
        return;
    }

    InOutPassCallbacks.Add(FPostProcessingPassDelegate::CreateLambda(
        [](FRDGBuilder& GraphBuilder,
           const FSceneView& View,
           const FPostProcessMaterialInputs& Inputs) -> FScreenPassTexture
        {
            Inputs.Validate();

            // Resolve post-tonemap scene color to a 2D texture (handles
            // array-slice case for VR / dynamic-res transparently).
            const FScreenPassTexture InputColor =
                Inputs.ReturnUntouchedSceneColorForPostProcessing(GraphBuilder);

            // Composite output (write-target).
            FScreenPassRenderTarget Output = Inputs.OverrideOutput;
            if (!Output.IsValid())
            {
                Output = FScreenPassRenderTarget::CreateFromInput(
                    GraphBuilder,
                    InputColor,
                    ERenderTargetLoadAction::ENoAction,
                    TEXT("SplatRHI.CompositeOutput"));
            }

            // Gamma-space splat accumulation RT (matches scene-color extent so
            // a shared UV samples both consistently). Cleared to black by
            // FClearValueBinding so untouched pixels contribute α=0.
            const FIntPoint SplatRTExtent = InputColor.Texture->Desc.Extent;
            const FRDGTextureDesc SplatRTDesc = FRDGTextureDesc::Create2D(
                SplatRTExtent,
                PF_FloatRGBA,
                FClearValueBinding::Black,
                TexCreate_ShaderResource | TexCreate_UAV);
            FRDGTextureRef SplatRT = GraphBuilder.CreateTexture(SplatRTDesc, TEXT("SplatRHI.SplatRT"));

            // Explicit clear via UAV path (texture has TexCreate_UAV but not
            // TexCreate_RenderTargetable — AddClearRenderTargetPass would
            // submit an invalid RTV bind and D3D12 closes the command list
            // with E_INVALIDARG). Step (c+) only touches tile-covered pixels,
            // so this clear is load-bearing forward.
            AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(SplatRT), FLinearColor::Black);

            const int32 SpikeMode = CVarSplatRHISpikeMode.GetValueOnRenderThread();

            if (SpikeMode == 1 || SpikeMode == 2)
            {
                // Step (e.2) Kerbl-style tile-build: count → prefix-scan → clear →
                // write → sort → visualize. Six passes, no fixed per-tile cap.
                TArray<FReactiveSplatSceneProxy*> ProxyList;
                for (FReactiveSplatSceneProxy* P : ReactiveSplat::GActiveProxies)
                {
                    if (!P || !P->IsRegisteredAndAlive()) continue;
                    // Same world-scoping guard as the enlistment loop: GActiveProxies is
                    // global across worlds, so without this the composite rasters the
                    // editor-world proxy too — and since its projection didn't run for this
                    // view family, its stale screen-space ProjectedData glues splats to the
                    // screen. Only raster proxies belonging to the world being rendered.
                    const bool bWorldMatch = !View.Family || !View.Family->Scene
                        || &P->GetScene() == View.Family->Scene;
                    if (bWorldMatch && P->GetStaticAssetMode() && P->GetUseGaussianRasterPipeline())
                    {
                        ProxyList.Add(P);
                    }
                }

                // Composite is single-proxy today. The binning passes below bin EVERY proxy
                // into shared per-tile entry lists, but the raster resolves those entries
                // against ProxyList[0]'s ProjectedData/ColorEvaluated only (see the raster
                // dispatch). PairGen writes proxy-LOCAL splat indices with no per-proxy base,
                // so a 2nd proxy's entries alias into [0]'s buffers and — if it has more
                // splats than [0] — read out of bounds (garbage / possible GPU hang). Until
                // the composite is made multi-proxy, render only the first and warn loudly
                // rather than risk the OOB. RenderMode 0 (legacy VF) handles N actors fine.
                // See .scratch/multi-proxy-composite/issues/01-composite-single-proxy.md.
                if (ProxyList.Num() > 1)
                {
                    static double LastMultiProxyWarnTime = 0.0;
                    const double Now = FPlatformTime::Seconds();
                    if (Now - LastMultiProxyWarnTime > 5.0)
                    {
                        UE_LOG(LogTemp, Warning,
                            TEXT("[SplatRHI] Composite (RenderMode 1) is single-proxy: %d static-asset splat actors in ")
                            TEXT("this world — rendering only the first. Use RenderMode 0 for multiple actors. ")
                            TEXT("See .scratch/multi-proxy-composite."),
                            ProxyList.Num());
                        LastMultiProxyWarnTime = Now;
                    }
                    ProxyList.SetNum(1);
                }

                const FIntPoint ViewportSize = View.UnscaledViewRect.Size();
                // #3 TileSize: CVar clamped to a multiple of 16 in [16,64]. Everything
                // downstream (TileGridSize, NumTiles, the raster dispatch) flows from
                // this; the raster shader strides each thread over (TileSize/16)^2 px.
                const int32     TileSize     = FMath::Clamp(
                    CVarSplatRHITileSize.GetValueOnRenderThread() / 16, 1, 4) * 16;
                const FIntPoint TileGridSize(
                    FMath::DivideAndRoundUp(ViewportSize.X, TileSize),
                    FMath::DivideAndRoundUp(ViewportSize.Y, TileSize));
                const int32     NumTiles     = TileGridSize.X * TileGridSize.Y;

                // Per-splat AABB budget: cap each splat to MaxTilesPerSplatBudget tiles,
                // clamped symmetrically around its center. Buffer-safety: total entries
                // <= sum(NumSplats per proxy) * Budget, so TileSplatEntries is sized to fit.
                const uint32 MaxTilesPerSplatBudget = (uint32)FMath::Clamp(
                    CVarSplatRHIMaxTilesPerSplatBudget.GetValueOnRenderThread(), 1, 256);
                // R such that (2R+1)^2 <= Budget — gives symmetric square AABB cap.
                const int32 MaxTilesPerSplatRadius =
                    (FMath::FloorToInt(FMath::Sqrt((float)MaxTilesPerSplatBudget)) - 1) / 2;
                // #2 AspectClamp: 0 = square (legacy), 1 = aspect-aware rectangle.
                const int32 AspectClampMode = CVarSplatRHIAspectClamp.GetValueOnRenderThread();

                // FocalLength.x recovery from the view's projection matrix.
                const float FocalLengthX =
                    0.5f * (float)ViewportSize.X * (float)View.ViewMatrices.GetProjectionMatrix().M[0][0];

                // Total entry budget: sum over proxies. Single-proxy is the only tested
                // case today; multi-proxy works structurally because all proxies write
                // into the same shared per-tile entry lists.
                uint64 TotalEntryBudget = 0;
                for (FReactiveSplatSceneProxy* P : ProxyList)
                {
                    TotalEntryBudget += (uint64)P->GetNumSplats() * (uint64)MaxTilesPerSplatBudget;
                }
                if (TotalEntryBudget == 0) TotalEntryBudget = 1;  // RDG rejects zero-sized buffers.

                const int32 SortStrategy     = CVarSplatRHISortStrategy.GetValueOnRenderThread();
                const bool  bDepthAwareDrop  = (SortStrategy == 1);
                const bool  bGlobalRadixSort = (SortStrategy == 2);
                const bool  bNeedsDepthMinMax = (bDepthAwareDrop || bGlobalRadixSort);

                // #1 ReadbackAlloc: in the Global Radix path, shrink the slot-space
                // allocation (TileSplatEntries + the radix pair buffers, which share the
                // [0,MaxPairCount) slot space) from the worst-case ceiling to a
                // readback-driven estimate. Safe: PairGen (Slot<MaxPairCount) and
                // TileRepack (Slot>=MaxPairCount return) drop overflow, so an
                // under-allocated frame loses pairs but never writes OOB. Reuses the
                // SortActualCount readback. Bitonic Cap / Depth Drop have no global write
                // clamp, so they keep the worst-case ceiling.
                uint64 AllocEntryCount = TotalEntryBudget;
                if (bGlobalRadixSort
                    && CVarSplatRHIReadbackAlloc.GetValueOnRenderThread() != 0
                    && GSplatRHIPairCountLastValue != 0xFFFFFFFFu)
                {
                    const uint32 Effective = FMath::Max(
                        GSplatRHIPairCountLastValue, GSplatRHIPairCountRecentPeak);
                    if (Effective > 0u)
                    {
                        const float Mult = FMath::Clamp(
                            CVarSplatRHISortSafetyMultiplier.GetValueOnRenderThread(), 1.0f, 8.0f);
                        const double Scaled = double(Effective) * double(Mult);
                        AllocEntryCount = (uint64)FMath::Clamp<double>(
                            Scaled, 1024.0, double(TotalEntryBudget));
                    }
                }

                // Composite-key bit layout for Option 3: high bits = TileIdx,
                // low bits = quantized depth (ascending = back-to-front).
                // ceil(log2(NumTiles)) gives the minimum width that fits TileIdx.
                const uint32 TileShift = (NumTiles <= 1) ? 1u :
                    (uint32)FMath::CeilLogTwo((uint32)NumTiles);
                const uint32 DepthBits = 32u - TileShift;

                FRDGBufferRef TileSplatCounts = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32), NumTiles),
                    TEXT("SplatRHI.TileSplatCounts"));
                FRDGBufferRef TileSplatOffsets = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32), NumTiles + 1),
                    TEXT("SplatRHI.TileSplatOffsets"));
                FRDGBufferRef TileSplatEntries = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32) * 2, (uint32)AllocEntryCount),
                    TEXT("SplatRHI.TileSplatEntries"));

                // Option 2 (depth-aware drop) auxiliary buffers. TileKeepThresholds is
                // always allocated — sized to NumTiles in strategy 1, 1-element dummy
                // otherwise — so the TileAssign WRITE pass parameter struct can bind
                // it uniformly across both strategies. TileDepthHist is dummy in
                // strategy 0 (never written/read).
                FRDGBufferRef TileDepthHist = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32),
                        bDepthAwareDrop ? (uint32)NumTiles * (uint32)GSplatTileHistogramBuckets : 1u),
                    TEXT("SplatRHI.TileDepthHist"));
                FRDGBufferRef TileKeepThresholds = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32),
                        bDepthAwareDrop ? (uint32)NumTiles : 1u),
                    TEXT("SplatRHI.TileKeepThresholds"));
                // DepthMinMax: 2 uints. [0] init to 0xFFFFFFFE (just below the cull
                // sentinel so atomic-min lands on real keys); [1] init to 0
                // (atomic-max sentinel). Always allocated for parameter uniformity.
                FRDGBufferRef DepthMinMax = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32), 2),
                    TEXT("SplatRHI.DepthMinMax"));

                // Option 3 (global radix sort) pair buffers. Typed (PF_R32_UINT) since
                // SortGPUBuffers requires RHI vertex-buffer-style SRV/UAVs. Sized to
                // TotalEntryBudget — the worst-case pair count (matches existing
                // TileSplatEntries sizing). Allocated minimally for non-strategy-2.
                const uint32 MaxPairCount = bGlobalRadixSort ? (uint32)AllocEntryCount : 1u;
                FRDGBufferRef KeyBufA = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), MaxPairCount),
                    TEXT("SplatRHI.RadixKeyA"));
                FRDGBufferRef KeyBufB = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), MaxPairCount),
                    TEXT("SplatRHI.RadixKeyB"));
                FRDGBufferRef ValueBufA = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), MaxPairCount),
                    TEXT("SplatRHI.RadixValueA"));
                FRDGBufferRef ValueBufB = GraphBuilder.CreateBuffer(
                    FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), MaxPairCount),
                    TEXT("SplatRHI.RadixValueB"));
                // Persistent (pooled, not RDG-transient) so we can EnqueueCopy on the
                // immediate command list outside RDG. Allocated lazily on first frame;
                // reused thereafter. The RegisterExternalBuffer call below wraps it for
                // this frame's RDG passes (clear, PairGen UAV, TileBoundary, TileRepack).
                if (!GSplatRHIPersistentTotalPairCount.IsValid())
                {
                    FRDGBufferDesc PersistentTotalPairCountDesc =
                        FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32), 1);
                    AllocatePooledBuffer(PersistentTotalPairCountDesc,
                        GSplatRHIPersistentTotalPairCount,
                        TEXT("SplatRHI.TotalPairCount.Persistent"));
                }

                // Issue the pair-count readback on the IMMEDIATE command list, outside
                // any RDG pass. This reads the PREVIOUS frame's value because this
                // frame's clear + PairGen haven't been recorded yet — same 1-frame
                // lag as our original AddEnqueueCopyPass version, but with no RDG
                // parallel-execution race. Transitions wrap the copy so the buffer
                // returns to UAVCompute for this frame's clear+PairGen.
                if (bGlobalRadixSort && !GSplatRHIPairCountReadbackInFlight)
                {
                    if (!GSplatRHIPairCountReadback.IsValid())
                    {
                        GSplatRHIPairCountReadback = MakeUnique<FRHIGPUBufferReadback>(
                            TEXT("SplatRHI.PairCountReadback"));
                    }
                    FRHIBuffer* PersistentRHI = GSplatRHIPersistentTotalPairCount->GetRHI();
                    FRHICommandListImmediate& ImmCmdList = FRHICommandListImmediate::Get();
                    ImmCmdList.Transition(FRHITransitionInfo(
                        PersistentRHI, ERHIAccess::Unknown, ERHIAccess::CopySrc));
                    GSplatRHIPairCountReadback->EnqueueCopy(ImmCmdList,
                        PersistentRHI, sizeof(uint32));
                    ImmCmdList.Transition(FRHITransitionInfo(
                        PersistentRHI, ERHIAccess::CopySrc, ERHIAccess::UAVCompute));
                    GSplatRHIPairCountReadbackInFlight = true;
                }

                FRDGBufferRef TotalPairCount = GraphBuilder.RegisterExternalBuffer(
                    GSplatRHIPersistentTotalPairCount, TEXT("SplatRHI.TotalPairCount"));

                // Zero-fill dummies / fresh state for the histogram pass.
                AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TileDepthHist), uint32(0));
                AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TileKeepThresholds), uint32(0));
                // Seed DepthMinMax via initial-upload: [0]=0xFFFFFFFE (atomic-min
                // sentinel; one below the cull marker 0xFFFFFFFF) and [1]=0
                // (atomic-max sentinel). RDG schedules QueueBufferUpload before
                // the first pass that reads/writes the buffer.
                {
                    const uint32 InitValues[2] = { 0xFFFFFFFEu, 0u };
                    GraphBuilder.QueueBufferUpload(DepthMinMax, InitValues, sizeof(InitValues));
                }

                // ---- Pass 0: Min/Max DepthKey (strategies 1 and 2) ----
                if (bNeedsDepthMinMax)
                {
                    RDG_EVENT_SCOPE_STAT(GraphBuilder, SplatRHI_Sort, "SplatRHI.Sort");

                    for (FReactiveSplatSceneProxy* Proxy : ProxyList)
                    {
                        const uint32 NumSplats = (uint32)Proxy->GetNumSplats();
                        if (NumSplats == 0) continue;

                        FSplatDepthMinMaxCS::FParameters* P =
                            GraphBuilder.AllocParameters<FSplatDepthMinMaxCS::FParameters>();
                        P->DepthKeys   = Proxy->GetDepthKeysSRV();
                        P->DepthMinMax = GraphBuilder.CreateUAV(DepthMinMax);
                        P->NumSplats   = NumSplats;

                        TShaderMapRef<FSplatDepthMinMaxCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                        FComputeShaderUtils::AddPass(
                            GraphBuilder,
                            RDG_EVENT_NAME("SplatRHI.DepthMinMax"),
                            CS,
                            P,
                            FComputeShaderUtils::GetGroupCount(FIntVector((int32)NumSplats, 1, 1), FIntVector(64, 1, 1)));
                    }
                }

                // ============================================================
                // STRATEGY 2 (global radix sort): PairGen → SortGPUBuffers →
                // TileBoundary → TileRepack. Bypasses the per-tile bitonic
                // pipeline below; populates the same TileSplatCounts /
                // TileSplatOffsets / TileSplatEntries that the raster reads.
                // ============================================================
                if (bGlobalRadixSort)
                {
                    RDG_EVENT_SCOPE_STAT(GraphBuilder, SplatRHI_Sort, "SplatRHI.Sort");

                    // Pre-fill KeyBufA with 0xFFFFFFFF sentinel — unused pair
                    // slots sort to the high end and get rejected by
                    // SplatRHI_TileBoundary.usf (TileIdx >= NumTiles).
                    AddClearUAVPass(GraphBuilder,
                        GraphBuilder.CreateUAV(FRDGBufferUAVDesc(KeyBufA, PF_R32_UINT)),
                        0xFFFFFFFFu);
                    // ValueBufA sentinel value doesn't matter — boundary pass
                    // rejects on key alone.
                    AddClearUAVPass(GraphBuilder,
                        GraphBuilder.CreateUAV(FRDGBufferUAVDesc(ValueBufA, PF_R32_UINT)),
                        0xFFFFFFFFu);
                    // KeyBufB / ValueBufB are ping-pong scratch — only need to
                    // be valid memory; sort writes them.
                    AddClearUAVPass(GraphBuilder,
                        GraphBuilder.CreateUAV(FRDGBufferUAVDesc(KeyBufB, PF_R32_UINT)),
                        0xFFFFFFFFu);
                    AddClearUAVPass(GraphBuilder,
                        GraphBuilder.CreateUAV(FRDGBufferUAVDesc(ValueBufB, PF_R32_UINT)),
                        0xFFFFFFFFu);
                    AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TotalPairCount), uint32(0));
                    // Initialize TileSplatCounts to 0 — empty tiles stay at 0
                    // (binary search writes the rest in TileBoundary pass).
                    AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TileSplatCounts), uint32(0));

                    // ---- Poll previous frame's TotalPairCount readback ----
                    // Always polled (not gated by PrintPairCount) so that Fix A has
                    // a fresh LastValue regardless of whether logging is on. The
                    // PrintPairCount CVar gates only the UE_LOG line below.
                    const bool bPrintPairCount = (CVarSplatRHIPrintPairCount.GetValueOnRenderThread() != 0);
                    if (GSplatRHIPairCountReadbackInFlight
                        && GSplatRHIPairCountReadback.IsValid()
                        && GSplatRHIPairCountReadback->IsReady())
                    {
                        const uint32* MappedCount = static_cast<const uint32*>(
                            GSplatRHIPairCountReadback->Lock(sizeof(uint32)));
                        if (MappedCount)
                        {
                            GSplatRHIPairCountLastValue = *MappedCount;
                            GSplatRHIPairCountReadback->Unlock();

                            // Update historical peak. No decay: the peak just
                            // grows monotonically as the user explores the
                            // scene, ensuring look-back frames always have a
                            // sort range large enough to cover what PairGen
                            // could plausibly emit.
                            if (GSplatRHIPairCountLastValue > GSplatRHIPairCountRecentPeak)
                            {
                                GSplatRHIPairCountRecentPeak = GSplatRHIPairCountLastValue;
                            }

                            if (bPrintPairCount)
                            {
                                const double Now = FPlatformTime::Seconds();
                                if (Now - GSplatRHIPairCountLastLogTime >= 1.0)
                                {
                                    const double Pct = (MaxPairCount > 0)
                                        ? 100.0 * double(GSplatRHIPairCountLastValue) / double(MaxPairCount)
                                        : 0.0;
                                    UE_LOG(LogTemp, Display,
                                        TEXT("[SplatRHI] PairCount: %u / %u (%.1f%%)"),
                                        GSplatRHIPairCountLastValue, (uint32)MaxPairCount, Pct);
                                    GSplatRHIPairCountLastLogTime = Now;
                                }
                            }
                        }
                        GSplatRHIPairCountReadbackInFlight = false;
                    }

                    // ---- Strategy 2 Pass 1: PairGen ----
                    for (FReactiveSplatSceneProxy* Proxy : ProxyList)
                    {
                        const uint32 NumSplats = (uint32)Proxy->GetNumSplats();
                        if (NumSplats == 0) continue;

                        FSplatPairGenCS::FParameters* P =
                            GraphBuilder.AllocParameters<FSplatPairGenCS::FParameters>();
                        P->ProjectedData          = Proxy->GetProjectedDataSRV();
                        P->VisibleIndices         = Proxy->GetVisibleIndicesSRV();
                        P->DepthKeys              = Proxy->GetDepthKeysSRV();
                        P->DepthMinMax            = GraphBuilder.CreateSRV(DepthMinMax);
                        P->OutKeys                = GraphBuilder.CreateUAV(FRDGBufferUAVDesc(KeyBufA,   PF_R32_UINT));
                        P->OutValues              = GraphBuilder.CreateUAV(FRDGBufferUAVDesc(ValueBufA, PF_R32_UINT));
                        P->TotalPairCount         = GraphBuilder.CreateUAV(TotalPairCount);
                        P->NumSplats              = NumSplats;
                        P->TileSize               = TileSize;
                        P->TileGridSize           = TileGridSize;
                        P->MaxTilesPerSplatBudget = MaxTilesPerSplatBudget;
                        P->MaxTilesPerSplatRadius = MaxTilesPerSplatRadius;
                        P->FocalLengthX           = FocalLengthX;
                        P->AspectClamp            = AspectClampMode;
                        P->TileShift              = TileShift;
                        P->MaxPairCount           = MaxPairCount;

                        TShaderMapRef<FSplatPairGenCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                        FComputeShaderUtils::AddPass(
                            GraphBuilder,
                            RDG_EVENT_NAME("SplatRHI.PairGen"),
                            CS,
                            P,
                            FComputeShaderUtils::GetGroupCount(FIntVector((int32)NumSplats, 1, 1), FIntVector(64, 1, 1)));
                    }

                    // ---- Fix A: compute SortCount ----
                    // SortActualCount=0 → use MaxPairCount (legacy). SortActualCount=1
                    // → use clamp(max(LastValue, RecentPeak) * Multiplier, 1024, MaxPairCount).
                    // Until the first readback completes (LastValue == 0xFFFFFFFF
                    // sentinel), fall back to MaxPairCount so the first ~3 frames
                    // are safe.
                    //
                    // RecentPeak is the historical max — used as a floor so look-back
                    // frames are always covered. The earlier zero-count skip was
                    // unsafe: a look-back frame's PairGen output isn't visible to
                    // us until 2-3 frames later, and skipping with stale LastValue=0
                    // produced empty frames followed by tearing.
                    const bool bSortActualCount = (CVarSplatRHISortActualCount.GetValueOnRenderThread() != 0);
                    const bool bHaveReadback    = (GSplatRHIPairCountLastValue != 0xFFFFFFFFu);
                    const uint32 EffectivePairCount = FMath::Max(
                        GSplatRHIPairCountLastValue, GSplatRHIPairCountRecentPeak);
                    uint32 SortCount = MaxPairCount;
                    // Require a positive EffectivePairCount before trusting the
                    // readback. Handles the startup-from-look-away edge case where
                    // first readback returns 0 and RecentPeak is still 0; without
                    // this guard SortCount would collapse to 1024 and the first
                    // look-back would tear for 1-2 frames until RecentPeak catches
                    // up to a real value.
                    if (bSortActualCount && bHaveReadback && EffectivePairCount > 0u)
                    {
                        const float Multiplier = FMath::Clamp(
                            CVarSplatRHISortSafetyMultiplier.GetValueOnRenderThread(), 1.0f, 8.0f);
                        const double Scaled = double(EffectivePairCount) * double(Multiplier);
                        const uint32 Target  = (Scaled >= double(MaxPairCount))
                            ? MaxPairCount
                            : FMath::Max<uint32>(1024u, (uint32)Scaled);
                        SortCount = FMath::Min(Target, MaxPairCount);
                    }

                    // ---- Strategy 2 Pass 2: Global radix sort ----
                    // Param struct declares each pair buffer at UAVCompute via
                    // RDG_BUFFER_ACCESS; RDG transitions them in. SortGPUBuffers
                    // handles internal UAV<->SRV transitions across its 8 sub-
                    // passes; the lambda's final transition normalizes back to
                    // UAVCompute (RDG's declared post-state). With
                    // KeyMask=0xFFFFFFFF (8 passes, RADIX_BITS=4) the final
                    // sorted result lands back in buffer index 0 = KeyBufA.
                    {
                        FSplatRadixSortPassParams* PassParams =
                            GraphBuilder.AllocParameters<FSplatRadixSortPassParams>();
                        PassParams->KeyBufA   = KeyBufA;
                        PassParams->KeyBufB   = KeyBufB;
                        PassParams->ValueBufA = ValueBufA;
                        PassParams->ValueBufB = ValueBufB;

                        const ERHIFeatureLevel::Type FeatureLevel = View.GetFeatureLevel();
                        const uint32 PairCount = SortCount;

                        GraphBuilder.AddPass(
                            RDG_EVENT_NAME("SplatRHI.RadixSort"),
                            PassParams,
                            ERDGPassFlags::Compute | ERDGPassFlags::NeverCull,
                            [PassParams, PairCount, FeatureLevel](FRHICommandList& RHICmdList)
                            {
                                FRHIBuffer* KeyA_RHI   = PassParams->KeyBufA->GetRHI();
                                FRHIBuffer* KeyB_RHI   = PassParams->KeyBufB->GetRHI();
                                FRHIBuffer* ValueA_RHI = PassParams->ValueBufA->GetRHI();
                                FRHIBuffer* ValueB_RHI = PassParams->ValueBufB->GetRHI();

                                // Transient typed views — per-frame allocations
                                // are acceptable since SortGPUBuffers itself
                                // dispatches 8 internal compute passes.
                                FShaderResourceViewRHIRef  KeyA_SRV   = RHICmdList.CreateShaderResourceView(  KeyA_RHI, 4, PF_R32_UINT);
                                FShaderResourceViewRHIRef  KeyB_SRV   = RHICmdList.CreateShaderResourceView(  KeyB_RHI, 4, PF_R32_UINT);
                                FShaderResourceViewRHIRef  ValueA_SRV = RHICmdList.CreateShaderResourceView(ValueA_RHI, 4, PF_R32_UINT);
                                FShaderResourceViewRHIRef  ValueB_SRV = RHICmdList.CreateShaderResourceView(ValueB_RHI, 4, PF_R32_UINT);
                                FUnorderedAccessViewRHIRef KeyA_UAV   = RHICmdList.CreateUnorderedAccessView(  KeyA_RHI, PF_R32_UINT);
                                FUnorderedAccessViewRHIRef KeyB_UAV   = RHICmdList.CreateUnorderedAccessView(  KeyB_RHI, PF_R32_UINT);
                                FUnorderedAccessViewRHIRef ValueA_UAV = RHICmdList.CreateUnorderedAccessView(ValueA_RHI, PF_R32_UINT);
                                FUnorderedAccessViewRHIRef ValueB_UAV = RHICmdList.CreateUnorderedAccessView(ValueB_RHI, PF_R32_UINT);

                                FGPUSortBuffers SortBuffers;
                                SortBuffers.RemoteKeySRVs[0]   = KeyA_SRV;
                                SortBuffers.RemoteKeySRVs[1]   = KeyB_SRV;
                                SortBuffers.RemoteKeyUAVs[0]   = KeyA_UAV;
                                SortBuffers.RemoteKeyUAVs[1]   = KeyB_UAV;
                                SortBuffers.RemoteValueSRVs[0] = ValueA_SRV;
                                SortBuffers.RemoteValueSRVs[1] = ValueB_SRV;
                                SortBuffers.RemoteValueUAVs[0] = ValueA_UAV;
                                SortBuffers.RemoteValueUAVs[1] = ValueB_UAV;
                                // FirstValuesSRV / FinalValuesUAV: only used by
                                // FGPUSortManager for batched particle emitters.
                                // Leave null.

                                SortGPUBuffers(RHICmdList, SortBuffers,
                                    /*BufferIndex*/ 0,
                                    /*KeyMask*/ 0xFFFFFFFF,
                                    /*Count*/ (int32)PairCount,
                                    FeatureLevel);

                                // SortGPUBuffers leaves buffers in mixed states
                                // (last-pass output UAV, others SRV). Normalize
                                // all four to UAVCompute so RDG's declared
                                // post-state matches.
                                const FRHITransitionInfo PostSortTransitions[] = {
                                    FRHITransitionInfo(KeyA_UAV,   ERHIAccess::Unknown, ERHIAccess::UAVCompute),
                                    FRHITransitionInfo(KeyB_UAV,   ERHIAccess::Unknown, ERHIAccess::UAVCompute),
                                    FRHITransitionInfo(ValueA_UAV, ERHIAccess::Unknown, ERHIAccess::UAVCompute),
                                    FRHITransitionInfo(ValueB_UAV, ERHIAccess::Unknown, ERHIAccess::UAVCompute),
                                };
                                RHICmdList.Transition(MakeArrayView(PostSortTransitions, UE_ARRAY_COUNT(PostSortTransitions)));
                            });
                    }

                    // ---- Strategy 2 Pass 3a: Per-tile binary-search boundary ----
                    {
                        FSplatTileBoundaryCS::FParameters* P =
                            GraphBuilder.AllocParameters<FSplatTileBoundaryCS::FParameters>();
                        P->SortedKeys       = GraphBuilder.CreateSRV(FRDGBufferSRVDesc(KeyBufA, PF_R32_UINT));
                        P->TileSplatCounts  = GraphBuilder.CreateUAV(TileSplatCounts);
                        P->TileSplatOffsets = GraphBuilder.CreateUAV(TileSplatOffsets);
                        P->NumTiles         = (uint32)NumTiles;
                        P->MaxPairCount     = MaxPairCount;
                        P->DepthBits        = DepthBits;

                        TShaderMapRef<FSplatTileBoundaryCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                        FComputeShaderUtils::AddPass(
                            GraphBuilder,
                            RDG_EVENT_NAME("SplatRHI.TileBoundary"),
                            CS,
                            P,
                            FComputeShaderUtils::GetGroupCount(FIntVector(NumTiles, 1, 1), FIntVector(64, 1, 1)));
                    }

                    // ---- Strategy 2 Pass 3b: Repack sorted stream into uint2 entries ----
                    // MaxPairCount can be ~24M at default budget=16 (≈ 1.5M splats),
                    // which is ~375K groups in X — over D3D12's 65535/dimension limit.
                    // Use the wrapped dispatch helper and reconstitute the linear ID in
                    // the shader via GetUnWrappedDispatchThreadId.
                    {
                        FSplatTileRepackCS::FParameters* P =
                            GraphBuilder.AllocParameters<FSplatTileRepackCS::FParameters>();
                        P->SortedKeys       = GraphBuilder.CreateSRV(FRDGBufferSRVDesc(KeyBufA,   PF_R32_UINT));
                        P->SortedValues     = GraphBuilder.CreateSRV(FRDGBufferSRVDesc(ValueBufA, PF_R32_UINT));
                        P->TileSplatEntries = GraphBuilder.CreateUAV(TileSplatEntries);
                        P->NumTiles         = (uint32)NumTiles;
                        P->MaxPairCount     = MaxPairCount;
                        P->DepthBits        = DepthBits;

                        TShaderMapRef<FSplatTileRepackCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                        FComputeShaderUtils::AddPass(
                            GraphBuilder,
                            RDG_EVENT_NAME("SplatRHI.TileRepack"),
                            CS,
                            P,
                            FComputeShaderUtils::GetGroupCountWrapped((int32)MaxPairCount, 64));
                    }
                }
                else
                {
                // ---- Pass 1: Count (strategy 0) OR Histogram (strategy 1) ----
                AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TileSplatCounts), uint32(0));

                for (FReactiveSplatSceneProxy* Proxy : ProxyList)
                {
                    const uint32 NumSplats = (uint32)Proxy->GetNumSplats();
                    if (NumSplats == 0) continue;

                    if (bDepthAwareDrop)
                    {
                        FSplatTileHistogramCS::FParameters* P =
                            GraphBuilder.AllocParameters<FSplatTileHistogramCS::FParameters>();
                        P->ProjectedData          = Proxy->GetProjectedDataSRV();
                        P->VisibleIndices         = Proxy->GetVisibleIndicesSRV();
                        P->DepthKeys              = Proxy->GetDepthKeysSRV();
                        P->TileSplatCounts        = GraphBuilder.CreateUAV(TileSplatCounts);
                        P->TileDepthHist          = GraphBuilder.CreateUAV(TileDepthHist);
                        P->DepthMinMax            = GraphBuilder.CreateSRV(DepthMinMax);
                        P->NumSplats              = NumSplats;
                        P->TileSize               = TileSize;
                        P->TileGridSize           = TileGridSize;
                        P->MaxTilesPerSplatBudget = MaxTilesPerSplatBudget;
                        P->MaxTilesPerSplatRadius = MaxTilesPerSplatRadius;
                        P->FocalLengthX           = FocalLengthX;
                        P->AspectClamp            = AspectClampMode;

                        TShaderMapRef<FSplatTileHistogramCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                        FComputeShaderUtils::AddPass(
                            GraphBuilder,
                            RDG_EVENT_NAME("SplatRHI.TileHistogram"),
                            CS,
                            P,
                            FComputeShaderUtils::GetGroupCount(FIntVector((int32)NumSplats, 1, 1), FIntVector(64, 1, 1)));
                    }
                    else
                    {
                        FSplatTileAssignCS::FParameters* P =
                            GraphBuilder.AllocParameters<FSplatTileAssignCS::FParameters>();
                        P->ProjectedData          = Proxy->GetProjectedDataSRV();
                        P->VisibleIndices         = Proxy->GetVisibleIndicesSRV();
                        P->DepthKeys              = Proxy->GetDepthKeysSRV();
                        P->TileSplatCounts        = GraphBuilder.CreateUAV(TileSplatCounts);
                        P->TileSplatOffsets       = GraphBuilder.CreateSRV(TileSplatOffsets);     // bound but unused in count pass
                        P->TileSplatEntries       = GraphBuilder.CreateUAV(TileSplatEntries);     // bound but unused in count pass
                        P->TileKeepThresholds     = GraphBuilder.CreateSRV(TileKeepThresholds);   // bound but unused in count pass
                        P->DepthMinMax            = GraphBuilder.CreateSRV(DepthMinMax);          // bound but unused in count pass
                        P->NumSplats              = NumSplats;
                        P->TileSize               = TileSize;
                        P->TileGridSize           = TileGridSize;
                        P->MaxTilesPerSplatBudget = MaxTilesPerSplatBudget;
                        P->MaxTilesPerSplatRadius = MaxTilesPerSplatRadius;
                        P->FocalLengthX           = FocalLengthX;
                        P->AspectClamp            = AspectClampMode;

                        FSplatTileAssignCS::FPermutationDomain Perm;
                        Perm.Set<FSplatTileAssignCS::FCountOnlyDim>(true);
                        Perm.Set<FSplatTileAssignCS::FKeepThresholdGateDim>(false);
                        TShaderMapRef<FSplatTileAssignCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()), Perm);
                        FComputeShaderUtils::AddPass(
                            GraphBuilder,
                            RDG_EVENT_NAME("SplatRHI.TileCount"),
                            CS,
                            P,
                            FComputeShaderUtils::GetGroupCount(FIntVector((int32)NumSplats, 1, 1), FIntVector(64, 1, 1)));
                    }
                }

                // ---- Pass 1b: Cutoff (strategy 1 only) ----
                // Computes per-tile keep threshold AND overwrites TileSplatCounts
                // with the post-drop kept count (used by prefix-sum below).
                if (bDepthAwareDrop)
                {
                    FSplatTileCutoffCS::FParameters* P =
                        GraphBuilder.AllocParameters<FSplatTileCutoffCS::FParameters>();
                    P->TileSplatCounts    = GraphBuilder.CreateUAV(TileSplatCounts);
                    P->TileDepthHist      = GraphBuilder.CreateSRV(TileDepthHist);
                    P->TileKeepThresholds = GraphBuilder.CreateUAV(TileKeepThresholds);
                    P->NumTiles           = (uint32)NumTiles;

                    TShaderMapRef<FSplatTileCutoffCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                    FComputeShaderUtils::AddPass(
                        GraphBuilder,
                        RDG_EVENT_NAME("SplatRHI.TileCutoff"),
                        CS,
                        P,
                        FComputeShaderUtils::GetGroupCount(FIntVector(NumTiles, 1, 1), FIntVector(64, 1, 1)));
                }

                // ---- Pass 2: Prefix-sum scan ----
                {
                    FSplatTilePrefixScanCS::FParameters* P =
                        GraphBuilder.AllocParameters<FSplatTilePrefixScanCS::FParameters>();
                    P->TileSplatCounts  = GraphBuilder.CreateSRV(TileSplatCounts);
                    P->TileSplatOffsets = GraphBuilder.CreateUAV(TileSplatOffsets);
                    P->NumTiles         = (uint32)NumTiles;

                    TShaderMapRef<FSplatTilePrefixScanCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                    FComputeShaderUtils::AddPass(
                        GraphBuilder,
                        RDG_EVENT_NAME("SplatRHI.TilePrefixScan"),
                        CS,
                        P,
                        FIntVector(1, 1, 1));  // single workgroup handles up to 8192 tiles
                }

                // ---- Pass 3: Clear TileSplatCounts to reuse as write cursors ----
                AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TileSplatCounts), uint32(0));

                // ---- Pass 4: Write (COUNT_ONLY=false) ----
                // Strategy 1 sets KeepThresholdGate=true so the WRITE drops
                // bucket-aligned far splats consistently across tile boundaries.
                for (FReactiveSplatSceneProxy* Proxy : ProxyList)
                {
                    const uint32 NumSplats = (uint32)Proxy->GetNumSplats();
                    if (NumSplats == 0) continue;

                    FSplatTileAssignCS::FParameters* P =
                        GraphBuilder.AllocParameters<FSplatTileAssignCS::FParameters>();
                    P->ProjectedData          = Proxy->GetProjectedDataSRV();
                    P->VisibleIndices         = Proxy->GetVisibleIndicesSRV();
                    P->DepthKeys              = Proxy->GetDepthKeysSRV();
                    P->TileSplatCounts        = GraphBuilder.CreateUAV(TileSplatCounts);
                    P->TileSplatOffsets       = GraphBuilder.CreateSRV(TileSplatOffsets);
                    P->TileSplatEntries       = GraphBuilder.CreateUAV(TileSplatEntries);
                    P->TileKeepThresholds     = GraphBuilder.CreateSRV(TileKeepThresholds);
                    P->DepthMinMax            = GraphBuilder.CreateSRV(DepthMinMax);
                    P->NumSplats              = NumSplats;
                    P->TileSize               = TileSize;
                    P->TileGridSize           = TileGridSize;
                    P->MaxTilesPerSplatBudget = MaxTilesPerSplatBudget;
                    P->MaxTilesPerSplatRadius = MaxTilesPerSplatRadius;
                    P->FocalLengthX           = FocalLengthX;
                    P->AspectClamp            = AspectClampMode;

                    FSplatTileAssignCS::FPermutationDomain Perm;
                    Perm.Set<FSplatTileAssignCS::FCountOnlyDim>(false);
                    Perm.Set<FSplatTileAssignCS::FKeepThresholdGateDim>(bDepthAwareDrop);
                    TShaderMapRef<FSplatTileAssignCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()), Perm);
                    FComputeShaderUtils::AddPass(
                        GraphBuilder,
                        RDG_EVENT_NAME("SplatRHI.TileWrite"),
                        CS,
                        P,
                        FComputeShaderUtils::GetGroupCount(FIntVector((int32)NumSplats, 1, 1), FIntVector(64, 1, 1)));
                }

                // ---- Pass 5: Per-tile depth sort ----
                {
                    FSplatTileSortCS::FParameters* P =
                        GraphBuilder.AllocParameters<FSplatTileSortCS::FParameters>();
                    P->TileSplatCounts  = GraphBuilder.CreateSRV(TileSplatCounts);
                    P->TileSplatOffsets = GraphBuilder.CreateSRV(TileSplatOffsets);
                    P->TileSplatEntries = GraphBuilder.CreateUAV(TileSplatEntries);
                    P->NumTiles         = (uint32)NumTiles;

                    // Bitonic sort: NumTiles workgroups × 1024 threads each
                    // (one thread per tile slot). Shader's [numthreads(1024,1,1)]
                    // does the threads-per-group; we pass workgroup count here.
                    TShaderMapRef<FSplatTileSortCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                    FComputeShaderUtils::AddPass(
                        GraphBuilder,
                        RDG_EVENT_NAME("SplatRHI.TileSort"),
                        CS,
                        P,
                        FIntVector(NumTiles, 1, 1));
                }
                }  // end if (!bGlobalRadixSort)

                // ---- Pass 6: Visualization (heatmap or real raster) ----
                if (SpikeMode == 1)
                {
                    FSplatTileDebugCS::FParameters* P =
                        GraphBuilder.AllocParameters<FSplatTileDebugCS::FParameters>();
                    P->TileSplatCounts   = GraphBuilder.CreateSRV(TileSplatCounts);
                    P->OutSplatRT        = GraphBuilder.CreateUAV(SplatRT);
                    P->SplatRTResolution = SplatRTExtent;
                    P->TileSize          = TileSize;
                    P->TileGridSize      = TileGridSize;
                    P->CountColorScale   = 128.0f;

                    TShaderMapRef<FSplatTileDebugCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()));
                    FComputeShaderUtils::AddPass(
                        GraphBuilder,
                        RDG_EVENT_NAME("SplatRHI.TileDebug"),
                        CS,
                        P,
                        FComputeShaderUtils::GetGroupCount(SplatRTExtent, FIntPoint(8, 8)));
                }
                // SpikeMode == 2 — real raster. Guard ProxyList.Num(): during an
                // actor reset (hide→show) the proxy is destroyed and not yet
                // recreated, so ProxyList is momentarily empty and ProxyList[0]
                // would assert (index 0 into size 0). Skipping the raster leaves
                // SplatRT cleared black, so the composite below passes the scene
                // through unchanged for those frames.
                else if (ProxyList.Num() > 0)  // SpikeMode == 2 — real raster
                {
                    RDG_EVENT_SCOPE_STAT(GraphBuilder, SplatRHI_TileRaster, "SplatRHI.TileRaster");

                    FReactiveSplatSceneProxy* SourceProxy = ProxyList[0];
                    const int32 DepthGateMode  = CVarSplatRHISceneDepthGate.GetValueOnRenderThread();
                    const bool  bDepthGateOn   = (DepthGateMode != 0);
                    const bool  bDepthGateViz  = (DepthGateMode == 2);
                    const bool  bHardGate      = (DepthGateMode == 3);

                    FSplatTileRasterCS::FParameters* P =
                        GraphBuilder.AllocParameters<FSplatTileRasterCS::FParameters>();
                    P->ProjectedData       = SourceProxy->GetProjectedDataSRV();
                    P->ColorEvaluated      = SourceProxy->GetColorEvaluatedSRV();
                    P->TileSplatCounts     = GraphBuilder.CreateSRV(TileSplatCounts);
                    P->TileSplatOffsets    = GraphBuilder.CreateSRV(TileSplatOffsets);
                    P->TileSplatEntries    = GraphBuilder.CreateSRV(TileSplatEntries);
                    P->OutSplatRT          = GraphBuilder.CreateUAV(SplatRT);
                    // Pull scene depth straight out of the post-process inputs'
                    // scene-texture UB. UE 5.7 pattern: UB->GetParameters() exposes
                    // the embedded RDG texture refs (see VirtualShadowMapProjection.cpp:712).
                    P->SceneDepthTexture           = Inputs.SceneTextures.SceneTextures->GetParameters()->SceneDepthTexture;
                    P->InvDeviceZToWorldZTransform = View.InvDeviceZToWorldZTransform;
                    P->SplatRTResolution   = SplatRTExtent;
                    P->ViewRectMin         = View.UnscaledViewRect.Min;
                    P->TileSize            = TileSize;
                    P->TileGridSize        = TileGridSize;
                    P->FocalLengthX        = FocalLengthX;
                    P->VisualizeSceneDepth = bDepthGateViz ? 1 : 0;
                    P->HardGateMode        = bHardGate     ? 1 : 0;

                    // Strategy 2's global radix sort has no per-tile 1024 cap;
                    // raster iterates the full per-tile slice.
                    FSplatTileRasterCS::FPermutationDomain RasterPerm;
                    RasterPerm.Set<FSplatTileRasterCS::FUncappedDim>(bGlobalRadixSort);
                    RasterPerm.Set<FSplatTileRasterCS::FSceneDepthGateDim>(bDepthGateOn);
                    TShaderMapRef<FSplatTileRasterCS> CS(GetGlobalShaderMap(View.GetFeatureLevel()), RasterPerm);
                    FComputeShaderUtils::AddPass(
                        GraphBuilder,
                        RDG_EVENT_NAME("SplatRHI.TileRaster"),
                        CS,
                        P,
                        FIntVector(TileGridSize.X, TileGridSize.Y, 1));
                }
            }
            else
            {
                // Step (b) test pattern: centered cyan disc.
                FSplatTestPatternCS::FParameters* TestParams =
                    GraphBuilder.AllocParameters<FSplatTestPatternCS::FParameters>();
                TestParams->OutSplatRT        = GraphBuilder.CreateUAV(SplatRT);
                TestParams->SplatRTResolution = SplatRTExtent;

                TShaderMapRef<FSplatTestPatternCS> TestCS(GetGlobalShaderMap(View.GetFeatureLevel()));
                FComputeShaderUtils::AddPass(
                    GraphBuilder,
                    RDG_EVENT_NAME("SplatRHI.TestPattern"),
                    TestCS,
                    TestParams,
                    FComputeShaderUtils::GetGroupCount(SplatRTExtent, FIntPoint(8, 8)));
            }

            // Composite: gamma-space OVER blend of SplatRT onto post-tonemap scene.
            {
                RDG_EVENT_SCOPE_STAT(GraphBuilder, SplatRHI_Composite, "SplatRHI.Composite");

                FSplatCompositePS::FParameters* Params =
                    GraphBuilder.AllocParameters<FSplatCompositePS::FParameters>();
                Params->SplatRTTexture    = SplatRT;
                Params->SplatRTSampler    = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
                Params->SceneColorTexture = InputColor.Texture;
                Params->SceneColorSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
                Params->RenderTargets[0]  = Output.GetRenderTargetBinding();

                TShaderMapRef<FSplatCompositePS> PixelShader(GetGlobalShaderMap(View.GetFeatureLevel()));

                const FScreenPassTextureViewport InputViewport(InputColor);
                const FScreenPassTextureViewport OutputViewport(Output);

                AddDrawScreenPass(
                    GraphBuilder,
                    RDG_EVENT_NAME("SplatRHI.Composite"),
                    FScreenPassViewInfo(View),
                    OutputViewport,
                    InputViewport,
                    PixelShader,
                    Params);
            }

            return MoveTemp(Output);
        }));
}
