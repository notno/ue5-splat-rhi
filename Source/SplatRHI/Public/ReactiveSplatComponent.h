#pragma once

#include "CoreMinimal.h"
#include "Components/PrimitiveComponent.h"
#include "Materials/MaterialInterface.h"
#include "SplatSkeleton.h"
#include "ReactiveSplatComponent.generated.h"

class FReactiveSplatViewExtension;
class USplatPLYAsset;
// FSplatSimParams is a uniform-buffer struct (SplatSimParams.h pulls in render
// headers); forward-declare here so this UObject header stays light for UHT.
// MakeSimParams returns it by value — only the .cpp needs the full definition.
// BEGIN_UNIFORM_BUFFER_STRUCT declares it with the `class` key — match it here, or
// the struct/class tag mismatch breaks MSVC name mangling.
class FSplatSimParams;

// Phase 4.4.2 reserve-pool activation payload. One entry per branch-coverage splat
// queued for activation: position (with .w = activator flag) + the tangent of the
// edge it activates onto (component-local, unit length). The tangent feeds the
// per-splat rotation written into RotationsBuffer in ActivateReserves_RT so the
// rendered splat orients along its tube. Free struct (not nested) so the proxy
// header can forward-declare it.
struct FBranchActivation
{
    FVector4f Pos;
    FVector3f Tangent;
};

UCLASS(ClassGroup = (Rendering), meta = (BlueprintSpawnableComponent))
class SPLATRHI_API UReactiveSplatComponent : public UPrimitiveComponent
{
    GENERATED_BODY()

public:
    UReactiveSplatComponent();

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI",
        meta=(DisplayName="Max Num Splats", ToolTip="Total splat buffer capacity allocated at proxy create (active + reserve) — a hard ceiling, not a live count. Changing this requires component re-register. Memory scales linearly: positions+velocities ~32 B, customdata 32 B, RD+RR+NC ping-pong ~24 B → ~88 B/splat baseline. STATIC-ASSET (PLY) MODE: the imported splat count is forced active; the reserve for branch-growth coverage (FadeConform: Branch Coverage) is (Max Num Splats - PLY count). Clamped up to the PLY count; set it ABOVE the PLY count to cover grown skeleton branches."))
    int32 NumSplats = 10000;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI",
        meta=(ToolTip="How many of the NumSplats slots are active (surface-uniform-spawned on the initial skeleton) at proxy-create time. The remaining (NumSplats - NumInitialActive) slots are 'reserve' — spawned at far-away dormant positions that get reverted to MyPosition each frame by the OOB reset, effectively inactive. As growth fires new edges, reserves get activated (real positions written) until exhausted. Default = NumSplats (no reserves, behavior identical to pre-reserve-pool). Set lower than NumSplats to enable the participation budget to grow with the skeleton."))
    int32 NumInitialActive = 10000;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI",
        meta=(ToolTip="Number of reserve splats to activate per new edge created by growth. Caps at the number of available reserves. Tune so that total activated splats track grown surface area — too few = sparse coverage on new branches, too many = exhausts the reserve pool before growth completes."))
    int32 ReserveSplatsPerNewEdge = 200;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI",
        meta=(ToolTip="Material assigned to the splat VF. Must cook shadow-depth permutations against this custom vertex factory — easiest path is duplicating WorldGridMaterial. Null falls back to WorldGridMaterial (the H6-7 VSM-diagnostic safety net the proxy also uses)."))
    TObjectPtr<UMaterialInterface> Material;

    // PLY-import diversion: when set, the proxy populates positions / custom data
    // from the asset at CreateRTR and bypasses the entire sim pipeline (no growth,
    // no skeleton push, no RD/repulsion/binning/readback dispatches). All the
    // sim-related UPROPERTYs below stay live in the Details panel but become inert
    // until the asset is cleared. Changing this UPROPERTY recreates the proxy.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|StaticAsset",
        meta=(ToolTip="When set, replaces the sim-driven splat output with the splats stored in this PLY asset. Sim pipeline is fully bypassed; the component becomes a static splat viewer. Clear to return to sim mode."))
    TObjectPtr<USplatPLYAsset> StaticSplatAsset;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|StaticAsset",
        meta=(ToolTip="Gaussian raster pipeline toggle. When true (default): use canonical 3DGS path — project per frame → cull → bitonic-sort → indirect draw. When false: fall back to the billboard-fallback direct-draw path (camera-facing billboards sized by local σ; no per-frame projection, no sort, no cull). Toggle for A/B comparing the rendering paths."))
    bool bUseGaussianRasterPipeline = true;

    bool IsStaticAssetMode() const { return StaticSplatAsset != nullptr; }

    // SplatGrowth/FadeConform Step (a) — promote-time fade classifier. When this asset
    // is promoted into the sim (r.SplatRHI.ConvexHullTest_PromoteStaticSplats 1), each
    // splat is tagged bFade = (scaleMax > FadeScaleThreshold) || (lum > FadeLuminanceThreshold),
    // scaleMax = max(σx,σy,σz), lum = Rec.709 of the decoded DC color. Step (a) only
    // computes the tag, uploads it, and logs the flagged fraction + the scaleMax/lum
    // distribution (LogSplatRHIProxy) so you can calibrate; the fade behavior is Step (b).
    // Classification runs once at proxy build — editing any of these recreates the proxy
    // and re-classifies.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Fade",
        meta=(ToolTip="Scale (σ) cutoff for the fade classifier: splats whose max(σx,σy,σz) exceeds this are flagged to fade. Units = linear σ in sim units (post ImportScale). Negative (default) = auto: use the FadeAutoPercentile-th percentile of this asset's scaleMax distribution. Set a positive value to pin an absolute threshold. Check the log for the actual distribution."))
    float FadeScaleThreshold = -1.f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Fade",
        meta=(ToolTip="Luminance cutoff for the fade classifier: splats whose Rec.709 luminance of the decoded DC color (max(0, 0.5 + SH_C0·f_dc)) exceeds this are flagged to fade. Range ~[0,1]. Negative (default) = auto: use the FadeAutoPercentile-th percentile of this asset's luminance distribution. Set a positive value to pin an absolute threshold."))
    float FadeLuminanceThreshold = -1.f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Fade",
        meta=(ToolTip="Percentile used when FadeScaleThreshold / FadeLuminanceThreshold are negative (auto). 0.9 (default) flags roughly the top decile of each distribution; their union (OR) is the flagged set. 0 flags everything, 1 flags almost nothing.", ClampMin="0", ClampMax="1"))
    float FadeAutoPercentile = 0.9f;

    // Combine mode for the two fade criteria. false (default) = OR: flag big OR bright.
    // true = AND: flag only splats that are big AND bright. On the strawberry, size and
    // brightness are ~independent (each p90 tail ≈ 10%), so OR flags ~18.5% and AND ~1.5%
    // — this is the main lever for how much of the interior dissolves. Recreate to apply.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Fade",
        meta=(ToolTip="false (default) = OR (flag big OR bright, broad set). true = AND (flag only big AND bright, much smaller set). The dominant knob for how aggressive the fade is, alongside FadeAutoPercentile / explicit thresholds."))
    bool bFadeRequireBigAndBright = false;

    // SplatGrowth/FadeConform Step (b)+(c). When true, flagged (big/bright) splats
    // dissolve in place — opacity ramps to 0 over FadeDurationSeconds (Step b) and
    // they're excluded from the neighbor grid so they don't shove the conforming
    // survivors as they collapse (Step c). When false, flagged splats behave like
    // the rest (conform + repel) — use to A/B against the conform-only look.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Fade",
        meta=(ToolTip="Master toggle for the fade behavior. true (default): flagged splats dissolve in place and are gated out of the neighbor grid. false: flagged splats conform + repel like everything else (conform-only A/B). Editing recreates the proxy."))
    bool bEnableFade = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Fade",
        meta=(ClampMin="0.01", ToolTip="Seconds for a flagged splat's opacity to ramp from its initial value to 0, after which it is culled. Linear in opacity, so splats that start dimmer finish sooner. Editing recreates the proxy."))
    float FadeDurationSeconds = 2.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI",
        meta=(ToolTip="Half-extent of the world cube the splats inhabit. Drives the proxy's bounds (FBox(-WorldExtent, +WorldExtent)) and the spatial-hash sim→unit transform. Make at least as large as the SDF you're sampling, with margin for repulsion radius."))
    float WorldExtent = 500.f;

    // SplatGrowth/Affectors Step (b) Sphere N — sphere-affector slots. For each
    // bound actor (up to SplatMaxAffectors), when r.SplatRHI.Affector_Enable is 1
    // TickComponent snapshots its world location each frame, transforms to
    // component-local space, and pushes it to the proxy as an SDF operand
    // alongside Vol + Skel. Each affector inflates a local bulge in the
    // SDFSource==3 union; act-4 splats migrate onto whichever bulge is nearest and
    // return to OPos when every affector retracts. Per-affector radius is
    // r.SplatRHI.Affector_Radius (× PLY size) × that actor's transform scale, so
    // scaling an actor in-viewport sizes its sphere. Requires the act-4 stack
    // (GatedProjection + SDFUnion + a baked volume). Hard refs (TObjectPtr): GC nulls
    // an entry when its actor is destroyed mid-PIE, and the tick loop skips null/invalid
    // entries, packing the survivors contiguously — so destroying an affector quietly
    // disables it. (TArray<TWeakObjectPtr> is rejected by UHT under BlueprintReadWrite.)
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Affectors",
        meta=(DisplayName="Affector Actors",
              ToolTip="Drag AActors here to use them as sphere affectors (up to 8). Each TickComponent reads each actor's world location, transforms to this component's local space, and smin's it into the act-4 union as an operand. Splats migrate onto the nearest affector's bulge when it nears the berry skin and return home when all retreat. Master enable is r.SplatRHI.Affector_Enable; per-affector radius is r.SplatRHI.Affector_Radius (× PLY size) × the actor's scale."))
    TArray<TObjectPtr<AActor>> AffectorActors;

    // NeighborGrid3D config — uniform spatial hash over the WorldExtent cube.
    // CellSlots memory = NumCells.X*Y*Z * MaxNeighborsPerCell * 4 bytes.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|NeighborGrid",
        meta=(ToolTip="Uniform spatial-hash resolution over the world cube. Cell size = (2·WorldExtent) / NumCells.{X,Y,Z}. Should be ≈ repulsion radius so neighbor sweep stays 1×1×1 — wider stencils low-pass-filter the discrete Laplacian and kill the Turing instability."))
    FIntVector NumCells = FIntVector(32, 32, 32);

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|NeighborGrid",
        meta=(ToolTip="Per-cell capacity for the spatial-hash slot buffer. Overflow silently drops particles from the neighbor list (no error). CellSlots memory = NumCells.X*Y*Z * MaxNeighborsPerCell * 4 bytes — tune for memory vs. drop-rate."))
    int32 MaxNeighborsPerCell = 64;

    // Gray-Scott reaction-diffusion params. Defaults are the canonical
    // "fingerprints" regime (Pearson, 1993).
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|ReactionDiffusion",
        meta=(ToolTip="Master enable for the Gray-Scott RD dispatch. false (default): RD pass skipped; Activator stays at init (1.0 everywhere), Inhibitor at seeded values. Useful for isolating repulsion + homeostasis behavior from RD pattern formation. true: RD runs every frame."))
    bool bEnableReactionDiffusion = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|ReactionDiffusion",
        meta=(ToolTip="Diffusion coefficient for the U (activator) chemical in Gray-Scott RD. Da > Db is the usual setup — activator diffuses faster than inhibitor produces shorter wavelengths. Default 0.16 with Db=0.08 (2:1 ratio) is Pearson's canonical fingerprints regime."))
    float Da = 0.16f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|ReactionDiffusion",
        meta=(ToolTip="Diffusion coefficient for the V (inhibitor) chemical in Gray-Scott RD. Smaller relative to Da → longer pattern wavelength. Default 0.08 (½ Da)."))
    float Db = 0.08f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|ReactionDiffusion",
        meta=(ToolTip="Feed rate (F) in Gray-Scott. The rate at which U is replenished. (F,K)=(0.0367,0.0649) → coral/mitosis; (0.0545,0.062) → spots; (0.029,0.057) → stripes; (0.060,0.062) → fingerprints (default)."))
    float F = 0.060f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|ReactionDiffusion",
        meta=(ToolTip="Kill rate (K) in Gray-Scott. The rate at which V is removed. Drives regime selection together with F — see the F tooltip for canonical (F,K) pairs."))
    float K = 0.062f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|ReactionDiffusion",
        meta=(ToolTip="Multiplier on the RD integration time step (DeltaTime · RDStepScale). Lower = more stable, slower convergence; higher = faster but risks numerical blowup. Default 1.0."))
    float RDStepScale = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|ReactionDiffusion",
        meta=(ToolTip="Probability that a given particle is seeded with Inhibitor=1 on creation (Wang-hash deterministic, no RT RNG state). The seeds nucleate the Turing instability — too low and the field stays uniform, too high and patterns don't have room to organize. Default 0.05."))
    float InhibitorSeedProbability = 0.05f;

    // Repulsion + adaptive-radius homeostasis + SDF projection.
    // Sequencer-bindable via Float Property Track. The Setter pushes the new value to
    // the render-thread proxy without recreating it, preserving sim state across the
    // animation. Direct field assignment (or PostEditChangeProperty during manual
    // editor scrub) still triggers a full proxy recreate via MarkRenderStateDirty.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Setter, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="Capsule-SDF thickness parameter (also reused for animated SDF radius in Phase 3). Controls the visible substrate's apparent thickness independent of the underlying skeleton geometry. Sequencer-bindable via Float Property Track — the auto-generated setter pushes to the render-thread proxy without recreating it."))
    float BumpRadius = 50.0f;

    UFUNCTION(BlueprintCallable, Category = "SplatRHI|Repulsion")
    void SetBumpRadius(float NewRadius);

    // Smooth-min K is no longer a UPROPERTY. It split into three role-specific
    // knobs (Bevel smoothness / Joints smoothness / Projection band width) — see
    // docs/adr/0001-split-smoothmink-into-three-roles.md — and the three are driven
    // by CVars only (r.SplatRHI.SphereUnion_BevelSmoothness / .JointsSmoothness /
    // .ProjectionBandWidth). Sequencer-driven animation per knob would require
    // re-adding them as UPROPERTYs; the easy-to-delete principle says wait until
    // there's a concrete need.

    // Editor button — destroys the current scene proxy and creates a new one,
    // which re-runs CreateRenderThreadResources. All splat positions get
    // re-sampled on the current skeleton via surface-uniform spawn, all
    // reserves return to dormant, NextFreeReserveIdx resets, and any pending
    // activation queue is cleared. Useful for resetting after a wonky sim
    // state, parameter changes that don't auto-recreate, or A/B comparisons.
    UFUNCTION(CallInEditor, BlueprintCallable, Category = "SplatRHI",
        meta=(ToolTip="Destroy all splats and respawn them on the current skeleton. Resets reserve-pool allocation and any pending activations. Does NOT reset the skeleton itself."))
    void RespawnSplats();

    UFUNCTION(CallInEditor, BlueprintCallable, Category = "SplatRHI",
        meta=(ToolTip="Reset the skeleton to a random 3D star: one central node at origin plus 5-9 outer nodes radiating in uniformly random directions (length = StarSpokeLength), each connected to the center by one edge. Also respawns splats so they redistribute onto the new skeleton."))
    void ResetSkeletonToStar();

    UFUNCTION(CallInEditor, BlueprintCallable, Category = "SplatRHI",
        meta=(ToolTip="Branch-out seed (SplatGrowth/FadeConform FadeConform: Branch-out): wipe the skeleton and build a tiny radial star buried at the static asset's centroid (bounding-box center) — SeedStarSpokes spokes of length SeedStarRadiusFrac × the asset's smallest half-extent. Auto-invoked on the first promoted-static growth tick; exposed here for manual re-seeding. No respawn — the per-frame skeleton push carries it to the GPU without a proxy recreate."))
    void ResetSkeletonToCentroidStar();

    UFUNCTION(CallInEditor, BlueprintCallable, Category = "SplatRHI",
        meta=(ToolTip="Serialize the current skeleton (SkeletonNodes + SkeletonEdges) to a text representation and copy to the system clipboard. Callable during PIE / Movie Render so you can capture a grown skeleton's state mid-render, then paste it back onto the editor-world actor via Load Skeleton From Clipboard after stopping. The PIE actor is destroyed on stop, so this is the only way to persist runtime-grown skeletons back to the level."))
    void SaveSkeletonToClipboard();

    UFUNCTION(CallInEditor, BlueprintCallable, Category = "SplatRHI",
        meta=(ToolTip="Parse the system clipboard and overwrite this component's SkeletonNodes + SkeletonEdges with the parsed data. Expects the format produced by Save Skeleton To Clipboard. Marks the component dirty so the level prompts to save."))
    void LoadSkeletonFromClipboard();

    UFUNCTION(BlueprintCallable, Category = "SplatRHI",
        meta=(ToolTip="Save current skeleton to a text file. Relative paths resolve under <ProjectDir>/Saved/SplatSkeletons/. Absolute paths are used as-is. Useful for Sequencer Event Track triggers that capture multiple snapshots at different keyframes — pass a templated path like 'Snapshot_Frame_120.txt'. Same format as Save Skeleton To Clipboard."))
    void SaveSkeletonToFile(const FString& FilePath);

    UFUNCTION(BlueprintCallable, Category = "SplatRHI",
        meta=(ToolTip="Load skeleton from a text file produced by Save Skeleton To File. Relative paths resolve under <ProjectDir>/Saved/SplatSkeletons/. Marks the component dirty + respawns splats."))
    void LoadSkeletonFromFile(const FString& FilePath);

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeleton",
        meta=(ToolTip="Length of each spoke when ResetSkeletonToStar() is called. Default 200 = roughly 4× the default BumpRadius — produces a star whose spokes are clearly distinct but mutually visible at standard camera distance."))
    float StarSpokeLength = 200.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ClampMin="1", ToolTip="Branch-out: spoke count for the centroid star seed (ResetSkeletonToCentroidStar). Each spoke tip is a growth origin that extends + branches outward through the berry surface."))
    int32 SeedStarSpokes = 6;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ClampMin="0.001", ClampMax="0.5", ToolTip="Branch-out: centroid star spoke length as a fraction of the static asset's smallest bounding-box half-extent. Small (default 0.05) keeps the whole seed buried inside the berry, so the t=0 union equals the berry — branches appear only as growth pushes tips out through the skin."))
    float SeedStarRadiusFrac = 0.05f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Branch-out: pin the centroid star center (skeleton node 0) in place, exempting it from node-node repulsion so the seed stays anchored at the berry centroid while branches grow outward. Only affects the static centroid-star seed; ignored in procedural sim mode. Default true."))
    bool bPinSeedCenter = true;

    // Skeleton: nodes + edges defining the SDF surface as a union of capsule primitives
    // smoothly-min-blended together. Initialized to the Y shape in the constructor
    // (matching the pre-skeleton SplatSDF.ush hardcoded geometry); edit in details
    // panel or via Blueprint for custom shapes. Pushed to the GPU per tick.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeleton",
        meta=(ToolTip="Skeleton nodes — 3D positions whose pairs (via edges) define the capsule centerlines of the SDF surface. Initialized to the Y shape."))
    TArray<FSplatSkeletonNode> SkeletonNodes;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeleton",
        meta=(ToolTip="Skeleton edges — index pairs into SkeletonNodes plus per-edge thickness multipliers. Final per-edge thickness = ThicknessMultiplier · BumpRadius."))
    TArray<FSplatSkeletonEdge> SkeletonEdges;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeleton",
        meta=(ToolTip="If true, draws a wireframe of the skeleton (node positions + edge segments) over the splats each frame. Useful while editing the skeleton or watching growth dynamics. Independent of bDrawCountHUD (the text readout)."))
    bool bDrawSkeletonDebug = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeleton",
        meta=(ToolTip="If true (default), draws the on-screen splat-count HUD text (Active / Dormant / Total, per-frame neighbor-grid drops, skeleton node/edge counts). Independent of bDrawSkeletonDebug (the wireframe overlay) — toggle this off to hide the text while keeping the wireframe, or vice versa."))
    bool bDrawCountHUD = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Skeleton",
        meta=(ToolTip="When true (default), CPU rebuilds a median-split BVH over the skeleton edges each tick the skeleton changes. RepulsionCS uses it to skip far-away edges per SDF eval (O(log NumEdges) vs O(NumEdges) per query). Disable to fall back to the linear-loop SDF path (useful for A/B perf comparison)."))
    bool bUseEdgeBVH = true;

    // Phase 4 step 3 — CPU-side differential growth (Yu-flavored, no GPU readback yet).
    // Each tick (gated by bEnableGrowth): edge-split long edges, probabilistic tip
    // extension from leaf nodes, occasional branching, then O(N²) node-node repulsion
    // to prevent network self-overlap. The mutated SkeletonNodes/SkeletonEdges feed
    // the existing per-tick skeleton-push pipeline unchanged.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Setter=SetEnableGrowth, Category = "SplatRHI|Growth",
        meta=(ToolTip="Master enable for the CPU growth pass. false (default): skeleton stays static (whatever was authored or set by Sequencer). true: edge split + tip extension + branching + node repulsion run each tick on the game thread before the skeleton is pushed to the GPU. Sequencer-bindable via Bool Property Track — the auto-generated setter just flips the bool, no proxy recreate, no render-thread round-trip (growth is CPU-side game-thread work read in TickComponent)."))
    bool bEnableGrowth = false;

    UFUNCTION(BlueprintCallable, Category = "SplatRHI|Growth")
    void SetEnableGrowth(bool bNewEnable);

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Edges whose length exceeds this are split at the midpoint (one edge becomes two, a new node is inserted). Should be ≥ 2·GrowthStep so a just-grown tip edge doesn't immediately re-split."))
    float MaxEdgeLength = 300.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Distance the tip extends per growth event (cm/UE units). Smaller = smoother curl + more subdivision overhead; larger = chunkier, more polyline-looking."))
    float GrowthStep = 50.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Per-second probability that a given leaf node fires a tip extension. Scaled by DeltaTime each frame. Lower = sparse, slow growth; higher = explosive."))
    float TipGrowthRate = 0.5f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Small random angular wander applied to each tip extension (degrees off the parent edge direction). 0 = perfectly straight extensions; default 5° gives organic curl."))
    float TipJitterDegrees = 5.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Phase 4.4.4 — strength of chemotactic bias on tip extensions. 0 = pure random jitter (pre-4.4.4 behavior). 1 = tip extension direction strongly steers away from high-density neighboring nodes toward sparse regions, producing Lomas-style cellular folds that cover the substrate evenly instead of branching randomly. Requires growth to be running long enough for the particle layer's density readback to populate (1-3 frames of lag).", ClampMin="0", ClampMax="1"))
    float ChemotacticBiasStrength = 0.5f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Radius around the extending tip's parent node within which neighbor-node densities are sampled for the chemotactic bias. Larger = bias responds to broader regional density distributions; smaller = bias is local. Default scales with GrowthStep × 4 — empirically a good first cut."))
    float ChemotacticRadius = 200.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="When a tip fires, probability that it ALSO emits a second edge — turning a tip extension into a bifurcation. The second branch is rotated by BranchJitterDegrees off the parent direction around a random azimuth."))
    float BranchProbability = 0.1f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Angular offset of the secondary branch edge relative to the parent direction (degrees). 30° is the canonical L-system bifurcation angle. Random azimuth around the parent axis so successive branches don't all bend the same way."))
    float BranchJitterDegrees = 30.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Node-node repulsion strength. Each pair within NodeRepulsionRadius gets a (Strength/r²)-magnitude push apart, integrated by DeltaTime. Keeps the network from folding into itself before particle-layer repulsion catches up."))
    float NodeRepulsionStrength = 5000.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Cutoff radius for node-node repulsion. Pairs farther apart than this contribute nothing. Should be ≈ 2·GrowthStep so freshly-grown tip nodes still see their parents."))
    float NodeRepulsionRadius = 150.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Growth",
        meta=(ToolTip="Hard cap on skeleton node count. Once reached, edge-split and tip-extension stop firing (node repulsion still runs). Safety against runaway growth — node repulsion is O(N²) so this is also a perf budget knob. Bump along with NodeRepulsionStrength tuning as you scale up."))
    int32 MaxSkeletonNodes = 256;

    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

    // Pack the live-tunable sim UPROPERTYs into the transport POD the proxy mirrors.
    // The UPROPERTYs remain the authored source of truth; this is the single place
    // the field set is copied across the game-thread → render-thread seam.
    FSplatSimParams MakeSimParams() const;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="Reference radius used to scale repulsion strength: EffectiveStrength = RepulsionStrength · (RepulsionRadiusBase / MyR). Keeps per-particle force roughly constant as homeostasis adapts MyR. Should match the equilibrium R you expect at target density."))
    float RepulsionRadiusBase = 7.5f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="Lower bound on per-particle adaptive radius. Prevents homeostasis collapse into degenerate zero-radius state in high-density regions."))
    float RepulsionRadiusMin = 2.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="Upper bound on per-particle adaptive radius. Prevents isolated particles from growing R unboundedly (the failure mode that motivated the NClamp=max(NSmoothed,1) homeostasis softener)."))
    float RepulsionRadiusMax = 25.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="Desired in-range neighbor count per particle. Homeostasis steers R toward this target: TargetR = MyR · sqrt(TargetN / max(NSmoothed,1)). 12 ≈ first hex-shell + ε (Thomson-problem packing on a 2-sphere)."))
    float TargetNeighborCount = 12.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="EMA rate on the adaptive radius update: NewR = lerp(MyR, TargetR, RAdaptRate). Lower = slower adaptation (smoother, more sluggish); higher = faster (responsive, more wiggle). Default 0.1 ≈ 10-frame half-life."))
    float RAdaptRate = 0.1f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="EMA rate on observed neighbor count before it feeds the homeostasis update. Smooths integer-count jitter (a neighbor crossing the radius boundary changes N by ±1 instantaneously). Default 0.2 ≈ 5-frame half-life."))
    float NSmoothRate = 0.2f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="Base repulsion-force magnitude before R-scaling. Effective per-particle strength = RepulsionStrength · (RepulsionRadiusBase / MyR), so this knob is the equilibrium force at MyR=Base. Too high → kinetic plasma regime; too low → particles stack."))
    float RepulsionStrength = 50.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Repulsion",
        meta=(ToolTip="Per-frame velocity multiplier (1.0 = perfectly elastic, 0.0 = instant freeze). 0.999 is the Phase 1 sweet spot — keeps particles responsive without ringing. Faster-growing geometries may want 0.99 for quicker redistribution."))
    float Damping = 0.999f;

    // Covariance + anisotropic-splat shaping.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Anisotropy",
        meta=(ToolTip="EMA rate on the per-particle 2x2 covariance matrix (M_uu, M_uv, M_vv) computed in the splat's tangent frame. Mirrors NSmoothRate. Lower = smoother σ across frames (less flicker, more lag); higher = more responsive (more flicker)."))
    float SigmaSmoothRate = 0.2f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Anisotropy",
        meta=(ToolTip="Minimum σ_minor / σ_major ratio. Prevents pathological needle splats at grain boundaries where the neighbor covariance becomes highly anisotropic. 0 = uncapped; 1 = forced isotropic. Default 0.2."))
    float AnisotropyFloor = 0.2f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Anisotropy",
        meta=(ToolTip="false (default): density-match — σ_major aligns with the larger covariance eigenvector. Splat hugs the local neighbor cloud (canonical 2DGS / 3DGS interpretation). true: Voronoi-fill — σ_major rotates by π/2 to align with the sparse direction. Splat stretches into empty space, producing tighter cellular tiling. Effect is invisible at isotropic equilibrium; surfaces at grain boundaries and anisotropic regions."))
    bool bVoronoiFillMode = false;

    // Phase 4.4 cheap shader wins — perf knobs with optional quality tradeoffs.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Perf",
        meta=(ToolTip="When true, RepulsionCS writes |SDF(NewPos)| into CustomData[7] for the material's Newton-residual viz. When false (default), saves 1×NumEdges SDF evals per particle per frame. Turn on when debugging trap artifacts, off for production."))
    bool bWriteNewtonResidual = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Perf",
        meta=(ToolTip="When true (default), the post-Newton velocity tangent projection reuses the surface normal computed once at the start of the frame (at MyPosition). Saves 6×NumEdges SDF evals per particle per frame. False: recompute at NewPos for full accuracy. Disable if you see velocity bias visible as particles drifting in a preferred direction."))
    bool bReuseSurfaceN = true;

    // VF-side viz knobs.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Visualization",
        meta=(ToolTip="Global multiplier on the quad half-extent. Final size: 3 · max(σx, σy) · SplatScale (or fallback 0.2 + 1.8·Activator when σ ≤ 0). 3σ contains 99.7% of the Gaussian — staying inside this avoids visible square seams at the quad edge."))
    float SplatScale = 5.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Visualization",
        meta=(ToolTip="Splats whose .w channel (Activator viz packing) falls below this threshold are emitted as zero-size degenerate quads, suppressing their rasterization. 0 = render every splat; raise to mask out low-activator splats."))
    float SplatAlphaThreshold = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Visualization",
        meta=(ToolTip="false: camera-facing billboards (default). true: align the quad plane to the SDF surface normal (OrientFacesOut port). Splats become surface fragments — the visible mesh structure on the Y-shape."))
    bool bOrientToSurface = false;

    // Niagara ColorFromNeighborCount module port: lerp between Low and High
    // based on saturate(NeighborCount / NeighborTargetCountForColor).
    // Visualizes local density crystallite structure (Thomson defects).
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Visualization",
        meta=(ToolTip="Port of the Niagara ColorFromNeighborCount module: lerps the splat's VertexColor between NeighborColorLow and NeighborColorHigh based on saturate(NeighborCount / NeighborTargetCountForColor). NOTE: the assigned material must multiply VertexColor into Emissive (or BaseColor) for the tint to appear — VertexColor is plumbed in but the material decides whether to use it."))
    bool bColorFromNeighborCount = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Visualization",
        meta=(ToolTip="Color at NeighborCount ≤ 0 (low-density). Lerps toward NeighborColorHigh as count rises. Default blue."))
    FLinearColor NeighborColorLow = FLinearColor(0.f, 0.f, 1.f, 1.f);

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Visualization",
        meta=(ToolTip="Color at NeighborCount ≥ NeighborTargetCountForColor (high-density). Default red."))
    FLinearColor NeighborColorHigh = FLinearColor(1.f, 0.f, 0.f, 1.f);

    // Niagara default was 7.5. Anchors the ramp top — particles with smoothed
    // neighbor count at or above this hit the High color.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SplatRHI|Visualization",
        meta=(ToolTip="Anchors the top of the color ramp — particles whose smoothed neighbor count reaches or exceeds this hit NeighborColorHigh. Niagara default was 7.5; should be ≈ TargetNeighborCount for the ramp to span equilibrium."))
    float NeighborTargetCountForColor = 7.5f;

#if WITH_EDITOR
    virtual void PostEditChangeProperty(FPropertyChangedEvent& PropertyChangedEvent) override;
#endif

    // UPrimitiveComponent
    virtual FPrimitiveSceneProxy* CreateSceneProxy() override;
    virtual FBoxSphereBounds CalcBounds(const FTransform& LocalToWorld) const override;
    virtual void GetUsedMaterials(TArray<UMaterialInterface*>& OutMaterials, bool bGetDebugMaterials = false) const override;

    // UActorComponent — own the SceneViewExtension's lifetime so its
    // PreRenderViewFamily_RenderThread is invoked each frame the actor is in the world.
    virtual void OnRegister() override;
    virtual void OnUnregister() override;

private:
    TSharedPtr<FReactiveSplatViewExtension, ESPMode::ThreadSafe> ViewExtension;

    // CPU growth step — runs in TickComponent before the per-tick skeleton GPU push.
    // Mutates SkeletonNodes / SkeletonEdges in place. Deterministic per FrameCounter
    // (Wang-hash dice), so growth replays the same trajectory across runs at fixed dt.
    void TickGrowth_CPU(float DeltaTime);

    // BVH builder — median-split over the edge list (Phase 4.4.2 perf). Builds
    // a flat node array; layout matches SplatBVH.ush expectations (two FVector4f
    // per node: [BMin, asfloat(LeftChildIdx)] and [BMax, asfloat(RightChildIdx_or_EdgeIdx)]).
    // Leaf marker: LeftChildIdx == -1. Output node count = 2 * NumEdges - 1.
    // Cheap to rebuild from scratch each skeleton change at edge counts < ~10k.
    void BuildEdgeBVH(TArray<FVector4f>& OutNodes) const;

    // Monotonic frame counter for deterministic per-node Wang-hash dice during growth.
    // Incremented every TickComponent (independent of bEnableGrowth so resuming growth
    // mid-stream picks up at a different phase than where it paused — desirable: avoids
    // toggle-stuck repetition).
    uint32 FrameCounter = 0;

    // Branch-out (SplatGrowth/FadeConform FadeConform: Branch-out): set once the promoted-static growth
    // path has seeded the centroid star, so it isn't rebuilt every tick.
    bool bStaticSeedBuilt = false;

    // Phase 4.4.2 reserve pool — FIFO backlog of activations from growth events. Each
    // entry is a splat position + the activating edge's tangent (local-space, unit
    // length); the tangent drives the per-splat rotation written at activation so
    // branch splats render anisotropically aligned to their tube. By default the
    // whole backlog drains to the render thread once at the end of TickComponent, but the
    // act-5 activation throttle (r.SplatRHI.ReserveActivationRate) drains it at a capped
    // rate over multiple ticks, so a burst of new edges no longer floods the front in one
    // frame. Oldest entries (front) drain first.
    TArray<FBranchActivation> PendingReserveActivations;

    // Fractional remainder for the act-5 activation throttle's per-tick budget
    // (ReserveActivationRate * DeltaTime), carried across ticks so low rates aren't
    // quantized up to the framerate. Zeroed whenever the throttle is disabled.
    float ReserveActivationCarry = 0.0f;

    // Cumulative count of reserves activated by growth since the last RespawnSplats
    // (or proxy create). Used by the on-screen debug HUD to show participating splat
    // count without needing render-thread readback.
    int32 TotalReservesActivated = 0;

    // Helper: spawn K activations on the surface of the given edge (uniform around axis,
    // uniform along length). Each activation carries the position + the edge's tangent
    // direction (in component-local space, unit length). Mirrors the proxy-side
    // surface-uniform spawn logic.
    void SampleEdgeSurfacePositions(int32 EdgeIdx, int32 NumToSpawn, uint32 BaseHashSeed, TArray<FBranchActivation>& OutActivations) const;
};
