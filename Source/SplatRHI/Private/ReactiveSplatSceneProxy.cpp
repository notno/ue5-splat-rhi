#include "ReactiveSplatSceneProxy.h"
#include "ReactiveSplatComponent.h"
#include "ReactiveSplatViewExtension.h"
#include "SplatPLYAsset.h"
#include "PrimitiveViewRelevance.h"
#include "SceneInterface.h"
#include "Materials/Material.h"
#include "Materials/MaterialRenderProxy.h"
#include "MaterialDomain.h"
#include "Engine/Engine.h"
#include "SceneManagement.h"
#include "RHIBufferInitializer.h"
#include "RenderingThread.h"
#include "HAL/IConsoleManager.h"
#include "Async/ParallelFor.h"
#include "Generators/MarchingCubes.h"
#include "SplatBVHBuilder.h"
#if RHI_RAYTRACING
#include "RayTracingInstance.h"
#include "RayTracingDefinitions.h"
#endif

// SplatGrowth/FadeConform — proxy-side diagnostics (the view extension's
// LogSplatRHIDiag is file-static there). Used by the Step (a) classifier log.
DEFINE_LOG_CATEGORY_STATIC(LogSplatRHIProxy, Log, All);

// Step (h): file-scope so it's registered at module load (not lazily on first
// proxy render). Set to 1 to view the Option 3 post-tonemap raster in isolation,
// with the existing scene-color VF mesh-batch registration suppressed.
static TAutoConsoleVariable<int32> GSplatRHISuppressOriginalDraw(
    TEXT("r.SplatRHI.SuppressOriginalDraw"),
    0,
    TEXT("If 1, static-asset Gaussian-raster-pipeline proxies skip their existing VF mesh-batch ")
    TEXT("registration in GetDynamicMeshElements. The project+cull+sort dispatches in ")
    TEXT("PreRenderViewFamily_RenderThread still run (Option 3 reads their outputs); only ")
    TEXT("the final VF draw goes away. Default 0."),
    ECVF_RenderThreadSafe);

// SplatGrowth/PLYHull-Step-a.5 — magenta wireframe overlay of the convex hull,
// extracted via FMarchingCubes at PLY-load. PLY render path is untouched.
static TAutoConsoleVariable<int32> GSplatRHIConvexHullDebugMesh(
    TEXT("r.SplatRHI.ConvexHullDebugMesh"),
    0,
    TEXT("0 = off (default). 1 = draw convex-hull wireframe overlay (magenta)."),
    ECVF_RenderThreadSafe);

// SplatGrowth/SphereUnion-Step-a — cyan wireframe of the smooth-min union of
// per-splat spheres, marching-cubed at PLY-load. Radius and BevelSmoothness are
// fractions of the convex-hull bounding radius; consumed at proxy-create time,
// so change then recreate the actor (move it / toggle visibility) to re-extract.
static TAutoConsoleVariable<int32> GSplatRHISphereUnionDebugMesh(
    TEXT("r.SplatRHI.SphereUnionDebugMesh"),
    0,
    TEXT("0 = off (default). 1 = draw splat-sphere-union wireframe overlay (cyan)."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> GSplatRHISphereUnionConstantRadius(
    TEXT("r.SplatRHI.SphereUnion_ConstantRadius"),
    0.02f,
    TEXT("RadiusMode 0 only: per-splat sphere radius as a fraction of the bounding radius (× PLY size, default 0.02)."),
    ECVF_RenderThreadSafe);
// SmoothMinK split — three role-specific knobs (see ADR-0001). All three are
// authored as fractions of the PLY bounding radius (× PLY size); the proxy
// multiplies by ConvexHullSDF.BoundRadius (or WorldExtent in sim mode) before
// pushing to FSplatSimParams. Defaults all 0.02 → preserves today's visual:
// the legacy single SmoothMinK had the same 0.02 fraction, and the projection
// band's old kR = 0.02 × 1.0 (ProjBandReach default) collapses to the same value.
static TAutoConsoleVariable<float> GSplatRHISphereUnionBevelSmoothness(
    TEXT("r.SplatRHI.SphereUnion_BevelSmoothness"),
    0.02f,
    TEXT("PLY bevel smin — drives how rounded the captured shape's edges read in the baked sphere-union SDF volume (SDFBakeCS). Lower = sharper bake-time edges; higher = rounder/blobbier. Fraction of the asset bounding radius (× PLY size, default 0.02). Bake-time only; changing this triggers an auto re-bake."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> GSplatRHIJointsSmoothness(
    TEXT("r.SplatRHI.JointsSmoothness"),
    0.02f,
    TEXT("Live joints smin — fillet thickness where skeleton edges meet each other and where the growing skeleton meets the baked PLY volume. Lower = sharper joints; higher = wider, softer fillets. Fraction of the asset bounding radius (× PLY size, default 0.02). Applied live; no re-bake."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> GSplatRHIProjectionBandWidth(
    TEXT("r.SplatRHI.ProjectionBandWidth"),
    0.02f,
    TEXT("Projection band half-width — width of the soft transition zone where FadeConform: Gated Projection/5 splats hand off between berry skin and skeleton. Lower = sharper hand-off; higher = wider gradient. Fraction of the asset bounding radius (× PLY size, default 0.02). Formerly kR = SmoothMinK · ProjBandReach; now a direct dial. Applied live; no re-bake."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> GSplatRHISphereUnionGridDiv(
    TEXT("r.SplatRHI.SphereUnion_GridDiv"),
    16,
    TEXT("Marching-cubes resolution: cells span ~2*GridDiv across the diameter (default 16 = 32^3, fast for iteration; 32-64 for a final clean extraction). CubeSize = BoundRadius / GridDiv."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> GSplatRHISphereUnionRadiusMode(
    TEXT("r.SplatRHI.SphereUnion_RadiusMode"),
    1,
    TEXT("0 = uniform radius (SphereUnion_ConstantRadius). 1 = per-splat radius from the covariance scales (default): max(sigma_x, sigma_y, sigma_z) * SphereUnion_RadiusScale, capped at SphereUnion_RadiusMax * BoundRadius."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> GSplatRHISphereUnionRadiusScale(
    TEXT("r.SplatRHI.SphereUnion_RadiusScale"),
    1.0f,
    TEXT("Multiplier on the covariance-derived per-splat radius (RadiusMode 1). sigma is a std-dev and rendered splats span ~2-3 sigma, so >1 typically knits the union together."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> GSplatRHISphereUnionRadiusMax(
    TEXT("r.SplatRHI.SphereUnion_RadiusMax"),
    0.12f,
    TEXT("RadiusMode 1 only: caps per-splat radius at this fraction of the bounding radius (× PLY size, absolute — default 0.12, previously expressed as 6 × the old SphereUnion_Radius=0.02). Stops a few σ-outlier Gaussians in the captured PLY (pathologically large σ_max — NOT spatial floaters in the 3DGS-community sense) from inflating MaxRadius -> the BVH skip-pad -> collapsing pruning (CPU cost), and from spraying oversized spheres into the viz."),
    ECVF_RenderThreadSafe);
// SplatGrowth/SphereUnion Step (b) Wire. Feeds the splat-spheres into the skeleton
// SDF buffers (zero-length edges + BVH) so RepulsionCS Newton-projects onto the
// concave union. Consumed at proxy-create -> recreate the actor after changing.
// Pair with r.SplatRHI.ConvexHullTest_PromoteStaticSplats 1 (to run the sim on a
// static-asset proxy) and ConvexHullTest 0 (so SDFSource stays 0 = skeleton path).
static TAutoConsoleVariable<int32> GSplatRHISphereUnionTest(
    TEXT("r.SplatRHI.SphereUnionTest"),
    0,
    TEXT("0 = off (default). 1 = bake the splat-sphere smooth-min SDF into a 3D volume (SDFSource 2) so RepulsionCS Newton-projects onto it with an O(1) trilinear fetch per eval. Uses the same RadiusMode/_ConstantRadius/_RadiusScale/_RadiusMax/_BevelSmoothness as the viz."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> GSplatRHISphereUnionVolumeRes(
    TEXT("r.SplatRHI.SphereUnion_VolumeRes"),
    128,
    TEXT("SphereUnionTest only: SDF-volume grid resolution along the longest bounds axis (other axes scaled to keep cells ~cubic). 128 default; 64 faster bake, 256 sharper. Memory = Nx*Ny*Nz*4 bytes."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> GSplatRHISphereUnionDecimate(
    TEXT("r.SplatRHI.SphereUnion_Decimate"),
    1,
    TEXT("1 = downsample the splats to ~one representative sphere per decimation cell before building the SDF (default; render still uses all splats, only the SDF source thins). 0 = use every splat (slow BVH/bake at 1.5M)."),
    ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> GSplatRHISphereUnionDecimateRes(
    TEXT("r.SplatRHI.SphereUnion_DecimateRes"),
    64,
    TEXT("Decimation grid resolution along the longest bounds axis. Higher = more representative spheres = finer SDF but heavier bake. 64 default (~10-50k reps for a typical capture)."),
    ECVF_RenderThreadSafe);

// SplatGrowth/SphereUnion — BVH box visualization. Draws node AABBs at the
// given tree depth (-1 = off). Leaves shallower than the target depth are drawn
// too, so the whole partition is covered. High depths emit many boxes.
static TAutoConsoleVariable<int32> GSplatRHIBVHDebugLevel(
    TEXT("r.SplatRHI.BVHDebugLevel"),
    -1,
    TEXT("-1 = off (default). N >= 0 = draw sphere-union BVH node AABBs at tree depth N (orange)."),
    ECVF_RenderThreadSafe);

// CPU mirror of SplatBVH_SDF (SplatBVH.ush) for the sphere-union debug mesh.
// Spheres are zero-length edges, so the leaf SDF is |P - pos| - r_i; reduce via
// the same IQ-polynomial smooth-min. Radii is per-splat (indexed by leaf
// EdgeIndex); MaxRadius bounds the BVH skip-pad. K is absolute (already scaled by
// bounding radius at the call site) — at this point it's BevelSmoothness, the bake-time
// smin (matches what SDFBakeCS uses on the GPU side). Used for the marching-cubes
// wireframe extraction.
static float SphereUnionSDF_CPU(
    const FVector3f& P,
    const TArray<FVector4f>& Nodes,
    const TArray<FVector3f>& Positions,
    const TArray<float>& Radii, float MaxRadius, float K)
{
    if (Nodes.Num() < 2) { return 1e10f; }

    const float SkipPad = K + MaxRadius;
    float Accum = 1e10f;

    int32 Stack[64];
    int32 SP = 0;
    Stack[SP++] = 0;

    while (SP > 0)
    {
        const int32 NodeIdx = Stack[--SP];
        const FVector4f N0 = Nodes[NodeIdx * 2 + 0];
        const FVector4f N1 = Nodes[NodeIdx * 2 + 1];
        const FVector3f BMin(N0.X, N0.Y, N0.Z);
        const FVector3f BMax(N1.X, N1.Y, N1.Z);
        const int32 Left  = *reinterpret_cast<const int32*>(&N0.W);
        const int32 Right = *reinterpret_cast<const int32*>(&N1.W);

        // AABB distance (0 if inside).
        const FVector3f Outside = (BMin - P).ComponentMax(P - BMax).ComponentMax(FVector3f::ZeroVector);
        if (Outside.Size() > Accum + SkipPad) { continue; }

        if (Left == -1)
        {
            const int32 Idx = Right;
            if (Positions.IsValidIndex(Idx))
            {
                const float Ri = Radii.IsValidIndex(Idx) ? Radii[Idx] : MaxRadius;
                const float D = (P - Positions[Idx]).Size() - Ri;
                if (Accum >= 1e9f)
                {
                    Accum = D;
                }
                else
                {
                    const float Delta = FMath::Max(K - FMath::Abs(Accum - D), 0.f) / K;
                    Accum = FMath::Min(Accum, D) - K * 0.25f * Delta * Delta;
                }
            }
        }
        else if (SP + 2 <= 64)
        {
            Stack[SP++] = Left;
            Stack[SP++] = Right;
        }
    }
    return Accum;
}

static UMaterialInterface* LoadSplatTestMaterial()
{
    // H6-7 VSM diagnostic: default material doesn't cook shadow-depth
    // permutations against custom VFs. WorldGridMaterial does. Fall back to
    // default if it can't be loaded (cooked-game edge case).
    UMaterialInterface* Loaded = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/EngineMaterials/WorldGridMaterial"));
    return Loaded ? Loaded : UMaterial::GetDefaultMaterial(MD_Surface);
}

static UMaterialInterface* ResolveSplatMaterial(UReactiveSplatComponent* InComponent)
{
    // Component override wins; null falls back to WorldGridMaterial (safety net
    // for VSM shadow-depth permutations against the custom VF).
    if (InComponent && InComponent->Material)
    {
        return InComponent->Material;
    }
    return LoadSplatTestMaterial();
}

FReactiveSplatSceneProxy::FReactiveSplatSceneProxy(UReactiveSplatComponent* InComponent)
    : FPrimitiveSceneProxy(InComponent)
    , NumSplats(InComponent ? InComponent->NumSplats : 0)
    , WorldExtent(InComponent ? InComponent->WorldExtent : 100.f)
    , NumCells(InComponent ? InComponent->NumCells : FIntVector(32, 32, 32))
    , MaxNeighborsPerCell(InComponent ? InComponent->MaxNeighborsPerCell : 64)
    // Live-tunable sim knobs are mirrored as one FSplatSimParams, assigned in the
    // ctor body below. A default-constructed FSplatSimParams already matches the
    // old per-field fallbacks, so the null-component case needs no init here.
    , NumInitialActiveAtSpawn(InComponent ? FMath::Clamp(InComponent->NumInitialActive, 0, InComponent->NumSplats) : 10000)
    , NextFreeReserveIdx(InComponent ? FMath::Clamp(InComponent->NumInitialActive, 0, InComponent->NumSplats) : 10000)
    , SplatScale(InComponent ? InComponent->SplatScale : 5.0f)
    , SplatAlphaThreshold(InComponent ? InComponent->SplatAlphaThreshold : 0.0f)
    , bOrientToSurface(InComponent ? InComponent->bOrientToSurface : false)
    , bColorFromNeighborCount(InComponent ? InComponent->bColorFromNeighborCount : false)
    , NeighborColorLow(InComponent ? InComponent->NeighborColorLow : FLinearColor(0.f, 0.f, 1.f, 1.f))
    , NeighborColorHigh(InComponent ? InComponent->NeighborColorHigh : FLinearColor(1.f, 0.f, 0.f, 1.f))
    , NeighborTargetCountForColor(InComponent ? InComponent->NeighborTargetCountForColor : 7.5f)
    , Material(ResolveSplatMaterial(InComponent))
    , MatRelevance(Material->GetRelevance(GetScene().GetShaderPlatform()))
    , bDrawSkeletonDebug(InComponent ? InComponent->bDrawSkeletonDebug : true)
    , SpawnSkeletonNodes([InComponent]() {
        TArray<FVector3f> Out;
        if (InComponent) {
            Out.Reserve(InComponent->SkeletonNodes.Num());
            for (const FSplatSkeletonNode& N : InComponent->SkeletonNodes)
                Out.Add(FVector3f((float)N.Position.X, (float)N.Position.Y, (float)N.Position.Z));
        }
        return Out;
    }())
    , SpawnSkeletonEdges([InComponent]() {
        TArray<FIntPoint> Out;
        if (InComponent) {
            Out.Reserve(InComponent->SkeletonEdges.Num());
            for (const FSplatSkeletonEdge& E : InComponent->SkeletonEdges)
                Out.Add(FIntPoint(E.NodeA, E.NodeB));
        }
        return Out;
    }())
    , VertexFactory(GetScene().GetFeatureLevel())
{
    // Mirror the component's live-tunable sim knobs (Gray-Scott, repulsion, SDF,
    // fade) in one shot. MakeSimParams() derives FadeRate and the uint bools. The
    // null-component path (cooked-default proxy, never actually sims) needs the
    // explicit defaults factory since the uniform-buffer struct zero-initializes.
    SimParams = InComponent ? InComponent->MakeSimParams() : MakeDefaultSplatSimParams();

    // PLY-import diversion: snapshot the asset's parsed arrays on the game thread
    // so CreateRenderThreadResources can fill GPU buffers without touching the UObject.
    if (InComponent && InComponent->StaticSplatAsset)
    {
        const USplatPLYAsset* Asset = InComponent->StaticSplatAsset;
        bStaticAssetMode = true;
        bUseGaussianRasterPipeline   = InComponent->bUseGaussianRasterPipeline;
        StaticAssetPositions = Asset->Positions;
        StaticAssetRotations = Asset->Rotations;
        StaticAssetScales    = Asset->Scales;
        StaticAssetColors    = Asset->Colors;
        StaticAssetSHRest    = Asset->SHRestCoefs;
        StaticAssetBounds    = Asset->BoundingBox;
        StaticAssetSHBasisInverse = USplatPLYAsset::GetInverseBasisMatrix(Asset->BasisTransform);

        // Static-asset sizing (SplatGrowth FadeConform: Branch Coverage — Branch Coverage): the imported
        // berry occupies the first PLYCount slots and is fully active from frame 0.
        // NumSplats (editor "Max Num Splats") is the capacity ceiling; the tail
        // [PLYCount, NumSplats) is the dormant reserve activated onto growing
        // skeleton branches. Clamp up so we never allocate below the asset; reserve
        // = NumSplats - PLYCount. Reserve is opt-in: leave Max Num Splats == PLY
        // count for the original no-reserve behavior.
        const int32 PLYCount    = Asset->Positions.Num();
        NumSplats               = FMath::Max(NumSplats, PLYCount);
        NumInitialActiveAtSpawn = PLYCount;
        NextFreeReserveIdx      = PLYCount;
        BranchInheritWatermark  = PLYCount;  // appearance-pass NN dispatch covers (Watermark, NextFree]
        if (NumSplats <= PLYCount)
        {
            UE_LOG(LogTemp, Warning,
                TEXT("SplatRHI: Max Num Splats (%d) <= asset splat count (%d) — no reserve for branch growth. Raise Max Num Splats to cover grown skeleton branches."),
                NumSplats, PLYCount);
        }

        ConvexHullSDF = FConvexHullSDF::Build(StaticAssetPositions, 256);

        // SplatGrowth/FadeConform Step (a) — Classify. Tag each splat bFade =
        // (scaleMax > S) || (lum > L). scaleMax = max(σx,σy,σz) is linear σ in sim
        // units (parser already exp()'d + ×ImportScale). lum is Rec.709 of the
        // decoded DC color max(0, 0.5 + SH_C0·f_dc) — matching the projection pass'
        // color decode (SplatPLYAsset.cpp:404-413), so the metric tracks what the
        // eye sees. A negative threshold means "auto": the FadeAutoPercentile-th
        // percentile of that distribution, computed per-asset so the flagged set is
        // never empty/everything on first run. Step (a) only computes + uploads the
        // flag (and logs the split); Step (b) adds the fade-vs-conform branch.
        {
            const int32 Count = StaticAssetScales.Num();
            StaticAssetFadeFlags.SetNumZeroed(Count);
            if (Count > 0)
            {
                constexpr float SH_C0 = 0.28209479177387814f;  // 0.5·sqrt(1/π)
                TArray<float> ScaleMax; ScaleMax.SetNumUninitialized(Count);
                TArray<float> Lum;      Lum.SetNumUninitialized(Count);
                for (int32 i = 0; i < Count; ++i)
                {
                    const FVector3f& S = StaticAssetScales[i];
                    ScaleMax[i] = FMath::Max3(S.X, S.Y, S.Z);
                    const FLinearColor& C = StaticAssetColors[i];  // R/G/B = raw f_dc
                    const float r = FMath::Max(0.f, 0.5f + SH_C0 * C.R);
                    const float g = FMath::Max(0.f, 0.5f + SH_C0 * C.G);
                    const float b = FMath::Max(0.f, 0.5f + SH_C0 * C.B);
                    Lum[i] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                }

                // Sorted copies drive both the auto-thresholds and the calibration
                // histogram below. Originals stay in ScaleMax/Lum for the compare.
                TArray<float> SortedScale = ScaleMax; SortedScale.Sort();
                TArray<float> SortedLum   = Lum;      SortedLum.Sort();
                const float Pct = FMath::Clamp(InComponent->FadeAutoPercentile, 0.f, 1.f);
                auto At = [](const TArray<float>& V, float Q) -> float
                {
                    const int32 Idx = FMath::Clamp((int32)(Q * (V.Num() - 1)), 0, V.Num() - 1);
                    return V[Idx];
                };
                const float S = InComponent->FadeScaleThreshold     >= 0.f
                    ? InComponent->FadeScaleThreshold     : At(SortedScale, Pct);
                const float L = InComponent->FadeLuminanceThreshold >= 0.f
                    ? InComponent->FadeLuminanceThreshold : At(SortedLum, Pct);
                const bool bRequireBoth = InComponent->bFadeRequireBigAndBright;

                int32 NumFaded = 0;
                for (int32 i = 0; i < Count; ++i)
                {
                    const bool bBig    = ScaleMax[i] > S;
                    const bool bBright = Lum[i]      > L;
                    const bool bFade   = bRequireBoth ? (bBig && bBright) : (bBig || bBright);
                    StaticAssetFadeFlags[i] = bFade ? 1u : 0u;
                    NumFaded += bFade ? 1 : 0;
                }

                UE_LOG(LogSplatRHIProxy, Log,
                    TEXT("[FadeConform Step a] %d/%d splats flagged fade (%.1f%%, combine=%s). ScaleThresh=%.4f%s LumThresh=%.4f%s | scaleMax[min/p50/p90/p99/max]=%.4f/%.4f/%.4f/%.4f/%.4f | lum[min/p50/p90/p99/max]=%.4f/%.4f/%.4f/%.4f/%.4f"),
                    NumFaded, Count, 100.f * NumFaded / (float)Count,
                    bRequireBoth ? TEXT("AND") : TEXT("OR"),
                    S, InComponent->FadeScaleThreshold     >= 0.f ? TEXT("") : TEXT(" (auto)"),
                    L, InComponent->FadeLuminanceThreshold >= 0.f ? TEXT("") : TEXT(" (auto)"),
                    At(SortedScale, 0.f), At(SortedScale, 0.5f), At(SortedScale, 0.9f), At(SortedScale, 0.99f), At(SortedScale, 1.f),
                    At(SortedLum,   0.f), At(SortedLum,   0.5f), At(SortedLum,   0.9f), At(SortedLum,   0.99f), At(SortedLum,   1.f));
            }
        }
    }
    // SimToUnit: world cube [-WorldExtent, +WorldExtent]^3 → unit cube [0,1]^3.
    // Affine: unit = (world + WorldExtent) / (2 * WorldExtent). Stored as full
    // float4x4 for Niagara HLSL signature parity and future grid orientations.
    const float Inv = 1.f / (2.f * WorldExtent);
    SimToUnit = FMatrix44f(
        FPlane4f(Inv, 0.f, 0.f, 0.f),
        FPlane4f(0.f, Inv, 0.f, 0.f),
        FPlane4f(0.f, 0.f, Inv, 0.f),
        FPlane4f(0.5f, 0.5f, 0.5f, 1.f));

    bWillEverBeLit = true;

    // H6-7 VSM diagnostic: explicit shadow + GPUScene opt-in.
    bCastDynamicShadow = true;
    bCastStaticShadow  = false;
    bAffectDynamicIndirectLighting = false;
    bAffectDistanceFieldLighting  = false;
    bVFRequiresPrimitiveUniformBuffer = true;
    bSupportsGPUScene = true;  // required for VSM non-Nanite raster gather
}

FReactiveSplatSceneProxy::~FReactiveSplatSceneProxy()
{
    // Universal teardown catch. DestroyRenderThreadResources normally unregisters us, but
    // an abnormal teardown path can skip it, leaving a dangling pointer in GActiveProxies
    // (read later as freed memory -> GPU/CPU garbage). The destructor is the one step that
    // always runs before the allocation is freed, so unregister here too. Guarded on bAlive
    // so a proxy that was never added to the scene (CreateRTR / RegisterProxy never ran)
    // doesn't trip the render-thread check; a registered proxy is always destroyed on the
    // render thread, so the check holds. RemoveSingle is a no-op if DestroyRTR already ran.
    if (bAlive)
    {
        ReactiveSplat::UnregisterProxy_RenderThread(this);
        bAlive = false;
    }
}

void FReactiveSplatSceneProxy::SetSkeleton_RT(FRHICommandListBase& RHICmdList,
                                              const TArray<FVector4f>& PackedA,
                                              const TArray<FVector4f>& PackedB)
{
    check(IsInRenderingThread());
    check(PackedA.Num() == PackedB.Num());
    const uint32 NewCount = (uint32)PackedA.Num();
    if (NewCount == 0)
    {
        NumEdges = 0;
        return;
    }

    // Grow-only allocation: recreate buffer when capacity is insufficient. Keeps
    // the steady-state per-frame path lock+copy only, no allocator churn.
    const uint32 Bytes = NewCount * sizeof(FVector4f);
    if (NewCount > SkeletonBufferCapacity || !SkeletonEdgesABuffer.IsValid())
    {
        // Release old.
        SkeletonEdgesASRV.SafeRelease();
        SkeletonEdgesABuffer.SafeRelease();
        SkeletonEdgesBSRV.SafeRelease();
        SkeletonEdgesBBuffer.SafeRelease();

        // Allocate at requested size. Dynamic so per-frame Lock writes don't fence.
        auto MakeBuf = [&RHICmdList, Bytes](const TCHAR* Name) -> FBufferRHIRef {
            const FRHIBufferCreateDesc Desc =
                FRHIBufferCreateDesc::Create(Name, Bytes, sizeof(FVector4f),
                    EBufferUsageFlags::ShaderResource | EBufferUsageFlags::Dynamic | EBufferUsageFlags::VertexBuffer)
                .SetInitActionZeroData()
                .DetermineInitialState();
            return RHICmdList.CreateBuffer(Desc);
        };
        SkeletonEdgesABuffer = MakeBuf(TEXT("SplatSkeletonEdgesA"));
        SkeletonEdgesBBuffer = MakeBuf(TEXT("SplatSkeletonEdgesB"));
        SkeletonEdgesASRV = RHICmdList.CreateShaderResourceView(SkeletonEdgesABuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));
        SkeletonEdgesBSRV = RHICmdList.CreateShaderResourceView(SkeletonEdgesBBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));
        SkeletonBufferCapacity = NewCount;
    }

    // Per-frame data push: lock + memcpy + unlock. Pattern mirrors H8 BLAS refit
    // (proxy.cpp earlier) — pipeline switch handled by surrounding command list.
    {
        void* DstA = RHICmdList.LockBuffer(SkeletonEdgesABuffer, 0, Bytes, RLM_WriteOnly);
        FMemory::Memcpy(DstA, PackedA.GetData(), Bytes);
        RHICmdList.UnlockBuffer(SkeletonEdgesABuffer);
    }
    {
        void* DstB = RHICmdList.LockBuffer(SkeletonEdgesBBuffer, 0, Bytes, RLM_WriteOnly);
        FMemory::Memcpy(DstB, PackedB.GetData(), Bytes);
        RHICmdList.UnlockBuffer(SkeletonEdgesBBuffer);
    }

    NumEdges = NewCount;
    // Snapshot for the debug-viz draw on render thread without re-reading the
    // game-thread UPROPERTY arrays.
    SkeletonDebugA = PackedA;
    SkeletonDebugB = PackedB;
}

void FReactiveSplatSceneProxy::SetEdgeBVH_RT(FRHICommandListBase& RHICmdList, const TArray<FVector4f>& BVHNodesIn)
{
    check(IsInRenderingThread());
    const uint32 NewCount = (uint32)BVHNodesIn.Num();
    if (NewCount == 0)
    {
        NumBVHNodes = 0;  // signals SDF_AT to take the linear-loop fallback
        return;
    }

    // Grow-only allocation; same pattern as SetSkeleton_RT.
    const uint32 Bytes = NewCount * sizeof(FVector4f);
    if (NewCount > BVHBufferCapacity || !BVHNodesBuffer.IsValid())
    {
        BVHNodesSRV.SafeRelease();
        BVHNodesBuffer.SafeRelease();
        const FRHIBufferCreateDesc Desc =
            FRHIBufferCreateDesc::Create(TEXT("SplatBVHNodes"), Bytes, sizeof(FVector4f),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::Dynamic | EBufferUsageFlags::VertexBuffer)
            .SetInitActionZeroData()
            .DetermineInitialState();
        BVHNodesBuffer = RHICmdList.CreateBuffer(Desc);
        BVHNodesSRV = RHICmdList.CreateShaderResourceView(BVHNodesBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));
        BVHBufferCapacity = NewCount;
    }

    // Per-frame data push: lock + memcpy + unlock. Node count divides evenly
    // by 2 (each node = two float4); SplatBVH.ush reads as nodes via index*2.
    {
        void* Dst = RHICmdList.LockBuffer(BVHNodesBuffer, 0, Bytes, RLM_WriteOnly);
        FMemory::Memcpy(Dst, BVHNodesIn.GetData(), Bytes);
        RHICmdList.UnlockBuffer(BVHNodesBuffer);
    }

    // SplatBVH.ush uses NumBVHNodes as the actual node count (= float4 pair count = NewCount / 2).
    NumBVHNodes = NewCount / 2;
}

// SplatGrowth/SphereUnion bake input. Mirrors SetSkeleton_RT but writes the Bake*
// buffers, which only SDFBakeCS reads. One-shot (uploaded at proxy build), so there's
// no grow-only fast path — just release + allocate + write. No debug-viz snapshot:
// the sphere set is bake fodder, not a skeleton to draw.
void FReactiveSplatSceneProxy::SetBakeSkeleton_RT(FRHICommandListBase& RHICmdList,
                                                  const TArray<FVector4f>& PackedA,
                                                  const TArray<FVector4f>& PackedB)
{
    check(IsInRenderingThread());
    check(PackedA.Num() == PackedB.Num());
    const uint32 NewCount = (uint32)PackedA.Num();
    BakeEdgesASRV.SafeRelease();
    BakeEdgesABuffer.SafeRelease();
    BakeEdgesBSRV.SafeRelease();
    BakeEdgesBBuffer.SafeRelease();
    BakeNumEdges = 0;
    if (NewCount == 0)
    {
        return;
    }

    const uint32 Bytes = NewCount * sizeof(FVector4f);
    auto MakeBuf = [&RHICmdList, Bytes](const TCHAR* Name, const void* Data) -> FBufferRHIRef {
        const FRHIBufferCreateDesc Desc =
            FRHIBufferCreateDesc::Create(Name, Bytes, sizeof(FVector4f),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::VertexBuffer)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer Init = RHICmdList.CreateBufferInitializer(Desc);
        Init.WriteData(Data, Bytes);
        return Init.Finalize();
    };
    BakeEdgesABuffer = MakeBuf(TEXT("SplatBakeEdgesA"), PackedA.GetData());
    BakeEdgesBBuffer = MakeBuf(TEXT("SplatBakeEdgesB"), PackedB.GetData());
    BakeEdgesASRV = RHICmdList.CreateShaderResourceView(BakeEdgesABuffer,
        FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_A32B32G32R32F));
    BakeEdgesBSRV = RHICmdList.CreateShaderResourceView(BakeEdgesBBuffer,
        FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_A32B32G32R32F));
    BakeNumEdges = NewCount;
}

void FReactiveSplatSceneProxy::SetBakeBVH_RT(FRHICommandListBase& RHICmdList, const TArray<FVector4f>& BVHNodesIn)
{
    check(IsInRenderingThread());
    const uint32 NewCount = (uint32)BVHNodesIn.Num();
    BakeBVHNodesSRV.SafeRelease();
    BakeBVHNodesBuffer.SafeRelease();
    BakeNumBVHNodes = 0;
    if (NewCount == 0)
    {
        return;
    }

    const uint32 Bytes = NewCount * sizeof(FVector4f);
    const FRHIBufferCreateDesc Desc =
        FRHIBufferCreateDesc::Create(TEXT("SplatBakeBVHNodes"), Bytes, sizeof(FVector4f),
            EBufferUsageFlags::ShaderResource | EBufferUsageFlags::VertexBuffer)
        .SetInitActionInitializer()
        .DetermineInitialState();
    FRHIBufferInitializer Init = RHICmdList.CreateBufferInitializer(Desc);
    Init.WriteData(BVHNodesIn.GetData(), Bytes);
    BakeBVHNodesBuffer = Init.Finalize();
    BakeBVHNodesSRV = RHICmdList.CreateShaderResourceView(BakeBVHNodesBuffer,
        FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_A32B32G32R32F));
    // float4-pair count = node count, same convention as SetEdgeBVH_RT.
    BakeNumBVHNodes = NewCount / 2;
}

void FReactiveSplatSceneProxy::SetNodePositions_RT(FRHICommandListBase& RHICmdList, const TArray<FVector4f>& NodePositions)
{
    check(IsInRenderingThread());
    const uint32 NewCount = (uint32)NodePositions.Num();
    if (NewCount == 0)
    {
        NumNodes = 0;
        return;
    }

    const uint32 Bytes = NewCount * sizeof(FVector4f);
    // Grow-only positions buffer.
    if (NewCount > NodePositionsCapacity || !NodePositionsBuffer.IsValid())
    {
        NodePositionsSRV.SafeRelease();
        NodePositionsBuffer.SafeRelease();
        const FRHIBufferCreateDesc Desc =
            FRHIBufferCreateDesc::Create(TEXT("SplatNodePositions"), Bytes, sizeof(FVector4f),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::Dynamic | EBufferUsageFlags::VertexBuffer)
            .SetInitActionZeroData()
            .DetermineInitialState();
        NodePositionsBuffer = RHICmdList.CreateBuffer(Desc);
        NodePositionsSRV = RHICmdList.CreateShaderResourceView(NodePositionsBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));
        NodePositionsCapacity = NewCount;
    }
    {
        void* Dst = RHICmdList.LockBuffer(NodePositionsBuffer, 0, Bytes, RLM_WriteOnly);
        FMemory::Memcpy(Dst, NodePositions.GetData(), Bytes);
        RHICmdList.UnlockBuffer(NodePositionsBuffer);
    }

    // Grow-only density buffer (one uint32 per node). Cleared each frame in view ext.
    const uint32 DensityBytes = NewCount * sizeof(uint32);
    if (NewCount > NodeDensityCapacity || !NodeDensityBuffer.IsValid())
    {
        NodeDensityUAV.SafeRelease();
        NodeDensityBuffer.SafeRelease();
        const FRHIBufferCreateDesc Desc =
            FRHIBufferCreateDesc::Create(TEXT("SplatNodeDensity"), DensityBytes, sizeof(uint32),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess | EBufferUsageFlags::SourceCopy)
            .SetInitActionZeroData()
            .DetermineInitialState();
        NodeDensityBuffer = RHICmdList.CreateBuffer(Desc);
        NodeDensityUAV = RHICmdList.CreateUnorderedAccessView(NodeDensityBuffer,
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_UINT));
        NodeDensityCapacity = NewCount;
        if (!NodeDensityReadback)
        {
            NodeDensityReadback = MakeUnique<FRHIGPUBufferReadback>(TEXT("SplatRHI_NodeDensityReadback"));
        }
        bNodeDensityReadbackPending = false;  // cancel any in-flight (stale slot count)
    }

    NumNodes = NewCount;
}

int32 FReactiveSplatSceneProxy::ActivateReserves_RT(FRHICommandListBase& RHICmdList, const TArray<FBranchActivation>& NewActivations)
{
    check(IsInRenderingThread());
    if (NewActivations.Num() == 0 || NextFreeReserveIdx >= NumSplats
        || !PositionsBuffer.IsValid() || !ScalesBuffer.IsValid() || !RotationsBuffer.IsValid())
    {
        return 0;
    }

    const int32 Remaining = NumSplats - NextFreeReserveIdx;
    const int32 NumToActivate = FMath::Min(NewActivations.Num(), Remaining);
    if (NumToActivate == 0) return 0;

    // Sample the appearance-pass shape CVars once for the whole batch. Cheap; no need
    // to reread per splat. BaseSize is × PLY size (× ConvexHullSDF.BoundRadius gives
    // world-cm sigma); Anisotropy is along-tangent / radial ratio (>=1 means longer
    // along tangent than across). Branch.* CVars live in ReactiveSplatViewExtension
    // alongside the BranchColor family; FindConsoleVariable here avoids a cross-TU
    // extern. Defaults sized so first-light is a sensible isotropic small splat.
    auto ReadFloatCVar = [](const TCHAR* Name, float DefaultValue) -> float
    {
        IConsoleVariable* CVar = IConsoleManager::Get().FindConsoleVariable(Name);
        return CVar ? CVar->GetFloat() : DefaultValue;
    };
    const float BoundRadius     = FMath::Max(ConvexHullSDF.BoundRadius, 1e-3f);
    const float BaseSizeFrac    = FMath::Max(ReadFloatCVar(TEXT("r.SplatRHI.Branch.BaseSize"), 0.01f), 0.f);
    const float BaseSigma       = BaseSizeFrac * BoundRadius;
    const float Anisotropy      = FMath::Max(ReadFloatCVar(TEXT("r.SplatRHI.Branch.Anisotropy"), 1.f), 1e-3f);
    const float SigmaAlong      = BaseSigma * Anisotropy;
    const float SigmaRadial     = BaseSigma;

    // Build CPU-side staging for the three buffers. Scales is float4(σx, σy, σz, _);
    // Rotations is float4 quat. Standard PLY convention: Scales is per-splat-local
    // and the per-splat rotation orients the local axes in component space, which
    // SplatProjectCS then composes with LocalToWorld via the existing Σ_view math.
    // We lay the local σ as (σ_along, σ_radial, σ_radial) — major axis on X — and
    // build a quaternion that maps local +X onto the activating tangent.
    TArray<FVector4f> PositionsStaging;
    TArray<FVector4f> ScalesStaging;
    TArray<FVector4f> RotationsStaging;
    PositionsStaging.SetNumUninitialized(NumToActivate);
    ScalesStaging.SetNumUninitialized(NumToActivate);
    RotationsStaging.SetNumUninitialized(NumToActivate);
    for (int32 i = 0; i < NumToActivate; ++i)
    {
        const FBranchActivation& A = NewActivations[i];
        PositionsStaging[i] = A.Pos;
        ScalesStaging[i]    = FVector4f(SigmaAlong, SigmaRadial, SigmaRadial, 0.f);

        // Tangent is unit (built from GetSafeNormal upstream). Quat that rotates
        // local +X onto Tangent: axis = cross(+X, T), angle = acos(dot(+X, T)).
        // Use the half-angle identity Q = (axis * sin(θ/2), cos(θ/2)) derived from
        // the shortest-arc construction to avoid trig: Q = normalize(([1,0,0] × T), 1 + T.x)
        // which collapses to (0, -T.z, T.y, 1 + T.x) / |·| — but the sign convention
        // for the cross has to follow the row-vector / pre-multiplied math used by
        // QuatToMat3 in SplatProjectCS. Match FQuat4f::FindBetweenNormals on the safe
        // path so this stays unsurprising; the degenerate antiparallel case picks a
        // perpendicular axis explicitly.
        const FVector3f& T = A.Tangent;
        FQuat4f Q;
        if (T.X > 0.9999f)
        {
            Q = FQuat4f::Identity;
        }
        else if (T.X < -0.9999f)
        {
            // 180° rotation around any axis perpendicular to X. Pick Z arbitrarily.
            Q = FQuat4f(0.f, 0.f, 1.f, 0.f);
        }
        else
        {
            const FVector3f Axis = FVector3f::CrossProduct(FVector3f(1.f, 0.f, 0.f), T).GetSafeNormal();
            const float CosA  = T.X;
            const float HalfC = FMath::Sqrt(FMath::Max(0.5f * (1.f + CosA), 0.f));
            const float HalfS = FMath::Sqrt(FMath::Max(0.5f * (1.f - CosA), 0.f));
            Q = FQuat4f(Axis.X * HalfS, Axis.Y * HalfS, Axis.Z * HalfS, HalfC);
            Q.Normalize();
        }
        RotationsStaging[i] = FVector4f(Q.X, Q.Y, Q.Z, Q.W);
    }

    // Three CPU-write LockBuffer calls into the contiguous reserve range.
    const uint32 OffsetBytes = NextFreeReserveIdx * sizeof(FVector4f);
    const uint32 SizeBytes   = NumToActivate     * sizeof(FVector4f);

    void* PosDst = RHICmdList.LockBuffer(PositionsBuffer, OffsetBytes, SizeBytes, RLM_WriteOnly);
    FMemory::Memcpy(PosDst, PositionsStaging.GetData(), SizeBytes);
    RHICmdList.UnlockBuffer(PositionsBuffer);

    void* ScaleDst = RHICmdList.LockBuffer(ScalesBuffer, OffsetBytes, SizeBytes, RLM_WriteOnly);
    FMemory::Memcpy(ScaleDst, ScalesStaging.GetData(), SizeBytes);
    RHICmdList.UnlockBuffer(ScalesBuffer);

    void* RotDst = RHICmdList.LockBuffer(RotationsBuffer, OffsetBytes, SizeBytes, RLM_WriteOnly);
    FMemory::Memcpy(RotDst, RotationsStaging.GetData(), SizeBytes);
    RHICmdList.UnlockBuffer(RotationsBuffer);

    NextFreeReserveIdx += NumToActivate;
    return NumToActivate;
}

SIZE_T FReactiveSplatSceneProxy::GetTypeHash() const
{
    static size_t Id;
    return reinterpret_cast<SIZE_T>(&Id);
}

FPrimitiveViewRelevance FReactiveSplatSceneProxy::GetViewRelevance(const FSceneView* View) const
{
    FPrimitiveViewRelevance R;
    R.bDrawRelevance    = IsShown(View);
    R.bShadowRelevance  = IsShadowCast(View);
    R.bDynamicRelevance = true;
    R.bStaticRelevance  = false;
    R.bRenderInMainPass = ShouldRenderInMainPass();
    MatRelevance.SetPrimitiveViewRelevance(R);
    R.bVelocityRelevance = DrawsVelocity() && R.bOpaque && R.bRenderInMainPass;
    return R;
}

// Smoothness CVars are authored as × PLY size fractions. In static-asset mode the
// scale is the asset's bounding-sphere radius; in sim mode there's no PLY, so the
// world cube half-extent is a sensible fallback (matches the typical asset's
// characteristic length on a default project setup).
float FReactiveSplatSceneProxy::GetSmoothnessReferenceLength_RT() const
{
    return (ConvexHullSDF.BoundRadius > 0.f) ? ConvexHullSDF.BoundRadius : FMath::Max(WorldExtent, 1.f);
}

// Process-global, render-thread-only baked-SDF cache, keyed by the bake fingerprint
// (decimated spheres + BVH + bevel + grid). Replaces the old component-scoped cache so a
// baked volume survives PIE world duplication: the PIE world's proxy computes the same
// fingerprint as the editor world's and adopts its volume instead of re-baking, and a
// second PIE session reuses the first one's. Identical assets dedup for free. Never evicts
// (one ~7 MB volume per distinct fingerprint seen — bounded by distinct asset/param sets),
// and lives until editor restart. All access is on the render thread (the lookup in
// CreateRenderThreadResources below + the commit in ClearNeedsSDFBake_RT), so no lock.
static TMap<uint64, FReactiveSplatSDFBakeCache> GSplatRHIGlobalSDFBakeCache;

namespace ReactiveSplat
{
    void DropSDFBakeCache()
    {
        // The cache is render-thread-owned (see comment above); clear it there. Callers
        // pair this with a proxy recreate, whose render commands are enqueued later
        // (end-of-frame), so this Empty() lands first and the recreate then misses.
        ENQUEUE_RENDER_COMMAND(SplatRHIDropSDFBakeCache)(
            [](FRHICommandListImmediate&)
            {
                GSplatRHIGlobalSDFBakeCache.Empty();
            });
    }
}

void FReactiveSplatSceneProxy::CreateRenderThreadResources(FRHICommandListBase& RHICmdList)
{
    FPrimitiveSceneProxy::CreateRenderThreadResources(RHICmdList);

    // Seed the three role-split smoothness fields from their CVars × reference length
    // unconditionally. Static-asset mode will overwrite BevelSmoothness with a more
    // precise value (× ConvexHullSDF.BoundRadius after the hull is built) further
    // down in the bake setup; sim mode keeps these values as the source of truth.
    SetBevelSmoothnessFromCVarFraction_RT(GSplatRHISphereUnionBevelSmoothness.GetValueOnRenderThread());
    SetJointsSmoothnessFromCVarFraction_RT(GSplatRHIJointsSmoothness.GetValueOnRenderThread());
    SetProjectionBandWidthFromCVarFraction_RT(GSplatRHIProjectionBandWidth.GetValueOnRenderThread());

    // Surface-uniform spawn samples directly on the skeleton's capsule cylinders
    // (length-weighted), avoiding the cube-grid pile-up that previously funneled
    // ~10–20% of splats onto the trunk's bottom hemispherical cap. Skeleton snapshot
    // comes from the component at proxy-create time; subsequent skeleton edits
    // trigger MarkRenderStateDirty → proxy recreate → spawn redoes from new shape.
    const int32 NumSpawnEdges = SpawnSkeletonEdges.Num();
    TArray<float> EdgeLengths;
    EdgeLengths.Reserve(NumSpawnEdges);
    float TotalLength = 0.f;
    for (const FIntPoint& E : SpawnSkeletonEdges)
    {
        const bool bValid = SpawnSkeletonNodes.IsValidIndex(E.X) && SpawnSkeletonNodes.IsValidIndex(E.Y);
        const float L = bValid ? (SpawnSkeletonNodes[E.Y] - SpawnSkeletonNodes[E.X]).Size() : 0.f;
        EdgeLengths.Add(L);
        TotalLength += L;
    }
    const float CapR = SimParams.BumpRadius;

    auto WangHash = [](uint32 H) -> uint32 {
        H = (H ^ 61u) ^ (H >> 16);
        H *= 9u;
        H = H ^ (H >> 4);
        H *= 0x27d4eb2du;
        H = H ^ (H >> 15);
        return H;
    };

    // Pad to float4 — D3D12 typed-buffer SRVs need 16-byte stride; R32G32B32F is unsupported.
    // Phase 4.4.2 reserve pool: first NumInitialActive slots are spawned on the
    // skeleton surface as before; slots [NumInitialActive, NumSplats) are spawned
    // at far-away "dormant" positions outside WorldExtent so the OOB reset in
    // RepulsionCS reverts them to MyPosition each frame, effectively keeping
    // them static and inert until they're activated by growth events.
    TArray<FVector4f> Positions;
    Positions.Reserve(NumSplats);
    const float DormantOffset = WorldExtent * 4.0f;  // way outside grid; OOB reset will pin them

    // PLY-import diversion (billboard fallback): fill from asset, cap at NumSplats, pad rest
    // with opacity-0 dormants. Asset arrays already in component-local coords.
    if (bStaticAssetMode)
    {
        const int32 StaticCount = FMath::Min(StaticAssetPositions.Num(), NumSplats);
        for (int32 i = 0; i < StaticCount; ++i)
        {
            const FVector3f& P = StaticAssetPositions[i];
            Positions.Add(FVector4f(P.X, P.Y, P.Z, StaticAssetColors[i].A));
        }
        for (int32 i = StaticCount; i < NumSplats; ++i)
        {
            // .w = 0 makes Visible step in the VF cull these splats.
            Positions.Add(FVector4f(DormantOffset, 0, 0, 0));
        }
    }
    else
    {
    for (int32 i = 0; i < NumSplats; ++i)
    {
        if (i >= NumInitialActiveAtSpawn)
        {
            // Dormant reserve slot: park at a unique far-away position. Spread by
            // index along +X so reserves don't pile up on the same boundary cell
            // and create interaction artifacts at the spatial-hash boundary.
            const float SpreadStep = SimParams.RepulsionRadiusMax * 4.0f;
            Positions.Add(FVector4f(DormantOffset + (i - NumInitialActiveAtSpawn) * SpreadStep, 0, 0, 1));
            continue;
        }

        // Three independent Wang-hash draws per splat (deterministic, no RT RNG state).
        const uint32 H0 = WangHash((uint32)i);
        const uint32 H1 = WangHash((uint32)i ^ 0x12345u);
        const uint32 H2 = WangHash((uint32)i ^ 0x67890u);
        const float U0 = (float)(H0 & 0xFFFFFFu) / (float)0x1000000u;
        const float U1 = (float)(H1 & 0xFFFFFFu) / (float)0x1000000u;
        const float U2 = (float)(H2 & 0xFFFFFFu) / (float)0x1000000u;

        // Pick edge by length weight. Fallback to origin if skeleton is empty.
        if (NumSpawnEdges == 0 || TotalLength <= 0.f)
        {
            Positions.Add(FVector4f(0, 0, 0, 1));
            continue;
        }
        const float P = U0 * TotalLength;
        int32 EdgeIdx = 0;
        float Cum = EdgeLengths[0];
        while (EdgeIdx + 1 < NumSpawnEdges && P > Cum)
        {
            ++EdgeIdx;
            Cum += EdgeLengths[EdgeIdx];
        }
        const FIntPoint& EI = SpawnSkeletonEdges[EdgeIdx];
        const FVector3f& A = SpawnSkeletonNodes[EI.X];
        const FVector3f& B = SpawnSkeletonNodes[EI.Y];
        const FVector3f Axis  = B - A;
        const FVector3f AxisN = Axis.GetSafeNormal();
        // Stable perpendicular frame: matches the VF's UpRef-flip convention so
        // tangent-basis transitions later don't surprise the σ pipeline.
        const FVector3f UpRef = (FMath::Abs(AxisN.Z) < 0.99f) ? FVector3f(0, 0, 1) : FVector3f(1, 0, 0);
        const FVector3f T_per = FVector3f::CrossProduct(UpRef, AxisN).GetSafeNormal();
        const FVector3f B_per = FVector3f::CrossProduct(AxisN, T_per);

        const FVector3f CenterOnAxis = A + Axis * U1;
        const float     Theta        = U2 * 2.0f * PI;
        const FVector3f SurfaceOffset = (FMath::Cos(Theta) * T_per + FMath::Sin(Theta) * B_per) * CapR;
        const FVector3f P3 = CenterOnAxis + SurfaceOffset;

        Positions.Add(FVector4f(P3.X, P3.Y, P3.Z, 1.0f));
    }
    }

    const uint32 Bytes = Positions.Num() * sizeof(FVector4f);
    // Buffer is per-frame UAV-written by FSplatUpdateCS and read as a typed SRV by
    // the vertex factory. VertexBuffer flag retains parity with legacy CreateVertexBuffer.
    const FRHIBufferCreateDesc PositionsDesc =
        FRHIBufferCreateDesc::Create(TEXT("SplatPositions"), Bytes, sizeof(FVector4f),
            EBufferUsageFlags::VertexBuffer | EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
        .SetInitActionInitializer()
        .DetermineInitialState();
    FRHIBufferInitializer PositionsInit = RHICmdList.CreateBufferInitializer(PositionsDesc);
    PositionsInit.WriteData(Positions.GetData(), Bytes);
    PositionsBuffer = PositionsInit.Finalize();

    PositionsSRV = RHICmdList.CreateShaderResourceView(PositionsBuffer,
        FRHIViewDesc::CreateBufferSRV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_A32B32G32R32F));
    PositionsUAV = RHICmdList.CreateUnorderedAccessView(PositionsBuffer,
        FRHIViewDesc::CreateBufferUAV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_A32B32G32R32F));

    // Velocity buffer — zero-init. Repulsion writes velocity each frame from
    // tangent-projected force; no initial bias needed (was orbit pattern in step 3).
    TArray<FVector4f> Velocities;
    Velocities.SetNumZeroed(NumSplats);
    const uint32 VBytes = NumSplats * sizeof(FVector4f);
    const FRHIBufferCreateDesc VelocitiesDesc =
        FRHIBufferCreateDesc::Create(TEXT("SplatVelocities"), VBytes, sizeof(FVector4f),
            EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
        .SetInitActionInitializer()
        .DetermineInitialState();
    FRHIBufferInitializer VelocitiesInit = RHICmdList.CreateBufferInitializer(VelocitiesDesc);
    VelocitiesInit.WriteData(Velocities.GetData(), VBytes);
    VelocitiesBuffer = VelocitiesInit.Finalize();

    VelocitiesSRV = RHICmdList.CreateShaderResourceView(VelocitiesBuffer,
        FRHIViewDesc::CreateBufferSRV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_A32B32G32R32F));
    VelocitiesUAV = RHICmdList.CreateUnorderedAccessView(VelocitiesBuffer,
        FRHIViewDesc::CreateBufferUAV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_A32B32G32R32F));

    // SurfaceNormals — per-particle SDF gradient at projected position, written by
    // RepulsionCS. Single buffer (not ping-ponged) — VF reads when OrientToSurface is on.
    TArray<FVector4f> SurfaceNormalsInit;
    SurfaceNormalsInit.SetNumZeroed(NumSplats);
    if (bStaticAssetMode)
    {
        // PLY splat → 2DGS disc. For each 3D Gaussian, the smallest scale dim is
        // treated as the disc's normal direction; the two larger become σx, σy.
        // (2DGS files have scale_2 = 0 by the parser, so the smallest-pick collapses
        // to axis-2 = local +Z, matching the 2DGS convention.)
        const int32 StaticCount = FMath::Min(StaticAssetRotations.Num(), NumSplats);
        for (int32 i = 0; i < StaticCount; ++i)
        {
            const FVector3f& S = StaticAssetScales[i];
            // For 2DGS (S.Z == 0), force axis-2 as normal; otherwise pick smallest.
            int32 NormalAxis = 2;
            if (S.Z > 0.f)
            {
                if (S.X <= S.Y && S.X <= S.Z) NormalAxis = 0;
                else if (S.Y <= S.X && S.Y <= S.Z) NormalAxis = 1;
                else NormalAxis = 2;
            }
            const FVector3f LocalAxis = (NormalAxis == 0) ? FVector3f(1, 0, 0)
                                      : (NormalAxis == 1) ? FVector3f(0, 1, 0)
                                      :                     FVector3f(0, 0, 1);
            const FQuat4f& Q = StaticAssetRotations[i];
            const FVector3f N = Q.RotateVector(LocalAxis);
            SurfaceNormalsInit[i] = FVector4f(N.X, N.Y, N.Z, 0);
        }
    }
    const uint32 SNBytes = NumSplats * sizeof(FVector4f);
    const FRHIBufferCreateDesc SurfaceNormalsDesc =
        FRHIBufferCreateDesc::Create(TEXT("SplatSurfaceNormals"), SNBytes, sizeof(FVector4f),
            EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
        .SetInitActionInitializer()
        .DetermineInitialState();
    FRHIBufferInitializer SurfaceNormalsBufferInit = RHICmdList.CreateBufferInitializer(SurfaceNormalsDesc);
    SurfaceNormalsBufferInit.WriteData(SurfaceNormalsInit.GetData(), SNBytes);
    SurfaceNormalsBuffer = SurfaceNormalsBufferInit.Finalize();

    SurfaceNormalsSRV = RHICmdList.CreateShaderResourceView(SurfaceNormalsBuffer,
        FRHIViewDesc::CreateBufferSRV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_A32B32G32R32F));
    SurfaceNormalsUAV = RHICmdList.CreateUnorderedAccessView(SurfaceNormalsBuffer,
        FRHIViewDesc::CreateBufferUAV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_A32B32G32R32F));

    // NeighborCountRender — render-side mirror of NSmoothed, parallel write from
    // Repulsion. Avoids per-frame VF uniform rebind across the NC[2] ping-pong.
    // Seeded to TargetNeighborCount so first frame's color is mid-ramp, not (0,0,1)
    // for every splat.
    TArray<float> NCRInit;
    NCRInit.Init(SimParams.TargetNeighborCount, NumSplats);
    const uint32 NCRBytes = NumSplats * sizeof(float);
    const FRHIBufferCreateDesc NCRDesc =
        FRHIBufferCreateDesc::Create(TEXT("SplatNeighborCountRender"), NCRBytes, sizeof(float),
            EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
        .SetInitActionInitializer()
        .DetermineInitialState();
    FRHIBufferInitializer NCRBuf = RHICmdList.CreateBufferInitializer(NCRDesc);
    NCRBuf.WriteData(NCRInit.GetData(), NCRBytes);
    NeighborCountRenderBuffer = NCRBuf.Finalize();
    NeighborCountRenderSRV = RHICmdList.CreateShaderResourceView(NeighborCountRenderBuffer,
        FRHIViewDesc::CreateBufferSRV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_R32_FLOAT));
    NeighborCountRenderUAV = RHICmdList.CreateUnorderedAccessView(NeighborCountRenderBuffer,
        FRHIViewDesc::CreateBufferUAV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_R32_FLOAT));

    // CustomData — 8 floats per particle, written by Repulsion. Read by VF as
    // nointerpolation interpolants → material Custom HLSL node. Stride locked
    // by NumCustomDataFloats; channel layout documented in proxy header.
    //
    // Static-asset mode repurposes the [0..3] slots that sim uses for state viz
    // (NeighborCount/Activator/R/Age) to carry PLY SH-derived (R, G, B, opacity);
    // the VF's StaticAssetMode flag tells it to read ParticleData0 as RGBA.
    TArray<float> CustomDataInit;
    CustomDataInit.SetNumZeroed(NumSplats * NumCustomDataFloats);
    if (bStaticAssetMode)
    {
        const int32 StaticCount = FMath::Min(StaticAssetColors.Num(), NumSplats);
        for (int32 i = 0; i < StaticCount; ++i)
        {
            const FLinearColor& C = StaticAssetColors[i];
            const FVector3f& S = StaticAssetScales[i];
            const int32 Base = i * NumCustomDataFloats;
            // Premultiply RGB by alpha so the material can write VertexColor.rgb
            // straight into Emissive without an extra ×Opacity multiply step.
            // AlphaComposite blend mode expects premultiplied source.
            // SH color: store raw f_dc coefficients in [0..2] and opacity in [3]. The
            // projection compute pass evaluates SH (DC + rest bands) per frame
            // per view direction and writes the final premultiplied gamma-
            // corrected color into ColorEvaluated; VF reads that for VertexColor.
            CustomDataInit[Base + 0] = C.R;
            CustomDataInit[Base + 1] = C.G;
            CustomDataInit[Base + 2] = C.B;
            CustomDataInit[Base + 3] = C.A;
            // Pick the two LARGEST scale dims as σx/σy (the disc plane axes); the
            // smallest goes to the normal direction (handled above). For 2DGS
            // (S.Z == 0), this naturally collapses to (S.X, S.Y).
            float Sx = S.X, Sy = S.Y;
            if (S.Z > 0.f)
            {
                // 3DGS path: find the two largest of (S.X, S.Y, S.Z).
                if (S.X <= S.Y && S.X <= S.Z)       { Sx = S.Y; Sy = S.Z; }
                else if (S.Y <= S.X && S.Y <= S.Z)  { Sx = S.X; Sy = S.Z; }
                else                                 { Sx = S.X; Sy = S.Y; }
            }
            CustomDataInit[Base + 4] = Sx;   // σx (largest in-plane)
            CustomDataInit[Base + 5] = Sy;   // σy (second-largest in-plane)
            CustomDataInit[Base + 6] = 0.f;  // θ — projection pass replaces this with proper screen-space rotation
            CustomDataInit[Base + 7] = 0.f;
        }
    }
    const uint32 CDBytes = CustomDataInit.Num() * sizeof(float);
    const FRHIBufferCreateDesc CustomDataDesc =
        FRHIBufferCreateDesc::Create(TEXT("SplatCustomData"), CDBytes, sizeof(float),
            EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
        .SetInitActionInitializer()
        .DetermineInitialState();
    FRHIBufferInitializer CDBuf = RHICmdList.CreateBufferInitializer(CustomDataDesc);
    CDBuf.WriteData(CustomDataInit.GetData(), CDBytes);
    CustomDataBuffer = CDBuf.Finalize();
    CustomDataSRV = RHICmdList.CreateShaderResourceView(CustomDataBuffer,
        FRHIViewDesc::CreateBufferSRV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_R32_FLOAT));
    CustomDataUAV = RHICmdList.CreateUnorderedAccessView(CustomDataBuffer,
        FRHIViewDesc::CreateBufferUAV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_R32_FLOAT));

    // Gaussian raster pipeline buffers. ProjectedData + VisibleIndices are
    // always allocated (the VF's uniform buffer rejects null SRV slots even when
    // the static-pipeline branch is dormant). The rest are static-only.
    // Always-allocated minimal pair so sim-mode proxies satisfy VF UB validation.
    {
        // 9 floats per splat — see SplatProjectCS.usf. The 9th element is view-space σ_z
        // used by the raster shader's soft scene-depth gate (CDF-erf occlusion).
        const uint32 ProjBytes = NumSplats * 9 * sizeof(float);
        const FRHIBufferCreateDesc ProjDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatProjectedData"), ProjBytes, sizeof(float),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionZeroData()
            .DetermineInitialState();
        ProjectedDataBuffer = RHICmdList.CreateBuffer(ProjDesc);
        ProjectedDataSRV = RHICmdList.CreateShaderResourceView(ProjectedDataBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
        ProjectedDataUAV = RHICmdList.CreateUnorderedAccessView(ProjectedDataBuffer,
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));

        // Bitonic sort works over power-of-2 range. Allocate VisibleIndices to
        // PaddedCount (next pow2 ≥ NumSplats); slots [NumSplats, PaddedCount)
        // get init'd to 0 (any value, never drawn since draw cap = NumSplats).
        uint32 PaddedCount = 1;
        while ((int32)PaddedCount < NumSplats) PaddedCount <<= 1;
        const uint32 VIBytes = PaddedCount * sizeof(uint32);
        const FRHIBufferCreateDesc VIDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatVisibleIndices"), VIBytes, sizeof(uint32),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionZeroData()
            .DetermineInitialState();
        VisibleIndicesBuffer = RHICmdList.CreateBuffer(VIDesc);
        VisibleIndicesSRV = RHICmdList.CreateShaderResourceView(VisibleIndicesBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_UINT));
        VisibleIndicesUAV = RHICmdList.CreateUnorderedAccessView(VisibleIndicesBuffer,
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_UINT));

        // SH color: ColorEvaluated buffer — always allocated so sim-mode proxies have
        // a non-null SRV for the VF uniform buffer (which always binds it).
        // 3 floats per splat = NumSplats × 12 bytes. Compute writes per-frame.
        const uint32 CEBytes = NumSplats * 3 * sizeof(float);
        const FRHIBufferCreateDesc CEDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatColorEvaluated"), CEBytes, sizeof(float),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionZeroData()
            .DetermineInitialState();
        ColorEvaluatedBuffer = RHICmdList.CreateBuffer(CEDesc);
        ColorEvaluatedSRV = RHICmdList.CreateShaderResourceView(ColorEvaluatedBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
        ColorEvaluatedUAV = RHICmdList.CreateUnorderedAccessView(ColorEvaluatedBuffer,
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));

        // SplatGrowth/FadeConform — per-splat fade classifier flag (uint 0/1),
        // computed on the game thread in the ctor (static-asset mode). Always
        // allocated (zero in sim mode / when unclassified) so the RepulsionCS +
        // NeighborGridBin bindings have a non-null typed SRV for every proxy.
        // Step (b) reads it to branch fade-in-place vs conform; Step (c) gates binning.
        {
            const int32 FadeCount = FMath::Min(StaticAssetFadeFlags.Num(), NumSplats);
            TArray<uint32> FadeInit;
            FadeInit.SetNumZeroed(NumSplats);
            for (int32 i = 0; i < FadeCount; ++i) { FadeInit[i] = StaticAssetFadeFlags[i]; }
            const uint32 FadeBytes = NumSplats * sizeof(uint32);
            const FRHIBufferCreateDesc FadeDesc =
                FRHIBufferCreateDesc::Create(TEXT("SplatFadeFlags"), FadeBytes, sizeof(uint32),
                    EBufferUsageFlags::ShaderResource)
                .SetInitActionInitializer()
                .DetermineInitialState();
            FRHIBufferInitializer FadeBuf = RHICmdList.CreateBufferInitializer(FadeDesc);
            FadeBuf.WriteData(FadeInit.GetData(), FadeBytes);
            FadeFlagsBuffer = FadeBuf.Finalize();
            FadeFlagsSRV = RHICmdList.CreateShaderResourceView(FadeFlagsBuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_R32_UINT));
        }

        // SplatGrowth/FadeConform FadeConform: Gated Projection — frozen original PLY positions, the lerp
        // anchor for Gated Falloff Projection. Always allocated (zero in sim mode,
        // where the shader branch is gated off by bStaticAssetMode) so RepulsionCS has
        // a non-null float4 SRV for every proxy. xyz = StaticAssetPositions in sim-local
        // space (matching the bake / the Positions-buffer init at spawn); w unused.
        {
            const int32 OPosCount = bStaticAssetMode ? FMath::Min(StaticAssetPositions.Num(), NumSplats) : 0;
            TArray<FVector4f> OPosInit;
            OPosInit.SetNumZeroed(NumSplats);
            for (int32 i = 0; i < OPosCount; ++i)
            {
                const FVector3f& P = StaticAssetPositions[i];
                OPosInit[i] = FVector4f(P.X, P.Y, P.Z, 0.0f);
            }
            const uint32 OPosBytes = NumSplats * sizeof(FVector4f);
            const FRHIBufferCreateDesc OPosDesc =
                FRHIBufferCreateDesc::Create(TEXT("SplatOriginalPositions"), OPosBytes, sizeof(FVector4f),
                    EBufferUsageFlags::ShaderResource)
                .SetInitActionInitializer()
                .DetermineInitialState();
            FRHIBufferInitializer OPosBuf = RHICmdList.CreateBufferInitializer(OPosDesc);
            OPosBuf.WriteData(OPosInit.GetData(), OPosBytes);
            OriginalPositionsBuffer = OPosBuf.Finalize();
            OriginalPositionsSRV = RHICmdList.CreateShaderResourceView(OriginalPositionsBuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_A32B32G32R32F));
        }

        // SplatGrowth/FadeConform — per-splat Engagement weight in [0,1]. Always
        // allocated (sim mode and procedural proxies just keep it at 1.0 = full
        // participation, so RepulsionCS's falloff-gated code reduces to today's
        // full-strength Lomas). Written by SplatComputeEngagementCS on the union
        // path; read by RepulsionCS when r.SplatRHI.FalloffGatedRepulsion is on.
        // Init to 1.0 so a never-dispatched pre-pass yields no-op behavior.
        {
            TArray<float> EngagementInit;
            EngagementInit.Init(1.0f, NumSplats);
            const uint32 EngBytes = NumSplats * sizeof(float);
            const FRHIBufferCreateDesc EngDesc =
                FRHIBufferCreateDesc::Create(TEXT("SplatEngagement"), EngBytes, sizeof(float),
                    EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
                .SetInitActionInitializer()
                .DetermineInitialState();
            FRHIBufferInitializer EngBuf = RHICmdList.CreateBufferInitializer(EngDesc);
            EngBuf.WriteData(EngagementInit.GetData(), EngBytes);
            EngagementBuffer = EngBuf.Finalize();
            EngagementSRV = RHICmdList.CreateShaderResourceView(EngagementBuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_R32_FLOAT));
            EngagementUAV = RHICmdList.CreateUnorderedAccessView(EngagementBuffer,
                FRHIViewDesc::CreateBufferUAV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_R32_FLOAT));
        }
    }

    if (bStaticAssetMode)
    {
        const int32 StaticCount = FMath::Min(StaticAssetRotations.Num(), NumSplats);

        // Rotations: float4 quat per splat (x, y, z, w) — pad rest to identity quat.
        TArray<FVector4f> RotationsInit;
        RotationsInit.SetNumUninitialized(NumSplats);
        for (int32 i = 0; i < StaticCount; ++i)
        {
            const FQuat4f& Q = StaticAssetRotations[i];
            RotationsInit[i] = FVector4f(Q.X, Q.Y, Q.Z, Q.W);
        }
        for (int32 i = StaticCount; i < NumSplats; ++i)
        {
            RotationsInit[i] = FVector4f(0.f, 0.f, 0.f, 1.f);  // identity
        }
        const uint32 RotBytes = NumSplats * sizeof(FVector4f);
        // Activation (ActivateReserves_RT) CPU-LockBuffers into the reserve range
        // every activation tick to write per-splat tangent-aligned rotations.
        // UnorderedAccess flag matches the pattern PositionsBuffer uses to permit
        // render-thread CPU writes via LockBuffer.
        const FRHIBufferCreateDesc RotDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatRotations"), RotBytes, sizeof(FVector4f),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer RotBuf = RHICmdList.CreateBufferInitializer(RotDesc);
        RotBuf.WriteData(RotationsInit.GetData(), RotBytes);
        RotationsBuffer = RotBuf.Finalize();
        RotationsSRV = RHICmdList.CreateShaderResourceView(RotationsBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));

        // SH color: SH degree 1+2+3 coefficients per splat (45 floats each). Static
        // input — uploaded once at CreateRTR. Empty if PLY had no f_rest_* props
        // (parser bHasFullSH check); leave SRV null and HasSHRest false.
        if (StaticAssetSHRest.Num() == StaticCount * 45)
        {
            bHasSHRest = true;
            const uint32 SHBytes = StaticCount * 45 * sizeof(float);
            const FRHIBufferCreateDesc SHDesc =
                FRHIBufferCreateDesc::Create(TEXT("SplatSHRest"), SHBytes, sizeof(float),
                    EBufferUsageFlags::ShaderResource)
                .SetInitActionInitializer()
                .DetermineInitialState();
            FRHIBufferInitializer SHBuf = RHICmdList.CreateBufferInitializer(SHDesc);
            SHBuf.WriteData(StaticAssetSHRest.GetData(), SHBytes);
            SHRestCoefsBuffer = SHBuf.Finalize();
            SHRestCoefsSRV = RHICmdList.CreateShaderResourceView(SHRestCoefsBuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_R32_FLOAT));
        }


        // Scales: float4(σx, σy, σz, _) per splat. Pad with zeros for unused.
        TArray<FVector4f> ScalesInit;
        ScalesInit.SetNumZeroed(NumSplats);
        for (int32 i = 0; i < StaticCount; ++i)
        {
            const FVector3f& S = StaticAssetScales[i];
            ScalesInit[i] = FVector4f(S.X, S.Y, S.Z, 0.f);
        }
        const uint32 ScaleBytes = NumSplats * sizeof(FVector4f);
        // Same CPU-LockBuffer pattern as RotationsBuffer — ActivateReserves_RT writes
        // per-splat anisotropic scale at activation time. UnorderedAccess flag enables
        // the render-thread Lock/Unlock path.
        const FRHIBufferCreateDesc ScaleDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatScales"), ScaleBytes, sizeof(FVector4f),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer ScaleBuf = RHICmdList.CreateBufferInitializer(ScaleDesc);
        ScaleBuf.WriteData(ScalesInit.GetData(), ScaleBytes);
        ScalesBuffer = ScaleBuf.Finalize();
        ScalesSRV = RHICmdList.CreateShaderResourceView(ScalesBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));

        // SplatGrowth/FadeConform FadeConform: Branch Coverage — Branch Coverage appearance pass.
        // Per-branch-splat inherited DC color (one float4 per reserve slot, addressed
        // by (idx - NumInitialActiveAtSpawn)). Allocated only when there's a reserve;
        // RepulsionCS reads via the SRV when BranchColorMode != 0, BranchInheritColorCS
        // populates it as splats activate. Init to zero — any reads before the first
        // BranchInheritColorCS dispatch decode to neutral grey (Kerbl 0.5 + SH_C0*0 = 0.5).
        const int32 ReserveCount = NumSplats - NumInitialActiveAtSpawn;
        if (ReserveCount > 0)
        {
            TArray<FVector4f> InheritInit;
            InheritInit.SetNumZeroed(ReserveCount);
            const uint32 InheritBytes = ReserveCount * sizeof(FVector4f);
            const FRHIBufferCreateDesc InheritDesc =
                FRHIBufferCreateDesc::Create(TEXT("SplatBranchInheritedColor"), InheritBytes, sizeof(FVector4f),
                    EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
                .SetInitActionInitializer()
                .DetermineInitialState();
            FRHIBufferInitializer InheritBuf = RHICmdList.CreateBufferInitializer(InheritDesc);
            InheritBuf.WriteData(InheritInit.GetData(), InheritBytes);
            BranchInheritedColorBuffer = InheritBuf.Finalize();
            BranchInheritedColorSRV = RHICmdList.CreateShaderResourceView(BranchInheritedColorBuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_A32B32G32R32F));
            BranchInheritedColorUAV = RHICmdList.CreateUnorderedAccessView(BranchInheritedColorBuffer,
                FRHIViewDesc::CreateBufferUAV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_A32B32G32R32F));
        }

        // ProjectedData + VisibleIndices already allocated unconditionally above.

        // DepthKeys: uint per slot, parallel with VisibleIndices. Allocated to
        // PaddedCount; slots [NumSplats, PaddedCount) init'd with sentinel
        // (0xFFFFFFFF) so they sort to the end and never invade visible range.
        uint32 PaddedCountDK = 1;
        while ((int32)PaddedCountDK < NumSplats) PaddedCountDK <<= 1;
        TArray<uint32> DKInit;
        DKInit.SetNumUninitialized((int32)PaddedCountDK);
        for (uint32 i = 0; i < PaddedCountDK; ++i)
        {
            DKInit[i] = 0xFFFFFFFFu;  // sentinel; cull overwrites slots [0, NumSplats) each frame
        }
        const uint32 DKBytes = PaddedCountDK * sizeof(uint32);
        const FRHIBufferCreateDesc DKDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatDepthKeys"), DKBytes, sizeof(uint32),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer DKBuf = RHICmdList.CreateBufferInitializer(DKDesc);
        DKBuf.WriteData(DKInit.GetData(), DKBytes);
        DepthKeysBuffer = DKBuf.Finalize();
        DepthKeysSRV = RHICmdList.CreateShaderResourceView(DepthKeysBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_UINT));
        DepthKeysUAV = RHICmdList.CreateUnorderedAccessView(DepthKeysBuffer,
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_UINT));

        // VisibleCount: single uint atomic. Structured (not typed) so
        // InterlockedAdd works across DX11/DX12/Vulkan/Metal SM5 paths —
        // matches the existing CellCounts pattern. Cleared per frame.
        const FRHIBufferCreateDesc VCDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatVisibleCount"), sizeof(uint32), sizeof(uint32),
                EBufferUsageFlags::StructuredBuffer | EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionZeroData()
            .DetermineInitialState();
        VisibleCountBuffer = RHICmdList.CreateBuffer(VCDesc);
        VisibleCountSRV = RHICmdList.CreateShaderResourceView(VisibleCountBuffer,
            FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Structured));
        VisibleCountUAV = RHICmdList.CreateUnorderedAccessView(VisibleCountBuffer,
            FRHIViewDesc::CreateBufferUAV().SetType(FRHIViewDesc::EBufferType::Structured));

        // IndirectArgs: 5 uints for DrawIndexedIndirect.
        // [0]=IndexCountPerInstance (6 = 2 tris), [1]=InstanceCount (= VisibleCount),
        // [2]=StartIndex, [3]=BaseVertex, [4]=StartInstance — all 0 except [0], [1].
        TArray<uint32> IAInit = { 6, 0, 0, 0, 0 };
        const uint32 IABytes = IAInit.Num() * sizeof(uint32);
        const FRHIBufferCreateDesc IADesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatIndirectArgs"), IABytes, sizeof(uint32),
                EBufferUsageFlags::DrawIndirect | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer IABuf = RHICmdList.CreateBufferInitializer(IADesc);
        IABuf.WriteData(IAInit.GetData(), IABytes);
        IndirectArgsBuffer = IABuf.Finalize();
        IndirectArgsUAV = RHICmdList.CreateUnorderedAccessView(IndirectArgsBuffer,
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_UINT));
    }

    // NeighborGrid3D buffers. Structured (not typed) because CellCounts gets
    // InterlockedAdd atomics — UE's typed-buffer atomic support is RHI-dependent;
    // structured is consistent across DX11/DX12/Vulkan/Metal SM5 paths.
    const int32 TotalCells = NumCells.X * NumCells.Y * NumCells.Z;
    const uint32 CountsBytes = TotalCells * sizeof(int32);
    const FRHIBufferCreateDesc CellCountsDesc =
        FRHIBufferCreateDesc::Create(TEXT("SplatCellCounts"), CountsBytes, sizeof(int32),
            EBufferUsageFlags::StructuredBuffer | EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
        .SetInitActionZeroData()
        .DetermineInitialState();
    CellCountsBuffer = RHICmdList.CreateBuffer(CellCountsDesc);
    CellCountsSRV = RHICmdList.CreateShaderResourceView(CellCountsBuffer,
        FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Structured));
    CellCountsUAV = RHICmdList.CreateUnorderedAccessView(CellCountsBuffer,
        FRHIViewDesc::CreateBufferUAV().SetType(FRHIViewDesc::EBufferType::Structured));

    const uint32 SlotsBytes = TotalCells * MaxNeighborsPerCell * sizeof(int32);
    const FRHIBufferCreateDesc CellSlotsDesc =
        FRHIBufferCreateDesc::Create(TEXT("SplatCellSlots"), SlotsBytes, sizeof(int32),
            EBufferUsageFlags::StructuredBuffer | EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
        .SetInitActionZeroData()
        .DetermineInitialState();
    CellSlotsBuffer = RHICmdList.CreateBuffer(CellSlotsDesc);
    CellSlotsSRV = RHICmdList.CreateShaderResourceView(CellSlotsBuffer,
        FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Structured));
    CellSlotsUAV = RHICmdList.CreateUnorderedAccessView(CellSlotsBuffer,
        FRHIViewDesc::CreateBufferUAV().SetType(FRHIViewDesc::EBufferType::Structured));

    // DropCounter (Phase 4.4.1) — single-element uint UAV. Bin shader
    // InterlockedAdds when a particle overflows MaxNeighborsPerCell; CPU
    // async-reads back each frame and logs when non-zero. The buffer must be
    // typed (not structured) because ClearUAVUint takes a typed UAV.
    const FRHIBufferCreateDesc DropCounterDesc =
        FRHIBufferCreateDesc::Create(TEXT("SplatDropCounter"), sizeof(uint32), sizeof(uint32),
            EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess | EBufferUsageFlags::SourceCopy)
        .SetInitActionZeroData()
        .DetermineInitialState();
    DropCounterBuffer = RHICmdList.CreateBuffer(DropCounterDesc);
    DropCounterUAV = RHICmdList.CreateUnorderedAccessView(DropCounterBuffer,
        FRHIViewDesc::CreateBufferUAV()
            .SetType(FRHIViewDesc::EBufferType::Typed)
            .SetFormat(PF_R32_UINT));
    DropReadback = MakeUnique<FRHIGPUBufferReadback>(TEXT("SplatRHI_DropReadback"));
    bDropReadbackPending = false;

    // Activator + Inhibitor ping-pong buffers for Gray-Scott RD. Typed float
    // (PF_R32_FLOAT), single value per particle. Both buffers in each pair seeded
    // identically so the first-frame read returns valid state regardless of
    // RDReadIndex parity. Activator = 1 everywhere; Inhibitor seeded sparse via
    // Wang-hash on particle index (deterministic, no RNG state on RT).
    const float SeedProb = SimParams.InhibitorSeedProbability;
    TArray<float> ActivatorInit;
    TArray<float> InhibitorInit;
    ActivatorInit.SetNumZeroed(NumSplats);
    InhibitorInit.SetNumZeroed(NumSplats);
    for (int32 i = 0; i < NumSplats; ++i)
    {
        // Wang hash for deterministic [0,1] per index.
        uint32 H = (uint32)i;
        H = (H ^ 61u) ^ (H >> 16);
        H *= 9u;
        H = H ^ (H >> 4);
        H *= 0x27d4eb2du;
        H = H ^ (H >> 15);
        const float U = (float)(H & 0x00FFFFFFu) / (float)0x01000000u;
        ActivatorInit[i] = 1.0f;
        InhibitorInit[i] = (U < SeedProb) ? 1.0f : 0.0f;
    }
    const uint32 ScalarBytes = NumSplats * sizeof(float);
    for (int32 PingPong = 0; PingPong < 2; ++PingPong)
    {
        const FString ActName = FString::Printf(TEXT("SplatActivator%d"), PingPong);
        const FRHIBufferCreateDesc ActDesc =
            FRHIBufferCreateDesc::Create(*ActName, ScalarBytes, sizeof(float),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer ActInit = RHICmdList.CreateBufferInitializer(ActDesc);
        ActInit.WriteData(ActivatorInit.GetData(), ScalarBytes);
        ActivatorBuffer[PingPong] = ActInit.Finalize();
        ActivatorSRV[PingPong] = RHICmdList.CreateShaderResourceView(ActivatorBuffer[PingPong],
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
        ActivatorUAV[PingPong] = RHICmdList.CreateUnorderedAccessView(ActivatorBuffer[PingPong],
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));

        const FString InhName = FString::Printf(TEXT("SplatInhibitor%d"), PingPong);
        const FRHIBufferCreateDesc InhDesc =
            FRHIBufferCreateDesc::Create(*InhName, ScalarBytes, sizeof(float),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer InhInit = RHICmdList.CreateBufferInitializer(InhDesc);
        InhInit.WriteData(InhibitorInit.GetData(), ScalarBytes);
        InhibitorBuffer[PingPong] = InhInit.Finalize();
        InhibitorSRV[PingPong] = RHICmdList.CreateShaderResourceView(InhibitorBuffer[PingPong],
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
        InhibitorUAV[PingPong] = RHICmdList.CreateUnorderedAccessView(InhibitorBuffer[PingPong],
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
    }

    // Repulsion adaptive-R + smoothed-NeighborCount ping-pong buffers.
    // Initial values per Niagara source: R = Base, N = TargetNeighborCount (the
    // latter prevents first-frame "no neighbors → grow to Max → R blowup" path
    // in the homeostasis update; see Repulsion.hlsl line 129-130).
    TArray<float> RRInit;
    TArray<float> NCInit;
    RRInit.Init(SimParams.RepulsionRadiusBase, NumSplats);
    NCInit.Init(SimParams.TargetNeighborCount, NumSplats);
    for (int32 PingPong = 0; PingPong < 2; ++PingPong)
    {
        const FString RRName = FString::Printf(TEXT("SplatRepulsionRadius%d"), PingPong);
        const FRHIBufferCreateDesc RRDesc =
            FRHIBufferCreateDesc::Create(*RRName, ScalarBytes, sizeof(float),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer RRBuf = RHICmdList.CreateBufferInitializer(RRDesc);
        RRBuf.WriteData(RRInit.GetData(), ScalarBytes);
        RepulsionRadiusBuffer[PingPong] = RRBuf.Finalize();
        RepulsionRadiusSRV[PingPong] = RHICmdList.CreateShaderResourceView(RepulsionRadiusBuffer[PingPong],
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
        RepulsionRadiusUAV[PingPong] = RHICmdList.CreateUnorderedAccessView(RepulsionRadiusBuffer[PingPong],
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));

        const FString NCName = FString::Printf(TEXT("SplatNeighborCount%d"), PingPong);
        const FRHIBufferCreateDesc NCDesc =
            FRHIBufferCreateDesc::Create(*NCName, ScalarBytes, sizeof(float),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer NCBuf = RHICmdList.CreateBufferInitializer(NCDesc);
        NCBuf.WriteData(NCInit.GetData(), ScalarBytes);
        NeighborCountBuffer[PingPong] = NCBuf.Finalize();
        NeighborCountSRV[PingPong] = RHICmdList.CreateShaderResourceView(NeighborCountBuffer[PingPong],
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
        NeighborCountUAV[PingPong] = RHICmdList.CreateUnorderedAccessView(NeighborCountBuffer[PingPong],
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
    }

    // Skeleton edge buffers — initial fill from the spawn-time skeleton snapshot so
    // first-frame compute reads a valid SDF even in editor mode (no tick required).
    // TickComponent updates these per-frame via Lock/Memcpy without re-allocating.
    {
        const int32 InitNumEdges = SpawnSkeletonEdges.Num();
        TArray<FVector4f> InitA;
        TArray<FVector4f> InitB;
        InitA.Reserve(InitNumEdges);
        InitB.Reserve(InitNumEdges);
        for (const FIntPoint& E : SpawnSkeletonEdges)
        {
            const bool bValid = SpawnSkeletonNodes.IsValidIndex(E.X) && SpawnSkeletonNodes.IsValidIndex(E.Y);
            if (!bValid) continue;
            const FVector3f& A = SpawnSkeletonNodes[E.X];
            const FVector3f& B = SpawnSkeletonNodes[E.Y];
            InitA.Add(FVector4f(A.X, A.Y, A.Z, 1.0f));  // ThicknessMultiplier=1 default
            InitB.Add(FVector4f(B.X, B.Y, B.Z, 0.0f));
        }
        // Static PLY assets must not inherit the constructor's default Y growth-skeleton —
        // at SDFSource==3 it pollutes the affector union with stray capsules. Force an empty
        // skeleton (NumEdges=0 → Skeleton_SDF returns +inf, drops out of the smin) so a
        // static affector berry reads as pure smin(Vol, Affector). Growth on a static asset
        // still reseeds a real skeleton via SetSkeleton_RT (reallocs over the dummy below).
        const int32 Count = GetStaticAssetMode() ? 0 : InitA.Num();
        if (Count > 0)
        {
            const uint32 SkelBytes = (uint32)Count * sizeof(FVector4f);
            auto MakeBuf = [&RHICmdList, SkelBytes](const TCHAR* Name, const void* Data) -> FBufferRHIRef {
                const FRHIBufferCreateDesc Desc =
                    FRHIBufferCreateDesc::Create(Name, SkelBytes, sizeof(FVector4f),
                        EBufferUsageFlags::ShaderResource | EBufferUsageFlags::Dynamic | EBufferUsageFlags::VertexBuffer)
                    .SetInitActionInitializer()
                    .DetermineInitialState();
                FRHIBufferInitializer Init = RHICmdList.CreateBufferInitializer(Desc);
                Init.WriteData(Data, SkelBytes);
                return Init.Finalize();
            };
            SkeletonEdgesABuffer = MakeBuf(TEXT("SplatSkeletonEdgesA"), InitA.GetData());
            SkeletonEdgesBBuffer = MakeBuf(TEXT("SplatSkeletonEdgesB"), InitB.GetData());
            SkeletonEdgesASRV = RHICmdList.CreateShaderResourceView(SkeletonEdgesABuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_A32B32G32R32F));
            SkeletonEdgesBSRV = RHICmdList.CreateShaderResourceView(SkeletonEdgesBBuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_A32B32G32R32F));
            NumEdges = (uint32)Count;
            SkeletonBufferCapacity = (uint32)Count;
            SkeletonDebugA = InitA;
            SkeletonDebugB = InitB;
        }
        else
        {
            // Empty skeleton (static asset, or no spawn edges): still allocate a valid
            // 1-element SRV. The view extension uses GetSkeletonEdgesASRV() as the universal
            // non-null fallback for the BVH / node-position / hull binds, so it must never be
            // null even with zero edges. NumEdges=0 keeps Skeleton_SDF on the +inf path.
            auto MakeDummySkelBuf = [&RHICmdList](const TCHAR* Name) -> FBufferRHIRef {
                const FRHIBufferCreateDesc Desc =
                    FRHIBufferCreateDesc::Create(Name, sizeof(FVector4f), sizeof(FVector4f),
                        EBufferUsageFlags::ShaderResource | EBufferUsageFlags::Dynamic | EBufferUsageFlags::VertexBuffer)
                    .SetInitActionZeroData()
                    .DetermineInitialState();
                return RHICmdList.CreateBuffer(Desc);
            };
            SkeletonEdgesABuffer = MakeDummySkelBuf(TEXT("SplatSkeletonEdgesADummy"));
            SkeletonEdgesBBuffer = MakeDummySkelBuf(TEXT("SplatSkeletonEdgesBDummy"));
            SkeletonEdgesASRV = RHICmdList.CreateShaderResourceView(SkeletonEdgesABuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_A32B32G32R32F));
            SkeletonEdgesBSRV = RHICmdList.CreateShaderResourceView(SkeletonEdgesBBuffer,
                FRHIViewDesc::CreateBufferSRV()
                    .SetType(FRHIViewDesc::EBufferType::Typed)
                    .SetFormat(PF_A32B32G32R32F));
            NumEdges = 0;
            SkeletonBufferCapacity = 1;
        }
    }

    // BVH placeholder allocation (Phase 4.4.2). The BVH itself is built and pushed
    // by TickComponent each frame, but the SRV must be bindable to RepulsionCS
    // from frame 1 — D3D12 asserts on null SRV in SetShaderParameters. Allocate
    // a single-node dummy here; NumBVHNodes stays 0 so SDF_AT falls through to
    // the linear path until TickComponent uploads a real tree.
    {
        const uint32 DummyBytes = 2 * sizeof(FVector4f);  // one node = two float4
        const FRHIBufferCreateDesc Desc =
            FRHIBufferCreateDesc::Create(TEXT("SplatBVHNodesDummy"), DummyBytes, sizeof(FVector4f),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::Dynamic | EBufferUsageFlags::VertexBuffer)
            .SetInitActionZeroData()
            .DetermineInitialState();
        BVHNodesBuffer = RHICmdList.CreateBuffer(Desc);
        BVHNodesSRV = RHICmdList.CreateShaderResourceView(BVHNodesBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));
        BVHBufferCapacity = 2;  // float4 slots
        NumBVHNodes = 0;        // signals SDF_AT to take the linear fallback
    }

    // SplatGrowth/SphereUnion Step (b.5) — dummy SDF-volume buffer so the
    // Buffer<float> SDFVolume slot always has a valid, correctly-typed SRV to bind
    // (D3D12 asserts on null, and a float4 fallback would be a format mismatch).
    // SDFVolumeDims stays 0 so SDF_AT never samples it until the bake replaces this.
    {
        const FRHIBufferCreateDesc Desc =
            FRHIBufferCreateDesc::Create(TEXT("SplatSDFVolumeDummy"), sizeof(float), sizeof(float),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::VertexBuffer)
            .SetInitActionZeroData()
            .DetermineInitialState();
        SDFVolumeBuffer = RHICmdList.CreateBuffer(Desc);
        SDFVolumeSRV = RHICmdList.CreateShaderResourceView(SDFVolumeBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_FLOAT));
        SDFVolumeDims = FIntVector::ZeroValue;
    }

    // Phase 4.4.4 — placeholder NodeDensity UAV so RepulsionCS can be dispatched
    // before the first SetNodePositions_RT call without binding a null UAV
    // (D3D12 asserts). Real buffer allocated in SetNodePositions_RT when first
    // skeleton push arrives. NumNodes stays 0 so the shader skips the loop.
    {
        const FRHIBufferCreateDesc Desc =
            FRHIBufferCreateDesc::Create(TEXT("SplatNodeDensityDummy"), sizeof(uint32), sizeof(uint32),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess | EBufferUsageFlags::SourceCopy)
            .SetInitActionZeroData()
            .DetermineInitialState();
        NodeDensityBuffer = RHICmdList.CreateBuffer(Desc);
        NodeDensityUAV = RHICmdList.CreateUnorderedAccessView(NodeDensityBuffer,
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_R32_UINT));
        NodeDensityCapacity = 1;
        NodeDensityReadback = MakeUnique<FRHIGPUBufferReadback>(TEXT("SplatRHI_NodeDensityReadback"));
        bNodeDensityReadbackPending = false;
    }

    // Covariance EMA state: (M_uu, M_uv, M_vv, _) per particle, zero-initialized.
    // First-frame read returns zero → MomentsObs path picks observed verbatim (no
    // legacy frame to blend with), so EMA bootstraps cleanly without an init pass.
    const uint32 MomentsBytes = NumSplats * sizeof(FVector4f);
    for (int32 PingPong = 0; PingPong < 2; ++PingPong)
    {
        const FString MomName = FString::Printf(TEXT("SplatMoments%d"), PingPong);
        const FRHIBufferCreateDesc MomDesc =
            FRHIBufferCreateDesc::Create(*MomName, MomentsBytes, sizeof(FVector4f),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess)
            .SetInitActionZeroData()
            .DetermineInitialState();
        MomentsBuffer[PingPong] = RHICmdList.CreateBuffer(MomDesc);
        MomentsSRV[PingPong] = RHICmdList.CreateShaderResourceView(MomentsBuffer[PingPong],
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));
        MomentsUAV[PingPong] = RHICmdList.CreateUnorderedAccessView(MomentsBuffer[PingPong],
            FRHIViewDesc::CreateBufferUAV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));
    }

    VertexFactory.InitResource(RHICmdList);
    // PLY-import diversion: stored quaternion is the splat's orientation, so the
    // VF must read SurfaceNormals for the disc plane (camera-facing would discard it).
    // Gaussian raster pipeline static mode also reads VisibleIndices + ProjectedData for sort/cull.
    const bool bEffectiveOrientToSurface = bStaticAssetMode ? true : bOrientToSurface;
    const bool bStaticPipelineMode = bStaticAssetMode && bUseGaussianRasterPipeline;
    VertexFactory.SetParameters(RHICmdList,
        PositionsSRV,
        SurfaceNormalsSRV,
        NeighborCountRenderSRV,
        CustomDataSRV,
        VisibleIndicesSRV.GetReference(),
        ProjectedDataSRV.GetReference(),
        ColorEvaluatedSRV.GetReference(),
        &GSplatQuadVB,
        SplatScale,
        SplatAlphaThreshold,
        bEffectiveOrientToSurface,
        bColorFromNeighborCount,
        bStaticAssetMode,
        bStaticPipelineMode,
        NumCustomDataFloats,
        NeighborTargetCountForColor,
        NeighborColorLow,
        NeighborColorHigh);

    ReactiveSplat::RegisterProxy_RenderThread(this);
    bAlive = true;  // registry now holds this proxy; cleared in dtor / DestroyRTR

#if RHI_RAYTRACING
    // H7-8 HWRT spike: bake one fat BLAS with all 10k splat quads pre-positioned.
    // H8 instrumentation: cache positions + use bAllowUpdate=true so the proxy
    // can refit per frame in GetDynamicRayTracingInstances.
    if (IsRayTracingEnabled())
    {
        CachedPositions = Positions;  // copy for per-frame refit use

        const int32 NumVerts = NumSplats * 4;
        const int32 NumIndices = NumSplats * 6;

        TArray<FVector3f> RTPositions;
        RTPositions.Reserve(NumVerts);
        TArray<uint32> RTIndices;
        RTIndices.Reserve(NumIndices);

        for (int32 i = 0; i < NumSplats; ++i)
        {
            const FVector4f& P = Positions[i];
            // Axis-aligned XY quad centered on splat position; matches main-pass billboard area.
            RTPositions.Add(FVector3f(P.X - RTSplatScale, P.Y - RTSplatScale, P.Z));
            RTPositions.Add(FVector3f(P.X + RTSplatScale, P.Y - RTSplatScale, P.Z));
            RTPositions.Add(FVector3f(P.X + RTSplatScale, P.Y + RTSplatScale, P.Z));
            RTPositions.Add(FVector3f(P.X - RTSplatScale, P.Y + RTSplatScale, P.Z));

            const uint32 Base = i * 4;
            RTIndices.Add(Base + 0); RTIndices.Add(Base + 1); RTIndices.Add(Base + 2);
            RTIndices.Add(Base + 0); RTIndices.Add(Base + 2); RTIndices.Add(Base + 3);
        }

        // VB — dynamic so refit can write each frame.
        const uint32 VBBytes = RTPositions.Num() * sizeof(FVector3f);
        const FRHIBufferCreateDesc RTVBDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatRTVB"), VBBytes, sizeof(FVector3f),
                EBufferUsageFlags::VertexBuffer | EBufferUsageFlags::ShaderResource | EBufferUsageFlags::Dynamic)
            .SetInitActionInitializer()
        .DetermineInitialState();
        FRHIBufferInitializer RTVBInit = RHICmdList.CreateBufferInitializer(RTVBDesc);
        RTVBInit.WriteData(RTPositions.GetData(), VBBytes);
        RTVertexBuffer = RTVBInit.Finalize();

        // IB
        const uint32 IBBytes = RTIndices.Num() * sizeof(uint32);
        const FRHIBufferCreateDesc RTIBDesc =
            FRHIBufferCreateDesc::Create(TEXT("SplatRTIB"), IBBytes, sizeof(uint32),
                EBufferUsageFlags::IndexBuffer | EBufferUsageFlags::ShaderResource)
            .SetInitActionInitializer()
        .DetermineInitialState();
        FRHIBufferInitializer RTIBInit = RHICmdList.CreateBufferInitializer(RTIBDesc);
        RTIBInit.WriteData(RTIndices.GetData(), IBBytes);
        RTIndexBuffer = RTIBInit.Finalize();

        // BLAS initializer — bAllowUpdate=true, bFastBuild=true for refit path.
        FRayTracingGeometryInitializer Initializer;
        Initializer.DebugName = TEXT("SplatRTGeometry");
        Initializer.IndexBuffer = RTIndexBuffer;
        Initializer.IndexBufferOffset = 0;
        Initializer.GeometryType = RTGT_Triangles;
        Initializer.TotalPrimitiveCount = NumSplats * 2;
        Initializer.bFastBuild = true;
        Initializer.bAllowUpdate = true;

        FRayTracingGeometrySegment Segment;
        Segment.VertexBuffer = RTVertexBuffer;
        Segment.VertexBufferStride = sizeof(FVector3f);
        Segment.VertexBufferElementType = VET_Float3;
        Segment.MaxVertices = NumVerts;
        Segment.NumPrimitives = NumSplats * 2;
        Segment.FirstPrimitive = 0;
        Initializer.Segments.Add(Segment);

        RayTracingGeometry.SetInitializer(MoveTemp(Initializer));
        RayTracingGeometry.InitResource(RHICmdList);
    }
#endif

    // PLY convex-hull SDF GPU upload (one-shot, static). Packed (dir.xyz, h.w).
    if (bStaticAssetMode && ConvexHullSDF.Directions.Num() > 0 &&
        ConvexHullSDF.Directions.Num() == ConvexHullSDF.Heights.Num())
    {
        const int32 NumDirs = ConvexHullSDF.Directions.Num();
        TArray<FVector4f> Packed;
        Packed.SetNumUninitialized(NumDirs);
        for (int32 i = 0; i < NumDirs; ++i)
        {
            const FVector3f& D = ConvexHullSDF.Directions[i];
            Packed[i] = FVector4f(D.X, D.Y, D.Z, ConvexHullSDF.Heights[i]);
        }
        const uint32 HullBytes = (uint32)NumDirs * sizeof(FVector4f);
        const FRHIBufferCreateDesc Desc =
            FRHIBufferCreateDesc::Create(TEXT("SplatConvexHull"), HullBytes, sizeof(FVector4f),
                EBufferUsageFlags::ShaderResource | EBufferUsageFlags::VertexBuffer)
            .SetInitActionInitializer()
            .DetermineInitialState();
        FRHIBufferInitializer Init = RHICmdList.CreateBufferInitializer(Desc);
        Init.WriteData(Packed.GetData(), HullBytes);
        ConvexHullBuffer = Init.Finalize();
        ConvexHullSRV = RHICmdList.CreateShaderResourceView(ConvexHullBuffer,
            FRHIViewDesc::CreateBufferSRV()
                .SetType(FRHIViewDesc::EBufferType::Typed)
                .SetFormat(PF_A32B32G32R32F));
        ConvexHullK = (uint32)NumDirs;

        // Debug viz: marching-cubes extraction of the same hull, flattened to
        // line segments for PDI->DrawLine. ~64 cells across the asset's diameter
        // (CubeSize = R/32) — conservative for the K=256 support-function source.
        if (StaticAssetBounds.IsValid && ConvexHullSDF.BoundRadius > 0.f)
        {
            UE::Geometry::FMarchingCubes MC;
            const FBox3f& B = StaticAssetBounds;
            MC.Bounds = UE::Geometry::TAxisAlignedBox3<double>(
                UE::Math::TVector<double>(B.Min.X, B.Min.Y, B.Min.Z),
                UE::Math::TVector<double>(B.Max.X, B.Max.Y, B.Max.Z));
            MC.CubeSize = (double)(ConvexHullSDF.BoundRadius / 32.f);
            MC.IsoValue = 0.0;

            // Capture by ref: ConvexHullSDF outlives MC (member, vs local).
            const FConvexHullSDF& Hull = ConvexHullSDF;
            MC.Implicit = [&Hull](UE::Math::TVector<double> P) -> double
            {
                const FVector3f Pf((float)P.X, (float)P.Y, (float)P.Z);
                float Best = -FLT_MAX;
                const int32 NK = Hull.Directions.Num();
                for (int32 k = 0; k < NK; ++k)
                {
                    const float H = FVector3f::DotProduct(Pf, Hull.Directions[k]) - Hull.Heights[k];
                    if (H > Best) Best = H;
                }
                return (double)Best;
            };

            MC.Generate();

            ConvexHullDebugLines.Reset();
            ConvexHullDebugLines.Reserve(MC.Triangles.Num() * 6);
            for (const UE::Geometry::FIndex3i& Tri : MC.Triangles)
            {
                const FVector3d& V0 = MC.Vertices[Tri.A];
                const FVector3d& V1 = MC.Vertices[Tri.B];
                const FVector3d& V2 = MC.Vertices[Tri.C];
                const FVector3f V0f((float)V0.X, (float)V0.Y, (float)V0.Z);
                const FVector3f V1f((float)V1.X, (float)V1.Y, (float)V1.Z);
                const FVector3f V2f((float)V2.X, (float)V2.Y, (float)V2.Z);
                ConvexHullDebugLines.Add(V0f); ConvexHullDebugLines.Add(V1f);
                ConvexHullDebugLines.Add(V1f); ConvexHullDebugLines.Add(V2f);
                ConvexHullDebugLines.Add(V2f); ConvexHullDebugLines.Add(V0f);
            }
        }
    }

    // SphereUnion debug (SplatGrowth/SphereUnion-Step-a): build a BVH over the
    // PLY splats as zero-length-edge spheres, retain it for the box viz, and
    // marching-cubes its smooth-min SDF for the cyan surface wireframe. The BVH
    // keeps the CPU MC tractable at 1.5M splats (naive would be O(N) per sample).
    // Skip the (expensive at 1.5M splats) BVH build + marching-cubes unless a
    // sphere-union viz is actually requested. Recreates stay cheap when off.
    const bool bSphereUnionVizActive =
        GSplatRHISphereUnionDebugMesh.GetValueOnRenderThread() != 0 ||
        GSplatRHIBVHDebugLevel.GetValueOnRenderThread() >= 0;
    const bool bSphereUnionTest = GSplatRHISphereUnionTest.GetValueOnRenderThread() != 0;
    if ((bSphereUnionVizActive || bSphereUnionTest) && bStaticAssetMode && StaticAssetPositions.Num() > 0 &&
        StaticAssetBounds.IsValid && ConvexHullSDF.BoundRadius > 0.f)
    {
        const float R_Const = FMath::Max(GSplatRHISphereUnionConstantRadius.GetValueOnRenderThread(), 1e-6f) * ConvexHullSDF.BoundRadius;
        const float BevelK  = FMath::Max(GSplatRHISphereUnionBevelSmoothness.GetValueOnRenderThread(), 1e-6f) * ConvexHullSDF.BoundRadius;
        const int32 GridDiv = FMath::Max(GSplatRHISphereUnionGridDiv.GetValueOnRenderThread(), 1);
        const int32 RadiusMode  = GSplatRHISphereUnionRadiusMode.GetValueOnRenderThread();
        const float RadiusScale = FMath::Max(GSplatRHISphereUnionRadiusScale.GetValueOnRenderThread(), 0.f);
        // RadiusMax is now absolute × PLY size (was previously × ConstantRadius — a
        // chained suffix violation). Multiply by BoundRadius directly.
        const float RadiusCap   = FMath::Max(GSplatRHISphereUnionRadiusMax.GetValueOnRenderThread(), 0.f) * ConvexHullSDF.BoundRadius;
        const int32 SplatCount  = StaticAssetPositions.Num();

        // Per-splat radius. Mode 0: uniform R_Const. Mode 1: max(sigma_x,y,z) * scale
        // from the covariance scales (linear, component-local, ImportScale-baked),
        // capped at RadiusCap so a few σ-outlier Gaussians (anomalously wide σ_max
        // in the captured PLY — distinct from the community 3DGS sense of "floater",
        // which is a spatial outlier; ours is a covariance outlier) can't inflate the
        // radius distribution and collapse the BVH skip-pad. (Per-source max is
        // recomputed post-decimation.)
        TArray<float> Radii;
        Radii.SetNumUninitialized(SplatCount);
        for (int32 i = 0; i < SplatCount; ++i)
        {
            float Ri = R_Const;
            if (RadiusMode == 1 && StaticAssetScales.IsValidIndex(i))
            {
                const FVector3f& S = StaticAssetScales[i];
                Ri = FMath::Min(FMath::Max3(S.X, S.Y, S.Z) * RadiusScale, RadiusCap);
            }
            Radii[i] = FMath::Max(Ri, 1e-6f);
        }

        // Decimation: downsample to ~one representative sphere per voxel cell so the
        // BVH (and the GPU bake's per-voxel traversal) stay cheap. Render still uses
        // all splats — only the SDF source thins. Keep the first position per cell;
        // radius = max-in-cell, floored to ~0.6*cell so neighbouring occupied cells
        // overlap (keeps the union watertight after thinning).
        const bool bDecimate = GSplatRHISphereUnionDecimate.GetValueOnRenderThread() != 0;
        TArray<FVector3f> SrcPos;
        TArray<float>     SrcRad;
        if (bDecimate)
        {
            const FVector3f BMin = StaticAssetBounds.Min;
            const FVector3f BExt = StaticAssetBounds.GetSize();
            const int32 DecRes   = FMath::Clamp(GSplatRHISphereUnionDecimateRes.GetValueOnRenderThread(), 4, 512);
            const float DecCell  = FMath::Max(FMath::Max3(BExt.X, BExt.Y, BExt.Z) / (float)DecRes, 1e-6f);
            const float InvDec   = 1.f / DecCell;
            const float RadFloor = 0.6f * DecCell;
            TMap<uint64, int32> CellToRep;
            CellToRep.Reserve(SplatCount / 4 + 16);
            SrcPos.Reserve(SplatCount / 4 + 16);
            SrcRad.Reserve(SplatCount / 4 + 16);
            for (int32 i = 0; i < SplatCount; ++i)
            {
                const FVector3f& P = StaticAssetPositions[i];
                const uint64 cx = (uint64)FMath::Clamp((int32)((P.X - BMin.X) * InvDec), 0, 511);
                const uint64 cy = (uint64)FMath::Clamp((int32)((P.Y - BMin.Y) * InvDec), 0, 511);
                const uint64 cz = (uint64)FMath::Clamp((int32)((P.Z - BMin.Z) * InvDec), 0, 511);
                const uint64 Key = cx | (cy << 21) | (cz << 42);
                const float  Ri  = FMath::Max(Radii[i], RadFloor);
                if (int32* Found = CellToRep.Find(Key))
                {
                    SrcRad[*Found] = FMath::Max(SrcRad[*Found], Ri);
                }
                else
                {
                    CellToRep.Add(Key, SrcPos.Num());
                    SrcPos.Add(P);
                    SrcRad.Add(Ri);
                }
            }
        }
        else
        {
            SrcPos = StaticAssetPositions;
            SrcRad = Radii;
        }
        const int32 SrcCount = SrcPos.Num();
        float SrcMaxRadius = 1e-6f;
        for (float R : SrcRad) { SrcMaxRadius = FMath::Max(SrcMaxRadius, R); }

        // Gather the (decimated) spheres as zero-length edges; AABB padded by radius.
        TArray<SplatBVHBuilder::FEdgeInfo> Prims;
        Prims.SetNumUninitialized(SrcCount);
        for (int32 i = 0; i < SrcCount; ++i)
        {
            const FVector3f& Pf = SrcPos[i];
            const FVector P((double)Pf.X, (double)Pf.Y, (double)Pf.Z);
            const double Ri = (double)SrcRad[i];
            SplatBVHBuilder::FEdgeInfo Info;
            Info.AABBMin   = P - FVector(Ri, Ri, Ri);
            Info.AABBMax   = P + FVector(Ri, Ri, Ri);
            Info.Centroid  = P;
            Info.EdgeIndex = i;
            Prims[i] = Info;
        }
        SphereUnionBVHNodes.Reset();
        SphereUnionBVHNodes.Reserve(2 * Prims.Num());
        SplatBVHBuilder::BuildRecursive(Prims, 0, Prims.Num(), SphereUnionBVHNodes);

        // Cyan marching-cubes wireframe — only when the debug mesh is requested.
        // Step (b) Wire needs the BVH (built above) but not the MC extraction, so
        // skip this when only SphereUnionTest is on (keeps recreates cheaper).
        if (GSplatRHISphereUnionDebugMesh.GetValueOnRenderThread() != 0)
        {
            UE::Geometry::FMarchingCubes MC;
            const FBox3f& B = StaticAssetBounds;
            MC.Bounds = UE::Geometry::TAxisAlignedBox3<double>(
                UE::Math::TVector<double>(B.Min.X, B.Min.Y, B.Min.Z),
                UE::Math::TVector<double>(B.Max.X, B.Max.Y, B.Max.Z));
            MC.CubeSize = (double)(ConvexHullSDF.BoundRadius / (float)GridDiv);
            MC.IsoValue = 0.0;
            const TArray<FVector4f>& Nodes = SphereUnionBVHNodes;
            const TArray<FVector3f>& Pos   = SrcPos;
            const TArray<float>&     Rad   = SrcRad;
            const float              MaxR  = SrcMaxRadius;
            MC.Implicit = [&Nodes, &Pos, &Rad, MaxR, BevelK](UE::Math::TVector<double> P) -> double
            {
                return (double)SphereUnionSDF_CPU(FVector3f((float)P.X, (float)P.Y, (float)P.Z), Nodes, Pos, Rad, MaxR, BevelK);
            };
            MC.Generate();

            SphereUnionDebugLines.Reset();
            SphereUnionDebugLines.Reserve(MC.Triangles.Num() * 6);
            for (const UE::Geometry::FIndex3i& Tri : MC.Triangles)
            {
                const FVector3d& V0 = MC.Vertices[Tri.A];
                const FVector3d& V1 = MC.Vertices[Tri.B];
                const FVector3d& V2 = MC.Vertices[Tri.C];
                const FVector3f V0f((float)V0.X, (float)V0.Y, (float)V0.Z);
                const FVector3f V1f((float)V1.X, (float)V1.Y, (float)V1.Z);
                const FVector3f V2f((float)V2.X, (float)V2.Y, (float)V2.Z);
                SphereUnionDebugLines.Add(V0f); SphereUnionDebugLines.Add(V1f);
                SphereUnionDebugLines.Add(V1f); SphereUnionDebugLines.Add(V2f);
                SphereUnionDebugLines.Add(V2f); SphereUnionDebugLines.Add(V0f);
            }
        }

        // SplatGrowth/SphereUnion Step (b.5) GPU bake setup. Upload the decimated
        // spheres (zero-length edges) + BVH to the dedicated *bake* buffers (read only
        // by SDFBakeCS), then allocate a UAV+SRV SDF volume and flag it for the one-shot
        // GPU bake (SDFBakeCS, dispatched by the view extension before RepulsionCS).
        // These used to go into the conform SkeletonEdges* buffers under a "RepulsionCS
        // ignores them under SDFSource=2" assumption — but the union path (SDFSource=3)
        // does NOT ignore them, so the sphere set shadowed a real skeleton and forced a
        // full ~Ne-sphere march per eval. Separate buffers keep the conform skeleton its
        // own thing, so the union engages on a real skeleton regardless of growth state.
        // The old CPU bake was O(voxels x far-voxel traversal) and pinned all cores for
        // minutes; the GPU does it in ms.
        if (bSphereUnionTest)
        {
            const int32 Res = FMath::Clamp(GSplatRHISphereUnionVolumeRes.GetValueOnRenderThread(), 8, 512);
            const FVector3f Ext = StaticAssetBounds.GetSize();
            const float MaxExt  = FMath::Max3(Ext.X, Ext.Y, Ext.Z);
            const float Pad     = FMath::Max(2.f * SrcMaxRadius, 0.02f * MaxExt);
            const FVector3f Min(StaticAssetBounds.Min.X - Pad, StaticAssetBounds.Min.Y - Pad, StaticAssetBounds.Min.Z - Pad);
            const float Cell    = FMath::Max((MaxExt + 2.f * Pad) / (float)Res, 1e-6f);
            const FIntVector Dims(
                FMath::Clamp(FMath::CeilToInt((Ext.X + 2.f * Pad) / Cell) + 1, 2, 512),
                FMath::Clamp(FMath::CeilToInt((Ext.Y + 2.f * Pad) / Cell) + 1, 2, 512),
                FMath::Clamp(FMath::CeilToInt((Ext.Z + 2.f * Pad) / Cell) + 1, 2, 512));
            const int32 NumVox = Dims.X * Dims.Y * Dims.Z;

            // Bake source: decimated spheres as zero-length edges. EA.w = r / NormR in
            // (0,1] with BumpRadius = NormR, so SplatBVH_SDF reads R = EA.w*BumpRadius = r.
            const float NormR   = FMath::Max(SrcMaxRadius, 1e-6f);
            const float InvNorm = 1.f / NormR;
            TArray<FVector4f> EdgesA; EdgesA.SetNumUninitialized(SrcCount);
            TArray<FVector4f> EdgesB; EdgesB.SetNumUninitialized(SrcCount);
            for (int32 i = 0; i < SrcCount; ++i)
            {
                const FVector3f& Pf = SrcPos[i];
                EdgesA[i] = FVector4f(Pf.X, Pf.Y, Pf.Z, SrcRad[i] * InvNorm);
                EdgesB[i] = FVector4f(Pf.X, Pf.Y, Pf.Z, 0.f);
            }
            SetBakeSkeleton_RT(RHICmdList, EdgesA, EdgesB);
            SetBakeBVH_RT(RHICmdList, SphereUnionBVHNodes);
            SetBumpRadius_RT(NormR);
            // The three role-split smoothness fields. Bevel is what the bake actually
            // consumes (SDFBakeCS → SplatBVH_SDF with SplatSim.BevelSmoothness); Joints
            // and ProjectionBandWidth are live values that downstream RepulsionCS /
            // EngagementCS read each frame, so populating them here gives the live
            // shaders a sane first-frame value too.
            SetBevelSmoothness_RT(BevelK);
            SetJointsSmoothnessFromCVarFraction_RT(GSplatRHIJointsSmoothness.GetValueOnRenderThread());
            SetProjectionBandWidthFromCVarFraction_RT(GSplatRHIProjectionBandWidth.GetValueOnRenderThread());

            // Fingerprint the bake inputs (everything SDFBakeCS reads: the decimated
            // sphere edges, their BVH, the bevel smin K, and the volume grid). Decimation
            // is deterministic (index-ordered grid-cell reps), so identical asset+CVars
            // reproduce identical inputs. A proxy recreate (delete/undo, non-bake property
            // edit, reregister) that leaves these unchanged adopts the cached volume and
            // skips the ~1.7M-voxel bake — the re-bake-thrash fix. See FReactiveSplatSDFBakeCache.
            const FVector3f InvCell(1.f / Cell, 1.f / Cell, 1.f / Cell);
            uint32 Fp = 0;
            Fp = FCrc::MemCrc32(EdgesA.GetData(), EdgesA.Num() * sizeof(FVector4f), Fp);
            Fp = FCrc::MemCrc32(EdgesB.GetData(), EdgesB.Num() * sizeof(FVector4f), Fp);
            Fp = FCrc::MemCrc32(SphereUnionBVHNodes.GetData(), SphereUnionBVHNodes.Num() * sizeof(FVector4f), Fp);
            const float FpScalars[] = { BevelK, Min.X, Min.Y, Min.Z, InvCell.X, InvCell.Y, InvCell.Z };
            Fp = FCrc::MemCrc32(FpScalars, sizeof(FpScalars), Fp);
            Fp = FCrc::MemCrc32(&Dims, sizeof(Dims), Fp);
            const uint64 BakeFp = (uint64)Fp;
            PendingBakeFingerprint = BakeFp;

            const FReactiveSplatSDFBakeCache* Cached = GSplatRHIGlobalSDFBakeCache.Find(BakeFp);
            if (Cached && Cached->Volume.IsValid() && Cached->Dims == Dims)
            {
                // Cache hit — adopt the prior volume; no allocation, no bake. The buffer is
                // shared (TRefCountPtr) so it outlives the proxy (and the world) that baked it,
                // and the completing bake left it in SRVMask state, ready for RepulsionCS to sample.
                SDFVolumeBuffer  = Cached->Volume;
                SDFVolumeSRV     = Cached->SRV;
                SDFVolumeUAV     = Cached->UAV;
                SDFVolumeDims    = Cached->Dims;
                SDFVolumeMin     = Cached->Min;
                SDFVolumeInvCell = Cached->InvCell;
                bNeedsSDFBake      = false;
                SDFBakeVoxelCursor = 0;
                UE_LOG(LogSplatRHIProxy, Log,
                    TEXT("[SDFBake] reuse cached volume (fp=0x%08x, %dx%dx%d) — recreate skipped re-bake"),
                    Fp, Dims.X, Dims.Y, Dims.Z);
            }
            else
            {
                // Cache miss — allocate a fresh volume (UAV: bake writes / SRV: RepulsionCS
                // samples O(1)) and arm the slab bake. The result is committed back to the
                // cache when the last slab completes (ClearNeedsSDFBake_RT), so subsequent
                // identical recreates reuse it.
                SDFVolumeUAV.SafeRelease();
                SDFVolumeSRV.SafeRelease();
                SDFVolumeBuffer.SafeRelease();
                const uint32 VolBytes = (uint32)NumVox * sizeof(float);
                const FRHIBufferCreateDesc Desc =
                    FRHIBufferCreateDesc::Create(TEXT("SplatSDFVolume"), VolBytes, sizeof(float),
                        EBufferUsageFlags::ShaderResource | EBufferUsageFlags::UnorderedAccess | EBufferUsageFlags::VertexBuffer)
                    .SetInitActionZeroData()
                    .DetermineInitialState();
                SDFVolumeBuffer = RHICmdList.CreateBuffer(Desc);
                SDFVolumeSRV = RHICmdList.CreateShaderResourceView(SDFVolumeBuffer,
                    FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_R32_FLOAT));
                SDFVolumeUAV = RHICmdList.CreateUnorderedAccessView(SDFVolumeBuffer,
                    FRHIViewDesc::CreateBufferUAV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_R32_FLOAT));
                SDFVolumeDims    = Dims;
                SDFVolumeMin     = Min;
                SDFVolumeInvCell = InvCell;
                bNeedsSDFBake      = true;
                SDFBakeVoxelCursor = 0;  // restart the watchdog-safe slab walk for this (re)bake
            }
            // (Bake confirmation logs live in the view extension, where LogSplatRHIDiag
            // is declared: "[SDFBake] dispatched N voxels over M edges".)
        }
    }
}

void FReactiveSplatSceneProxy::ClearNeedsSDFBake_RT()
{
    bNeedsSDFBake = false;
    // The bake just finished — publish this volume to the process-global cache so any later
    // proxy built from identical inputs (notably the PIE-world duplicate of this actor, or a
    // future PIE session) reuses it instead of re-baking. Completion-gated: a half-baked
    // volume is never cached, so an interrupted/restarted bake degrades to "bake again"
    // rather than "reuse garbage". Render-thread only (called from the view extension).
    if (PendingBakeFingerprint != 0 && SDFVolumeBuffer.IsValid())
    {
        FReactiveSplatSDFBakeCache& Entry = GSplatRHIGlobalSDFBakeCache.FindOrAdd(PendingBakeFingerprint);
        Entry.Fingerprint = PendingBakeFingerprint;
        Entry.Volume      = SDFVolumeBuffer;
        Entry.SRV         = SDFVolumeSRV;
        Entry.UAV         = SDFVolumeUAV;
        Entry.Dims        = SDFVolumeDims;
        Entry.Min         = SDFVolumeMin;
        Entry.InvCell     = SDFVolumeInvCell;
    }
}

void FReactiveSplatSceneProxy::DestroyRenderThreadResources()
{
    ReactiveSplat::UnregisterProxy_RenderThread(this);
    bAlive = false;  // dtor double-checks this; see ~FReactiveSplatSceneProxy

    VertexFactory.ReleaseResource();
    for (int32 i = 0; i < 2; ++i)
    {
        ActivatorUAV[i].SafeRelease();
        ActivatorSRV[i].SafeRelease();
        ActivatorBuffer[i].SafeRelease();
        InhibitorUAV[i].SafeRelease();
        InhibitorSRV[i].SafeRelease();
        InhibitorBuffer[i].SafeRelease();
        RepulsionRadiusUAV[i].SafeRelease();
        RepulsionRadiusSRV[i].SafeRelease();
        RepulsionRadiusBuffer[i].SafeRelease();
        NeighborCountUAV[i].SafeRelease();
        NeighborCountSRV[i].SafeRelease();
        NeighborCountBuffer[i].SafeRelease();
        MomentsUAV[i].SafeRelease();
        MomentsSRV[i].SafeRelease();
        MomentsBuffer[i].SafeRelease();
    }
    CellSlotsUAV.SafeRelease();
    CellSlotsSRV.SafeRelease();
    CellSlotsBuffer.SafeRelease();
    CellCountsUAV.SafeRelease();
    CellCountsSRV.SafeRelease();
    CellCountsBuffer.SafeRelease();
    VelocitiesUAV.SafeRelease();
    VelocitiesSRV.SafeRelease();
    VelocitiesBuffer.SafeRelease();
    SurfaceNormalsUAV.SafeRelease();
    SurfaceNormalsSRV.SafeRelease();
    SurfaceNormalsBuffer.SafeRelease();
    NeighborCountRenderUAV.SafeRelease();
    NeighborCountRenderSRV.SafeRelease();
    NeighborCountRenderBuffer.SafeRelease();
    CustomDataUAV.SafeRelease();
    CustomDataSRV.SafeRelease();
    CustomDataBuffer.SafeRelease();
    EngagementUAV.SafeRelease();
    EngagementSRV.SafeRelease();
    EngagementBuffer.SafeRelease();
    BranchInheritedColorUAV.SafeRelease();
    BranchInheritedColorSRV.SafeRelease();
    BranchInheritedColorBuffer.SafeRelease();
    SkeletonEdgesASRV.SafeRelease();
    SkeletonEdgesABuffer.SafeRelease();
    SkeletonEdgesBSRV.SafeRelease();
    SkeletonEdgesBBuffer.SafeRelease();
    BakeEdgesASRV.SafeRelease();
    BakeEdgesABuffer.SafeRelease();
    BakeEdgesBSRV.SafeRelease();
    BakeEdgesBBuffer.SafeRelease();
    BakeBVHNodesSRV.SafeRelease();
    BakeBVHNodesBuffer.SafeRelease();
    ConvexHullSRV.SafeRelease();
    ConvexHullBuffer.SafeRelease();
    SDFVolumeUAV.SafeRelease();
    SDFVolumeSRV.SafeRelease();
    SDFVolumeBuffer.SafeRelease();
    PositionsUAV.SafeRelease();
    PositionsSRV.SafeRelease();
    PositionsBuffer.SafeRelease();

    // Gaussian raster pipeline buffers (released regardless of mode — refs are
    // null in sim mode so SafeRelease is a no-op).
    IndirectArgsUAV.SafeRelease();
    IndirectArgsBuffer.SafeRelease();
    VisibleCountUAV.SafeRelease();
    VisibleCountSRV.SafeRelease();
    VisibleCountBuffer.SafeRelease();
    DepthKeysUAV.SafeRelease();
    DepthKeysSRV.SafeRelease();
    DepthKeysBuffer.SafeRelease();
    VisibleIndicesUAV.SafeRelease();
    VisibleIndicesSRV.SafeRelease();
    VisibleIndicesBuffer.SafeRelease();
    ProjectedDataUAV.SafeRelease();
    ProjectedDataSRV.SafeRelease();
    ProjectedDataBuffer.SafeRelease();
    ColorEvaluatedUAV.SafeRelease();
    ColorEvaluatedSRV.SafeRelease();
    ColorEvaluatedBuffer.SafeRelease();
    SHRestCoefsSRV.SafeRelease();
    SHRestCoefsBuffer.SafeRelease();
    ScalesSRV.SafeRelease();
    ScalesBuffer.SafeRelease();
    RotationsSRV.SafeRelease();
    RotationsBuffer.SafeRelease();

#if RHI_RAYTRACING
    RayTracingGeometry.ReleaseResource();
    RTIndexBuffer.SafeRelease();
    RTVertexBuffer.SafeRelease();
#endif
}

#if RHI_RAYTRACING
static TAutoConsoleVariable<int32> CVarSplatRTRefit(
    TEXT("r.SplatRHI.RayTracing.RefitPerFrame"),
    0,
    TEXT("0 = static BLAS (no per-frame update). 1 = refit BLAS each frame (vertex perturbation, topology constant). H8 instrumentation."),
    ECVF_RenderThreadSafe);

void FReactiveSplatSceneProxy::GetDynamicRayTracingInstances(FRayTracingInstanceCollector& Collector)
{
    if (!RayTracingGeometry.IsInitialized() || RayTracingGeometry.GetRHI() == nullptr)
    {
        return;
    }

    FMaterialRenderProxy* MatProxy = Material ? Material->GetRenderProxy() : nullptr;
    if (!MatProxy)
    {
        return;
    }

    // H8 BLAS-refit instrumentation: when r.SplatRHI.RayTracing.RefitPerFrame=1,
    // perturb splat Z each frame and refit BLAS. Measures per-frame BLAS update cost.
    if (CVarSplatRTRefit.GetValueOnRenderThread() != 0 && RTVertexBuffer.IsValid())
    {
        ++RTFrameCounter;
        const float Phase = RTFrameCounter * 0.05f;

        FRHICommandListImmediate& RHICmdList = FRHICommandListExecutor::GetImmediateCommandList();

        const int32 NumVerts = NumSplats * 4;
        const uint32 VBBytes = NumVerts * sizeof(FVector3f);

        // GetDynamicRayTracingInstances runs mid-renderer-phase. The immediate command
        // list's ActivePipelines may be a multi-pipeline mask set by the renderer; we
        // need single-pipeline (Graphics) for LockBuffer's RHI lambda to find its
        // pipeline-specific context at translate time. Set Graphics, do work, then
        // hand back to ERHIPipeline::None so the renderer's subsequent phases
        // (e.g. SkyAtmosphere → CreateBuffer) start from a clean state and reconfigure
        // their own pipeline as needed. Restoring the prior state via RAII would
        // resurrect a multi-pipeline mask that the renderer's next assert won't tolerate.
        RHICmdList.SwitchPipeline(ERHIPipeline::Graphics);
        FVector3f* Dst = static_cast<FVector3f*>(RHICmdList.LockBuffer(RTVertexBuffer, 0, VBBytes, RLM_WriteOnly));
        for (int32 i = 0; i < NumSplats; ++i)
        {
            const FVector4f& P = CachedPositions[i];
            const float Wiggle = FMath::Sin(Phase + i * 0.1f) * 5.0f;  // ±5cm Z wiggle
            const float Z = P.Z + Wiggle;
            Dst[i * 4 + 0] = FVector3f(P.X - RTSplatScale, P.Y - RTSplatScale, Z);
            Dst[i * 4 + 1] = FVector3f(P.X + RTSplatScale, P.Y - RTSplatScale, Z);
            Dst[i * 4 + 2] = FVector3f(P.X + RTSplatScale, P.Y + RTSplatScale, Z);
            Dst[i * 4 + 3] = FVector3f(P.X - RTSplatScale, P.Y + RTSplatScale, Z);
        }
        RHICmdList.UnlockBuffer(RTVertexBuffer);
        RHICmdList.SwitchPipeline(ERHIPipeline::None);

        // Hand off the refit request to the renderer's dynamic-geometry update
        // manager via the collector. The manager handles pipeline scoping and
        // issues the BLAS update in the proper renderer phase. MeshBatches left
        // empty — we wrote vertex data CPU-side above, no compute pass needed
        // (manager skips its dispatch when MeshBatches.IsEmpty()).
        // NumTriangles matches existing TotalPrimitiveCount to keep bRefit=true.
        FRayTracingDynamicGeometryUpdateParams UpdateParams;
        UpdateParams.bUsingIndirectDraw = false;
        UpdateParams.NumVertices = NumVerts;
        UpdateParams.VertexBufferSize = VBBytes;
        UpdateParams.NumTriangles = NumSplats * 2;
        UpdateParams.Geometry = &RayTracingGeometry;
        UpdateParams.Buffer = nullptr;
        UpdateParams.bApplyWorldPositionOffset = false;

        const uint32 RTVisMapForUpdate = Collector.GetVisibilityMap();
        TConstArrayView<const FSceneView*> RTViewsForUpdate = Collector.GetViews();
        int32 FirstVisibleViewIndex = INDEX_NONE;
        for (int32 VI = 0; VI < RTViewsForUpdate.Num(); ++VI)
        {
            if (RTVisMapForUpdate & (1u << VI))
            {
                FirstVisibleViewIndex = VI;
                break;
            }
        }
        if (FirstVisibleViewIndex != INDEX_NONE)
        {
            Collector.AddRayTracingGeometryUpdate(FirstVisibleViewIndex, MoveTemp(UpdateParams));
        }
    }

    FRayTracingInstance Instance;
    Instance.Geometry = &RayTracingGeometry;
    Instance.InstanceTransforms.Add(GetLocalToWorld());

    // Materials parallel mesh batches; one segment, one material.
    FMeshBatch RTMesh;
    RTMesh.VertexFactory          = &VertexFactory;
    RTMesh.MaterialRenderProxy    = MatProxy;
    RTMesh.bDisableBackfaceCulling = true;
    RTMesh.Type                   = PT_TriangleList;
    RTMesh.DepthPriorityGroup     = SDPG_World;
    RTMesh.bCanApplyViewModeOverrides = false;
    RTMesh.LODIndex               = 0;
    RTMesh.CastShadow             = true;
    RTMesh.bUseForMaterial        = true;
    RTMesh.SegmentIndex           = 0;

    FMeshBatchElement& Element = RTMesh.Elements[0];
    Element.IndexBuffer         = nullptr;
    Element.FirstIndex          = 0;
    Element.MinVertexIndex      = 0;
    Element.MaxVertexIndex      = NumSplats * 4 - 1;
    Element.NumPrimitives       = NumSplats * 2;
    Element.NumInstances        = 1;
    Element.PrimitiveUniformBuffer = GetUniformBuffer();

    Instance.Materials.Add(RTMesh);

    TConstArrayView<const FSceneView*> RTViews = Collector.GetViews();
    const uint32 RTVisMap = Collector.GetVisibilityMap();
    for (int32 ViewIndex = 0; ViewIndex < RTViews.Num(); ++ViewIndex)
    {
        if (RTVisMap & (1u << ViewIndex))
        {
            Collector.AddRayTracingInstance(ViewIndex, Instance);
        }
    }
}
#endif

void FReactiveSplatSceneProxy::GetDynamicMeshElements(
    const TArray<const FSceneView*>& Views,
    const FSceneViewFamily& ViewFamily,
    uint32 VisibilityMap,
    FMeshElementCollector& Collector) const
{
    FMaterialRenderProxy* MatProxy = Material ? Material->GetRenderProxy() : nullptr;
    if (!MatProxy) return;

    // Step (h): when the Option 3 post-tonemap raster is owning the splat
    // render, suppress this proxy's existing scene-color VF mesh-batch
    // registration so the two paths don't both draw. The project+cull+sort
    // dispatches in PreRenderViewFamily_RenderThread still run because Option 3
    // reads their outputs; only the FINAL VF draw goes away.
    if (bStaticAssetMode && bUseGaussianRasterPipeline &&
        GSplatRHISuppressOriginalDraw.GetValueOnRenderThread() != 0)
    {
        return;
    }

    for (int32 ViewIndex = 0; ViewIndex < Views.Num(); ++ViewIndex)
    {
        if (!(VisibilityMap & (1 << ViewIndex))) continue;

        // Skeleton wireframe debug viz — draws each edge as a world-space line
        // segment in the splat actor's local→world frame. Useful while iterating
        // on skeleton edits / growth-rule output. Disabled via bDrawSkeletonDebug.
        if (bDrawSkeletonDebug && SkeletonDebugA.Num() == SkeletonDebugB.Num())
        {
            FPrimitiveDrawInterface* PDI = Collector.GetPDI(ViewIndex);
            if (PDI)
            {
                const FMatrix WorldMat = GetLocalToWorld();
                for (int32 i = 0; i < SkeletonDebugA.Num(); ++i)
                {
                    const FVector A = WorldMat.TransformPosition(
                        FVector(SkeletonDebugA[i].X, SkeletonDebugA[i].Y, SkeletonDebugA[i].Z));
                    const FVector B = WorldMat.TransformPosition(
                        FVector(SkeletonDebugB[i].X, SkeletonDebugB[i].Y, SkeletonDebugB[i].Z));
                    PDI->DrawLine(A, B, FLinearColor(0.f, 1.f, 0.5f), SDPG_Foreground, 2.0f);
                }
            }
        }

        // Convex-hull wireframe debug viz (SplatGrowth/PLYHull-Step-a.5). Magenta;
        // distinct from the skeleton's green. PLY render path untouched — this only
        // adds line segments on top via PDI.
        if (GSplatRHIConvexHullDebugMesh.GetValueOnRenderThread() != 0 &&
            ConvexHullDebugLines.Num() >= 2)
        {
            FPrimitiveDrawInterface* PDI = Collector.GetPDI(ViewIndex);
            if (PDI)
            {
                const FMatrix WorldMat = GetLocalToWorld();
                const int32 NumPairs = ConvexHullDebugLines.Num() / 2;
                for (int32 i = 0; i < NumPairs; ++i)
                {
                    const FVector3f& A0 = ConvexHullDebugLines[i * 2 + 0];
                    const FVector3f& B0 = ConvexHullDebugLines[i * 2 + 1];
                    const FVector A = WorldMat.TransformPosition(FVector(A0.X, A0.Y, A0.Z));
                    const FVector B = WorldMat.TransformPosition(FVector(B0.X, B0.Y, B0.Z));
                    PDI->DrawLine(A, B, FLinearColor(1.f, 0.f, 1.f), SDPG_Foreground, 1.0f);
                }
            }
        }

        // Sphere-union wireframe debug viz (SplatGrowth/SphereUnion-Step-a). Cyan;
        // distinct from convex-hull magenta. The concavity-preserving counterpart.
        if (GSplatRHISphereUnionDebugMesh.GetValueOnRenderThread() != 0 &&
            SphereUnionDebugLines.Num() >= 2)
        {
            FPrimitiveDrawInterface* PDI = Collector.GetPDI(ViewIndex);
            if (PDI)
            {
                const FMatrix WorldMat = GetLocalToWorld();
                const int32 NumPairs = SphereUnionDebugLines.Num() / 2;
                for (int32 i = 0; i < NumPairs; ++i)
                {
                    const FVector3f& A0 = SphereUnionDebugLines[i * 2 + 0];
                    const FVector3f& B0 = SphereUnionDebugLines[i * 2 + 1];
                    const FVector A = WorldMat.TransformPosition(FVector(A0.X, A0.Y, A0.Z));
                    const FVector B = WorldMat.TransformPosition(FVector(B0.X, B0.Y, B0.Z));
                    PDI->DrawLine(A, B, FLinearColor(0.f, 1.f, 1.f), SDPG_Foreground, 1.0f);
                }
            }
        }

        // SplatGrowth/Affectors Step (c) Capsule — orange wireframe of each live
        // affector's swept segment. Third debug-mesh colour (cyan = SphereUnion,
        // magenta = ConvexHull, orange = Affector). Gated on the CVar AND the proxy
        // currently knowing about ≥1 live affector — if Affector_Enable is on but no
        // actor is bound, NumAffectors==0 and we skip silently. Endpoints A/B are in
        // component-local space and pushed through GetLocalToWorld so it tracks the
        // parent actor's transform. Per-entry radius is the .w of endpoint A's slot.
        // Zero-length segment (A==B, the sphere default) draws a single sphere.
        if (IConsoleVariable* CVarDebug = IConsoleManager::Get().FindConsoleVariable(
                TEXT("r.SplatRHI.Affector_DebugMesh")))
        {
            if (CVarDebug->GetInt() != 0 && GetNumAffectors_RT() > 0u)
            {
                FPrimitiveDrawInterface* PDI = Collector.GetPDI(ViewIndex);
                if (PDI)
                {
                    const FMatrix WorldMat = GetLocalToWorld();
                    const FLinearColor Orange(1.f, 0.5f, 0.f);
                    const uint32 NumAff = GetNumAffectors_RT();
                    // Three orthogonal great-circle wires for a cheap wireframe sphere.
                    // Standard PDI pattern (e.g. Engine\Source\Runtime\Engine\Private\Debug.cpp).
                    auto DrawSphereWires = [PDI, &Orange](const FVector& C, float R)
                    {
                        DrawCircle(PDI, C, FVector(1, 0, 0), FVector(0, 1, 0), Orange, R, 32, SDPG_Foreground, 1.0f);
                        DrawCircle(PDI, C, FVector(1, 0, 0), FVector(0, 0, 1), Orange, R, 32, SDPG_Foreground, 1.0f);
                        DrawCircle(PDI, C, FVector(0, 1, 0), FVector(0, 0, 1), Orange, R, 32, SDPG_Foreground, 1.0f);
                    };
                    for (uint32 a = 0; a < NumAff; ++a)
                    {
                        const FVector4f AffA = GetAffector_RT((int32)a);   // (A.xyz, radius.w)
                        const FVector4f AffB = GetAffectorB_RT((int32)a);  // (B.xyz, _)
                        const float Radius = AffA.W;
                        if (Radius <= 0.f) continue;
                        const FVector WA = WorldMat.TransformPosition(FVector(AffA.X, AffA.Y, AffA.Z));
                        const FVector WB = WorldMat.TransformPosition(FVector(AffB.X, AffB.Y, AffB.Z));
                        DrawSphereWires(WA, Radius);
                        const FVector Seg = WB - WA;
                        const double  SegLen = Seg.Size();
                        if (SegLen > 1e-3)
                        {
                            DrawSphereWires(WB, Radius);
                            // Four side rails offset radially around the segment axis.
                            const FVector Axis = Seg / SegLen;
                            FVector U, V;
                            Axis.FindBestAxisVectors(U, V);
                            PDI->DrawLine(WA + U * Radius, WB + U * Radius, Orange, SDPG_Foreground, 1.0f);
                            PDI->DrawLine(WA - U * Radius, WB - U * Radius, Orange, SDPG_Foreground, 1.0f);
                            PDI->DrawLine(WA + V * Radius, WB + V * Radius, Orange, SDPG_Foreground, 1.0f);
                            PDI->DrawLine(WA - V * Radius, WB - V * Radius, Orange, SDPG_Foreground, 1.0f);
                        }
                    }
                }
            }
        }

        // BVH box viz (SplatGrowth/SphereUnion). Draws node AABBs at tree depth
        // GSplatRHIBVHDebugLevel (orange). Descends from root, emitting boxes at
        // exactly the target depth (plus any leaves reached shallower). Box is in
        // component-local space; the LocalToWorld matrix transforms it correctly
        // under rotation/scale. High depths emit many boxes — sane range 0..12.
        const int32 BVHLevel = GSplatRHIBVHDebugLevel.GetValueOnRenderThread();
        if (BVHLevel >= 0 && SphereUnionBVHNodes.Num() >= 2)
        {
            FPrimitiveDrawInterface* PDI = Collector.GetPDI(ViewIndex);
            if (PDI)
            {
                const FMatrix WorldMat = GetLocalToWorld();
                TArray<TPair<int32, int32>> Stack;  // (nodeIdx, depth)
                Stack.Push(TPair<int32, int32>(0, 0));
                while (Stack.Num() > 0)
                {
                    const TPair<int32, int32> Top = Stack.Pop(EAllowShrinking::No);
                    const int32 NodeIdx = Top.Key;
                    const int32 Depth   = Top.Value;
                    const FVector4f N0 = SphereUnionBVHNodes[NodeIdx * 2 + 0];
                    const FVector4f N1 = SphereUnionBVHNodes[NodeIdx * 2 + 1];
                    const int32 Left = *reinterpret_cast<const int32*>(&N0.W);
                    if (Depth >= BVHLevel || Left == -1)
                    {
                        const FBox Local(FVector(N0.X, N0.Y, N0.Z), FVector(N1.X, N1.Y, N1.Z));
                        DrawWireBox(PDI, WorldMat, Local, FLinearColor(1.f, 0.5f, 0.f), SDPG_World);
                        continue;
                    }
                    const int32 Right = *reinterpret_cast<const int32*>(&N1.W);
                    Stack.Push(TPair<int32, int32>(Left,  Depth + 1));
                    Stack.Push(TPair<int32, int32>(Right, Depth + 1));
                }
            }
        }

        FMeshBatch& Mesh = Collector.AllocateMesh();
        Mesh.VertexFactory          = &VertexFactory;
        Mesh.MaterialRenderProxy    = MatProxy;
        Mesh.ReverseCulling         = IsLocalToWorldDeterminantNegative();
        Mesh.bDisableBackfaceCulling = true;
        Mesh.Type                   = PT_TriangleList;
        Mesh.DepthPriorityGroup     = SDPG_World;
        Mesh.bCanApplyViewModeOverrides = false;
        Mesh.LODIndex               = 0;
        Mesh.CastShadow             = true;
        Mesh.bUseForMaterial        = true;
        Mesh.bUseForDepthPass       = true;
        Mesh.bUseAsOccluder         = false;

        FMeshBatchElement& Element  = Mesh.Elements[0];
        Element.IndexBuffer         = &GSplatQuadIB;
        Element.FirstIndex          = 0;
        Element.MinVertexIndex      = 0;
        Element.MaxVertexIndex      = 3;
        Element.PrimitiveUniformBuffer = GetUniformBuffer();
        // Gaussian raster pipeline static-asset mode: indirect-instanced draw. The view extension's
        // cull → BuildIndirectArgs pass wrote InstanceCount = VisibleCount into
        // IndirectArgsBuffer[1]; NumPrimitives is fixed at 2 (one quad) since
        // [0] = 6 indices. Sim mode falls back to the legacy direct draw.
        // Gaussian raster pipeline mode now uses direct draw with NumInstances = NumSplats — invisible
        // splats marked sentinel by cull sort to the end and project off-screen
        // so they cost only vertex work (cheap at 30k). Indirect draw was the
        // source of the flicker via VisibleCount races; removed.
        Element.NumPrimitives = 2;
        Element.NumInstances  = NumSplats;

        Collector.AddMesh(ViewIndex, Mesh);
    }
}
