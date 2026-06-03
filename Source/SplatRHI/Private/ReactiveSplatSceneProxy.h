#pragma once

#include "CoreMinimal.h"
#include "PrimitiveSceneProxy.h"
#include "RenderResource.h"
#include "RHIResources.h"
#include "RayTracingGeometry.h"
#include "RHIGPUReadback.h"
#include "ReactiveSplatVertexFactory.h"
#include "ConvexHullSDF.h"
#include "SplatSimParams.h"

class UReactiveSplatComponent;
class UMaterialInterface;
class USplatPLYAsset;
class FRayTracingInstanceCollector;
struct FRayTracingInstance;
struct FBranchActivation;

// SplatGrowth/SphereUnion — the baked sphere-union SDF volume, scoped to the COMPONENT
// (not the proxy) so it survives proxy recreation. A MarkRenderStateDirty (actor
// delete/undo, non-bake property edits, reregister) destroys + rebuilds the proxy but
// does NOT change the bake inputs; without this cache each recreate re-ran the full
// ~25k-edge / 1.7M-voxel bake from scratch — the re-bake thrash that sat under the GPU
// watchdog ceiling. The proxy fingerprints its bake inputs on create; on a match it
// adopts this cached volume and skips the bake entirely. Stored by value in the
// process-global GSplatRHIGlobalSDFBakeCache map (proxy .cpp), keyed by fingerprint, so a
// volume baked in one world (e.g. the editor) is reused by another (the PIE duplicate) and
// by later PIE sessions. The RHI buffer releases when the map entry drops it. All access is
// render-thread only (CreateRenderThreadResources lookup / ClearNeedsSDFBake_RT commit), so
// there is no cross-thread interaction and no lock.
struct FReactiveSplatSDFBakeCache
{
    uint64                      Fingerprint = 0;   // hash of the COMPLETED bake's inputs (valid only when Volume is set)
    FBufferRHIRef               Volume;            // baked SDF volume, shared with the proxy that baked it
    FShaderResourceViewRHIRef   SRV;
    FUnorderedAccessViewRHIRef  UAV;
    FIntVector                  Dims    = FIntVector::ZeroValue;
    FVector3f                   Min     = FVector3f::ZeroVector;
    FVector3f                   InvCell = FVector3f::ZeroVector;
};

class FReactiveSplatSceneProxy : public FPrimitiveSceneProxy
{
public:
    FReactiveSplatSceneProxy(UReactiveSplatComponent* InComponent);
    virtual ~FReactiveSplatSceneProxy();

    virtual SIZE_T GetTypeHash() const override;
    virtual uint32 GetMemoryFootprint() const override { return sizeof(*this) + GetAllocatedSize(); }
    virtual FPrimitiveViewRelevance GetViewRelevance(const FSceneView* View) const override;
    virtual void CreateRenderThreadResources(FRHICommandListBase& RHICmdList) override;
    virtual void DestroyRenderThreadResources() override;

    // True between CreateRenderThreadResources (registers this proxy in
    // ReactiveSplat::GActiveProxies) and proxy teardown. Consumers iterating the
    // registry MUST gate on this: a teardown path that skips DestroyRenderThreadResources
    // would otherwise leave a dangling pointer in the registry. The destructor clears it
    // AND unregisters, so the registry never retains a freed pointer — making this read
    // safe (it only ever runs against live memory) and catching the unregistered-but-not-
    // yet-deleted case in-frame. Render-thread only; no atomics needed.
    bool IsRegisteredAndAlive() const { return bAlive; }
    virtual void GetDynamicMeshElements(
        const TArray<const FSceneView*>& Views,
        const FSceneViewFamily& ViewFamily,
        uint32 VisibilityMap,
        FMeshElementCollector& Collector) const override;

#if RHI_RAYTRACING
    virtual bool IsRayTracingRelevant() const override { return true; }
    virtual bool HasRayTracingRepresentation() const override { return true; }
    virtual void GetDynamicRayTracingInstances(FRayTracingInstanceCollector& Collector) override;
#endif

    // Render-thread accessors for FReactiveSplatViewExtension's per-frame CS dispatch.
    int32 GetNumSplats() const { return NumSplats; }
    FRHIUnorderedAccessView* GetPositionsUAV() const { return PositionsUAV.GetReference(); }
    FRHIShaderResourceView*  GetPositionsSRV() const { return PositionsSRV.GetReference(); }
    FRHIShaderResourceView*  GetVelocitiesSRV() const { return VelocitiesSRV.GetReference(); }
    FRHIUnorderedAccessView* GetCellCountsUAV() const { return CellCountsUAV.GetReference(); }
    FRHIShaderResourceView*  GetCellCountsSRV() const { return CellCountsSRV.GetReference(); }
    FRHIUnorderedAccessView* GetCellSlotsUAV() const { return CellSlotsUAV.GetReference(); }
    FRHIShaderResourceView*  GetCellSlotsSRV() const { return CellSlotsSRV.GetReference(); }
    FRHIShaderResourceView*  GetActivatorSRV(int32 Idx) const  { return ActivatorSRV[Idx & 1].GetReference(); }
    FRHIUnorderedAccessView* GetActivatorUAV(int32 Idx) const  { return ActivatorUAV[Idx & 1].GetReference(); }
    FRHIShaderResourceView*  GetInhibitorSRV(int32 Idx) const  { return InhibitorSRV[Idx & 1].GetReference(); }
    FRHIUnorderedAccessView* GetInhibitorUAV(int32 Idx) const  { return InhibitorUAV[Idx & 1].GetReference(); }
    FRHIShaderResourceView*  GetRepulsionRadiusSRV(int32 Idx) const  { return RepulsionRadiusSRV[Idx & 1].GetReference(); }
    FRHIUnorderedAccessView* GetRepulsionRadiusUAV(int32 Idx) const  { return RepulsionRadiusUAV[Idx & 1].GetReference(); }
    FRHIShaderResourceView*  GetNeighborCountSRV(int32 Idx) const    { return NeighborCountSRV[Idx & 1].GetReference(); }
    FRHIUnorderedAccessView* GetNeighborCountUAV(int32 Idx) const    { return NeighborCountUAV[Idx & 1].GetReference(); }
    FRHIShaderResourceView*  GetMomentsSRV(int32 Idx) const          { return MomentsSRV[Idx & 1].GetReference(); }
    FRHIUnorderedAccessView* GetMomentsUAV(int32 Idx) const          { return MomentsUAV[Idx & 1].GetReference(); }
    FRHIUnorderedAccessView* GetVelocitiesUAV() const { return VelocitiesUAV.GetReference(); }
    FRHIUnorderedAccessView* GetSurfaceNormalsUAV() const { return SurfaceNormalsUAV.GetReference(); }
    FRHIShaderResourceView*  GetSurfaceNormalsSRV() const { return SurfaceNormalsSRV.GetReference(); }
    bool GetOrientToSurface() const { return bOrientToSurface; }
    FRHIUnorderedAccessView* GetNeighborCountRenderUAV() const { return NeighborCountRenderUAV.GetReference(); }
    FRHIShaderResourceView*  GetNeighborCountRenderSRV() const { return NeighborCountRenderSRV.GetReference(); }
    FRHIUnorderedAccessView* GetCustomDataUAV() const { return CustomDataUAV.GetReference(); }
    FRHIShaderResourceView*  GetCustomDataSRV() const { return CustomDataSRV.GetReference(); }
    uint32                   GetNumCustomDataFloats() const { return NumCustomDataFloats; }
    bool         GetColorFromNeighborCount() const { return bColorFromNeighborCount; }
    FLinearColor GetNeighborColorLow() const  { return NeighborColorLow; }
    FLinearColor GetNeighborColorHigh() const { return NeighborColorHigh; }
    float        GetNeighborTargetCountForColor() const { return NeighborTargetCountForColor; }
    int32 GetRDReadIndex() const  { return RDReadIndex; }
    int32 GetRDWriteIndex() const { return RDReadIndex ^ 1; }
    void  FlipRDPingPong()        { RDReadIndex ^= 1; }
    float GetBumpRadius() const          { return SimParams.BumpRadius; }
    void  SetBumpRadius_RT(float V)      { SimParams.BumpRadius = V; }  // Render-thread setter for Sequencer / runtime updates
    // Smooth-min K — three roles (see docs/adr/0001-split-smoothmink-into-three-roles.md).
    // All three are absolute (world cm); the _FromCVarFraction_RT setters multiply the
    // × PLY size CVar fraction by the proxy's characteristic length (ConvexHullSDF
    // BoundRadius in static-asset mode, else WorldExtent fallback in sim mode).
    float GetBevelSmoothness() const     { return SimParams.BevelSmoothness; }
    void  SetBevelSmoothness_RT(float V) { SimParams.BevelSmoothness = V; }
    float GetJointsSmoothness() const    { return SimParams.JointsSmoothness; }
    void  SetJointsSmoothness_RT(float V){ SimParams.JointsSmoothness = V; }
    float GetProjectionBandWidth() const { return SimParams.ProjectionBandWidth; }
    void  SetProjectionBandWidth_RT(float V) { SimParams.ProjectionBandWidth = V; }
    // CVar-driven path: takes the × PLY size fraction and applies the proxy-side scale.
    float GetSmoothnessReferenceLength_RT() const;
    void  SetBevelSmoothnessFromCVarFraction_RT(float Frac)     { SimParams.BevelSmoothness     = FMath::Max(Frac, 1e-6f) * GetSmoothnessReferenceLength_RT(); }
    void  SetJointsSmoothnessFromCVarFraction_RT(float Frac)    { SimParams.JointsSmoothness    = FMath::Max(Frac, 1e-6f) * GetSmoothnessReferenceLength_RT(); }
    void  SetProjectionBandWidthFromCVarFraction_RT(float Frac) { SimParams.ProjectionBandWidth = FMath::Max(Frac, 1e-6f) * GetSmoothnessReferenceLength_RT(); }

    // SplatGrowth/Affectors Step (c) Capsule + (d) Skeletal Bridge — push the
    // per-frame affector set. Two affector sources are merged into the one fixed
    // [SplatMaxAffectors] slot budget (shared, capped):
    //
    //  1. AffectorActors (steps a–c). Two parallel × PLY-size-fraction arrays:
    //       PackedOriginRad[i] = (originLocal.xyz, radiusFrac.w)
    //       PackedAxisTrail[i] = (fwdLocal.xyz unit, trailLenFrac.w)
    //     Position is component-local (world cm under identity scale); the fracs are
    //     CVar × PLY size, already multiplied by the actor's transform scale on the
    //     game thread and scaled HERE by the same reference length the smoothness
    //     knobs use (Ref). Endpoints are derived so the GPU stores a ready-to-use
    //     segment: head A at the actor origin, tail B trailing behind along -forward
    //     by Len — A = origin, B = origin - fwd·Len. Len == 0 (Affector_Length
    //     default 0) → A == B → the sphere degenerate.
    //
    //  2. Skeletal bone capsules (step d). Absolute, already-resolved local endpoints
    //     (the × Ref scaling can't happen game-side — Ref = ConvexHullSDF.BoundRadius
    //     lives here on the render thread — and a character's limb thickness is a
    //     physical absolute, not a fraction of berry size). So these are written
    //     straight through, NO × Ref:
    //       BoneEndpointARad[j] = (A_local.xyz, radiusAbs.w)
    //       BoneEndpointB[j]    = (B_local.xyz, _)
    //
    // Packing order: AffectorActors fill slots [0..nA), bone capsules [nA..nA+nB),
    // both clamped so the total never exceeds SplatMaxAffectors. A berry passes all
    // of one character's capsules contiguously, so a character is never half-packed.
    // TickComponent passes empty sets for both when nothing is active — the disabled
    // state (NumAffectors==0 re-engages the FadeConform fast-reject). AffectorsB is
    // the motion seam — re-sourcing an AffectorActors tail from an actual last-frame
    // position trail later is a change confined to this function.
    void  SetAffectors_RT(TConstArrayView<FVector4f> PackedOriginRad,
                          TConstArrayView<FVector4f> PackedAxisTrail,
                          TConstArrayView<FVector4f> BoneEndpointARad = {},
                          TConstArrayView<FVector4f> BoneEndpointB    = {})
    {
        const float Ref = GetSmoothnessReferenceLength_RT();
        const int32 nA  = FMath::Min(PackedOriginRad.Num(), SplatMaxAffectors);
        const int32 nB  = FMath::Min(BoneEndpointARad.Num(), SplatMaxAffectors - nA);
        const int32 N   = nA + nB;
        SimParams.NumAffectors = (uint32)N;
        for (int32 i = 0; i < SplatMaxAffectors; ++i)
        {
            if (i < nA)
            {
                const FVector4f& C = PackedOriginRad[i];     // (originLocal.xyz, radiusFrac.w)
                const FVector4f& D = PackedAxisTrail[i];      // (fwdLocal.xyz unit, trailLenFrac.w)
                const FVector3f  Origin(C.X, C.Y, C.Z);
                const float      R    = FMath::Max(C.W, 0.f) * Ref;
                const float      Len  = FMath::Max(D.W, 0.f) * Ref;
                // Head at the actor origin; tail trails behind along -forward.
                const FVector3f  Off  = FVector3f(D.X, D.Y, D.Z) * Len;  // dir already unit (+X / fwd)
                const FVector3f  A    = Origin;          // head = actor origin
                const FVector3f  B    = Origin - Off;    // tail = behind by Len
                SimParams.Affectors[i]  = FVector4f(A.X, A.Y, A.Z, R);
                SimParams.AffectorsB[i] = FVector4f(B.X, B.Y, B.Z, 0.f);
            }
            else if (i < N)
            {
                // Skeletal bone capsule: absolute local endpoints, written through unscaled.
                const FVector4f& EA = BoneEndpointARad[i - nA];  // (A_local.xyz, radiusAbs.w)
                const FVector4f& EB = BoneEndpointB[i - nA];      // (B_local.xyz, _)
                SimParams.Affectors[i]  = FVector4f(EA.X, EA.Y, EA.Z, FMath::Max(EA.W, 0.f));
                SimParams.AffectorsB[i] = FVector4f(EB.X, EB.Y, EB.Z, 0.f);
            }
            else
            {
                SimParams.Affectors[i]  = FVector4f(ForceInitToZero);
                SimParams.AffectorsB[i] = FVector4f(ForceInitToZero);
            }
        }
    }
    uint32    GetNumAffectors_RT() const     { return SimParams.NumAffectors; }
    FVector4f GetAffector_RT(int32 i) const  { return SimParams.Affectors[i]; }   // endpoint A (pos.xyz, radius.w)
    FVector4f GetAffectorB_RT(int32 i) const { return SimParams.AffectorsB[i]; }  // endpoint B (pos.xyz, _)

    // Diagnostic — bin-shader silent-drop counter (Phase 4.4.1).
    // Single-element uint UAV. Cleared by RHICmdList.ClearUAVUint each frame
    // before the bin dispatch, incremented per dropped particle inside the
    // shader, async-read-back to the CPU on a 1-frame lag.
    FRHIUnorderedAccessView* GetDropCounterUAV() const { return DropCounterUAV.GetReference(); }
    FRHIBuffer*              GetDropCounterBuffer() const { return DropCounterBuffer.GetReference(); }
    FRHIGPUBufferReadback*   GetDropReadback() const { return DropReadback.Get(); }
    bool  IsDropReadbackPending() const { return bDropReadbackPending; }
    void  SetDropReadbackPending(bool b) const { bDropReadbackPending = b; }
    // Last drop count read back from the bin shader. Updated by the readback
    // poll in PreRenderViewFamily_RenderThread. Game-thread readers tolerate
    // the cross-thread race for diagnostic display purposes.
    uint32 GetLastDropCount() const { return LastDropCount; }
    void   SetLastDropCount(uint32 V) const { LastDropCount = V; }

    // Skeleton: edge buffers consumed by RepulsionCS's data-driven SDF.
    uint32 GetNumEdges() const                       { return NumEdges; }
    FRHIShaderResourceView* GetSkeletonEdgesASRV() const { return SkeletonEdgesASRV.GetReference(); }
    FRHIShaderResourceView* GetSkeletonEdgesBSRV() const { return SkeletonEdgesBSRV.GetReference(); }
    void  SetSkeleton_RT(FRHICommandListBase& RHICmdList,
                         const TArray<FVector4f>& PackedA,
                         const TArray<FVector4f>& PackedB);
    // Phase 4.4.2 perf — push/replace the BVH-over-edges buffer.
    void  SetEdgeBVH_RT(FRHICommandListBase& RHICmdList, const TArray<FVector4f>& BVHNodes);
    // SplatGrowth/SphereUnion bake input. The decimated splat-spheres (zero-length
    // edges) + their BVH, uploaded once at proxy build and read ONLY by SDFBakeCS.
    // Kept off the conform skeleton buffers above so the bake input can't shadow a
    // real skeleton when RepulsionCS runs the union path (SDFSource=3).
    void  SetBakeSkeleton_RT(FRHICommandListBase& RHICmdList,
                             const TArray<FVector4f>& PackedA,
                             const TArray<FVector4f>& PackedB);
    void  SetBakeBVH_RT(FRHICommandListBase& RHICmdList, const TArray<FVector4f>& BVHNodes);
    FRHIShaderResourceView* GetBakeEdgesASRV() const { return BakeEdgesASRV.GetReference(); }
    FRHIShaderResourceView* GetBakeEdgesBSRV() const { return BakeEdgesBSRV.GetReference(); }
    FRHIShaderResourceView* GetBakeBVHNodesSRV() const { return BakeBVHNodesSRV.GetReference(); }
    uint32                  GetBakeNumEdges() const    { return BakeNumEdges; }
    uint32                  GetBakeNumBVHNodes() const { return BakeNumBVHNodes; }
    // Phase 4.4.4 — push/replace the skeleton node-positions buffer (one float4 per node,
    // xyz=position, w=unused). RepulsionCS uses it to find each particle's nearest node
    // for the per-node density accumulator.
    void  SetNodePositions_RT(FRHICommandListBase& RHICmdList, const TArray<FVector4f>& NodePositions);
    FRHIShaderResourceView*  GetNodePositionsSRV() const { return NodePositionsSRV.GetReference(); }
    uint32                   GetNumNodes() const         { return NumNodes; }
    FRHIUnorderedAccessView* GetNodeDensityUAV() const   { return NodeDensityUAV.GetReference(); }
    FRHIBuffer*              GetNodeDensityBuffer() const { return NodeDensityBuffer.GetReference(); }
    FRHIGPUBufferReadback*   GetNodeDensityReadback() const { return NodeDensityReadback.Get(); }
    bool  IsNodeDensityReadbackPending() const { return bNodeDensityReadbackPending; }
    void  SetNodeDensityReadbackPending(bool b) const { bNodeDensityReadbackPending = b; }
    const TArray<uint32>& GetLastNodeDensities() const { return LastNodeDensities; }
    void  SetLastNodeDensities_RT(TArray<uint32>&& V) const { LastNodeDensities = MoveTemp(V); }
    // Phase 4.4.2 reserve pool — activate a batch of reserve splats by writing
    // new positions, anisotropic scales, and tangent-aligned rotations starting at
    // NextFreeReserveIdx. Returns number actually activated (clamped to remaining
    // reserves). The scale + rotation values are sourced from the new
    // r.SplatRHI.Branch.BaseSize / .Anisotropy CVars at the moment of activation.
    int32 ActivateReserves_RT(FRHICommandListBase& RHICmdList, const TArray<FBranchActivation>& NewActivations);
    int32 GetNextFreeReserveIdx() const { return NextFreeReserveIdx; }
    int32 GetNumInitialActiveAtSpawn() const { return NumInitialActiveAtSpawn; }
    // SplatGrowth/FadeConform FadeConform: Branch Coverage — Branch Coverage appearance pass.
    // BranchInheritedColor stores nearest-PLY DC per branch splat (indices
    // [NumInitialActiveAtSpawn, NumSplats), addressed by (idx - NumInitialActiveAtSpawn)).
    // Allocated only in static-asset mode with reserve > 0. BranchInheritColorCS writes
    // [Watermark, NextFreeReserveIdx) once per frame from FReactiveSplatViewExtension,
    // then SetBranchInheritWatermark_RT advances Watermark to NextFreeReserveIdx so the
    // same splats are never re-searched. RepulsionCS reads via the SRV.
    FRHIShaderResourceView*  GetBranchInheritedColorSRV() const { return BranchInheritedColorSRV.GetReference(); }
    FRHIUnorderedAccessView* GetBranchInheritedColorUAV() const { return BranchInheritedColorUAV.GetReference(); }
    int32 GetBranchInheritWatermark() const { return BranchInheritWatermark; }
    void  SetBranchInheritWatermark_RT(int32 V) { BranchInheritWatermark = V; }
    FRHIShaderResourceView* GetBVHNodesSRV() const { return BVHNodesSRV.GetReference(); }
    FRHIShaderResourceView* GetConvexHullSRV() const { return ConvexHullSRV.GetReference(); }
    uint32                  GetConvexHullK() const { return ConvexHullK; }
    // SplatGrowth/SphereUnion Step (b.5) Bake — baked SDF volume accessors.
    FRHIShaderResourceView*  GetSDFVolumeSRV() const { return SDFVolumeSRV.GetReference(); }
    FRHIUnorderedAccessView* GetSDFVolumeUAV() const { return SDFVolumeUAV.GetReference(); }
    FRHIBuffer*              GetSDFVolumeBuffer() const { return SDFVolumeBuffer.GetReference(); }
    FIntVector               GetSDFVolumeDims() const { return SDFVolumeDims; }
    FVector3f                GetSDFVolumeMin() const { return SDFVolumeMin; }
    FVector3f                GetSDFVolumeInvCell() const { return SDFVolumeInvCell; }
    bool                     HasSDFVolume() const { return SDFVolumeDims.X > 0 && SDFVolumeSRV.IsValid(); }
    bool                     NeedsSDFBake() const { return bNeedsSDFBake; }
    void                     ClearNeedsSDFBake_RT();  // clears the flag AND commits the finished volume to the process-global SDF cache (see .cpp)
    // Watchdog-safe slab bake cursor: next voxel to bake, walked 0 -> Total across frames.
    uint32                   GetSDFBakeCursor() const { return SDFBakeVoxelCursor; }
    void                     SetSDFBakeCursor_RT(uint32 V) { SDFBakeVoxelCursor = V; }
    // Once-per-frame sim guard: render-thread frame of this proxy's last sim step.
    // PreRenderViewFamily runs per view family (PIE-in-editor has >=2), so without this the
    // whole sim (neighbor grid, RD, repulsion, engagement, bake, RD ping-pong flip) ran N
    // times/frame — multiplying GPU load past the watchdog AND double-flipping the ping-pong.
    // See the sim-loop gate in ReactiveSplatViewExtension.cpp.
    uint32                   GetLastSimFrame() const { return LastSimFrame; }
    void                     SetLastSimFrame_RT(uint32 F) { LastSimFrame = F; }
    uint32                  GetNumBVHNodes() const { return NumBVHNodes; }
    bool  GetDrawSkeletonDebug() const { return bDrawSkeletonDebug; }
    const TArray<FVector4f>& GetSkeletonDebugA() const { return SkeletonDebugA; }
    const TArray<FVector4f>& GetSkeletonDebugB() const { return SkeletonDebugB; }
    // Live-tunable sim knobs, mirrored once from the component (see FSplatSimParams).
    // The view extension reads this at each sim dispatch instead of per-field getters.
    const FSplatSimParams& GetSimParams() const { return SimParams; }
    // Structural grid params stay individual — they size buffers, so editing them
    // recreates the proxy rather than live-pushing like the FSplatSimParams knobs.
    FIntVector GetNumCells() const { return NumCells; }
    int32 GetMaxNeighborsPerCell() const { return MaxNeighborsPerCell; }
    int32 GetTotalCells() const { return NumCells.X * NumCells.Y * NumCells.Z; }
    FMatrix44f GetSimToUnit() const { return SimToUnit; }

    // PLY-import diversion (billboard fallback). When true, the proxy was created with a
    // USplatPLYAsset bound; CreateRTR fills Positions / SurfaceNormals / CustomData
    // from the cached asset arrays instead of running surface-uniform spawn, and
    // the view extension skips all sim dispatches for this proxy.
    bool GetStaticAssetMode() const { return bStaticAssetMode; }
    const FBox3f& GetStaticAssetBounds() const { return StaticAssetBounds; }
    // SH color (basis correction): row-vector inverse-basis matrix for SH-eval frame correction. Identity
    // when BasisTransform was Identity (or in sim mode); non-identity for assets
    // imported with FlipY / Rotate90X, where SH view direction needs the basis pull.
    const FMatrix44f& GetSHBasisInverseMatrix() const { return StaticAssetSHBasisInverse; }

    // Gaussian raster pipeline — canonical 3DGS rendering (project → cull → sort → indirect draw).
    // Buffers below allocated only in static-asset mode (lands there first;
    // sim mode opts in later when Phase 6 frozen splats need it).
    bool GetUseGaussianRasterPipeline() const { return bUseGaussianRasterPipeline; }
    FRHIShaderResourceView*  GetRotationsSRV() const   { return RotationsSRV.GetReference(); }
    FRHIShaderResourceView*  GetScalesSRV() const      { return ScalesSRV.GetReference(); }
    // SH color: SH degree 1+2+3 coefficients (45 floats per splat) as compute input.
    FRHIShaderResourceView*  GetSHRestCoefsSRV() const { return SHRestCoefsSRV.GetReference(); }
    // SplatGrowth/FadeConform Step (a) — per-splat fade flag (1 = big/bright, fade in
    // place; 0 = keep + conform). Allocated in static-asset mode; null otherwise.
    FRHIShaderResourceView*  GetFadeFlagsSRV() const { return FadeFlagsSRV.GetReference(); }
    // SplatGrowth/FadeConform FadeConform: Gated Projection — frozen original PLY positions (lerp anchor for
    // Gated Falloff Projection). Always allocated (zero in sim mode).
    FRHIShaderResourceView*  GetOriginalPositionsSRV() const { return OriginalPositionsSRV.GetReference(); }
    // SplatGrowth/FadeConform — per-splat Engagement weight in [0,1] (written by
    // SplatComputeEngagementCS, read by RepulsionCS). Always allocated, init to 1.0
    // (full participation) so a never-dispatched pre-pass yields today's behavior.
    FRHIShaderResourceView*  GetEngagementSRV() const { return EngagementSRV.GetReference(); }
    FRHIUnorderedAccessView* GetEngagementUAV() const { return EngagementUAV.GetReference(); }
    // SH color: per-splat evaluated RGB (3 floats) — written by projection pass, read by VF.
    FRHIShaderResourceView*  GetColorEvaluatedSRV() const { return ColorEvaluatedSRV.GetReference(); }
    FRHIUnorderedAccessView* GetColorEvaluatedUAV() const { return ColorEvaluatedUAV.GetReference(); }
    bool                     HasSHRest() const { return bHasSHRest; }
    FRHIShaderResourceView*  GetProjectedDataSRV() const { return ProjectedDataSRV.GetReference(); }
    FRHIUnorderedAccessView* GetProjectedDataUAV() const { return ProjectedDataUAV.GetReference(); }
    FRHIShaderResourceView*  GetVisibleIndicesSRV() const { return VisibleIndicesSRV.GetReference(); }
    FRHIUnorderedAccessView* GetVisibleIndicesUAV() const { return VisibleIndicesUAV.GetReference(); }
    FRHIShaderResourceView*  GetDepthKeysSRV() const   { return DepthKeysSRV.GetReference(); }
    FRHIUnorderedAccessView* GetDepthKeysUAV() const   { return DepthKeysUAV.GetReference(); }
    FRHIShaderResourceView*  GetVisibleCountSRV() const { return VisibleCountSRV.GetReference(); }
    FRHIUnorderedAccessView* GetVisibleCountUAV() const { return VisibleCountUAV.GetReference(); }
    FRHIBuffer*              GetIndirectArgsBuffer() const { return IndirectArgsBuffer.GetReference(); }
    FRHIUnorderedAccessView* GetIndirectArgsUAV() const { return IndirectArgsUAV.GetReference(); }

private:
    int32 NumSplats;
    float WorldExtent;
    FIntVector NumCells;
    int32 MaxNeighborsPerCell;
    // Live-tunable sim knobs (Gray-Scott, repulsion, anisotropy, fade, runtime SDF).
    // One mirror of the component's UPROPERTYs, assigned in the ctor body from
    // MakeSimParams(); replaces the former per-field members + getters + init-list.
    // BumpRadius + the three role-split smoothness fields live here too — they're
    // populated by the proxy from CVars × BoundRadius rather than the component.
    FSplatSimParams SimParams;
    // Phase 4.4.2 reserve pool — assigned in the ctor body (not the init list).
    int32 NumInitialActiveAtSpawn = 0;  // slots [0, this) spawn on skeleton, [this, NumSplats) dormant.
    int32 NextFreeReserveIdx = 0;       // CPU-side allocator cursor; bumps as growth activates reserves.
    // SplatGrowth/FadeConform FadeConform: Branch Coverage — Branch Coverage appearance pass.
    // Watermark advances as BranchInheritColorCS computes inherited colors for newly-
    // activated splats; init to NumInitialActiveAtSpawn so the first dispatch covers
    // any pre-activated reserves (currently always 0, but cheap and future-proof).
    int32 BranchInheritWatermark = 0;
    float SplatScale, SplatAlphaThreshold;
    bool bOrientToSurface;
    bool bColorFromNeighborCount;
    FLinearColor NeighborColorLow;
    FLinearColor NeighborColorHigh;
    float NeighborTargetCountForColor;
    FMatrix44f SimToUnit;
    UMaterialInterface* Material;
    FMaterialRelevance MatRelevance;

    FBufferRHIRef PositionsBuffer;
    FShaderResourceViewRHIRef PositionsSRV;
    FUnorderedAccessViewRHIRef PositionsUAV;
    FBufferRHIRef VelocitiesBuffer;
    FShaderResourceViewRHIRef VelocitiesSRV;
    FUnorderedAccessViewRHIRef VelocitiesUAV;
    // SDF-gradient at projected position, written by RepulsionCS each frame.
    // Single buffer (not ping-ponged) — VF reads when bOrientToSurface is on.
    FBufferRHIRef SurfaceNormalsBuffer;
    FShaderResourceViewRHIRef SurfaceNormalsSRV;
    FUnorderedAccessViewRHIRef SurfaceNormalsUAV;
    // Render-side mirror of NSmoothed neighbor count. Parallel write from Repulsion
    // (the NC[2] ping-pong stays for EMA history). VF reads when bColorFromNeighborCount is on.
    FBufferRHIRef NeighborCountRenderBuffer;
    FShaderResourceViewRHIRef NeighborCountRenderSRV;
    FUnorderedAccessViewRHIRef NeighborCountRenderUAV;
    // 8-float-per-particle per-instance custom data, parallel write from Repulsion.
    // Layout: [0]=NeighborCount, [1]=Activator, [2]=R, [3]=Age,
    //         [4]=σx, [5]=σy, [6]=θ, [7]=reserved.
    // Consumed by VF as nointerpolation per-particle interpolants → material Custom HLSL.
    FBufferRHIRef CustomDataBuffer;
    FShaderResourceViewRHIRef CustomDataSRV;
    FUnorderedAccessViewRHIRef CustomDataUAV;
    static constexpr uint32 NumCustomDataFloats = 8;
    FBufferRHIRef CellCountsBuffer;
    FShaderResourceViewRHIRef CellCountsSRV;
    FUnorderedAccessViewRHIRef CellCountsUAV;
    FBufferRHIRef CellSlotsBuffer;
    FShaderResourceViewRHIRef CellSlotsSRV;
    FUnorderedAccessViewRHIRef CellSlotsUAV;
    // Drop counter (Phase 4.4.1). Single uint32 atomic.
    FBufferRHIRef DropCounterBuffer;
    FUnorderedAccessViewRHIRef DropCounterUAV;
    TUniquePtr<FRHIGPUBufferReadback> DropReadback;
    mutable bool bDropReadbackPending = false;
    mutable uint32 LastDropCount = 0;
    FBufferRHIRef ActivatorBuffer[2];
    FShaderResourceViewRHIRef ActivatorSRV[2];
    FUnorderedAccessViewRHIRef ActivatorUAV[2];
    FBufferRHIRef InhibitorBuffer[2];
    FShaderResourceViewRHIRef InhibitorSRV[2];
    FUnorderedAccessViewRHIRef InhibitorUAV[2];
    FBufferRHIRef RepulsionRadiusBuffer[2];
    FShaderResourceViewRHIRef RepulsionRadiusSRV[2];
    FUnorderedAccessViewRHIRef RepulsionRadiusUAV[2];
    FBufferRHIRef NeighborCountBuffer[2];
    FShaderResourceViewRHIRef NeighborCountSRV[2];
    FUnorderedAccessViewRHIRef NeighborCountUAV[2];
    // Covariance EMA state: (M_uu, M_uv, M_vv, _) per particle in the splat's
    // tangent frame at MyPosition. float4 (16-byte stride) chosen because
    // D3D12 typed-buffer SRVs require 16-byte alignment — R32G32B32F unsupported.
    // Ping-ponged on the same RDReadIndex flip as RR/NC so reads always pull
    // last frame's writes.
    FBufferRHIRef MomentsBuffer[2];
    FShaderResourceViewRHIRef MomentsSRV[2];
    FUnorderedAccessViewRHIRef MomentsUAV[2];
    // Skeleton edge buffers — two float4 per edge: (A.xyz, ThicknessMultiplier) + (B.xyz, _).
    // Recreated when edge count changes; updated in place via LockBuffer when count is stable.
    // Dynamic so the per-tick component push can write each frame without a fence stall.
    FBufferRHIRef SkeletonEdgesABuffer;
    FShaderResourceViewRHIRef SkeletonEdgesASRV;
    FBufferRHIRef SkeletonEdgesBBuffer;
    FShaderResourceViewRHIRef SkeletonEdgesBSRV;
    uint32 NumEdges = 0;
    uint32 SkeletonBufferCapacity = 0;  // edge slots currently allocated; grow-only
    // BVH-over-edges (Phase 4.4.2 perf). Two float4 per node. Rebuilt from
    // scratch each skeleton change on game thread, uploaded via SetEdgeBVH_RT.
    FBufferRHIRef BVHNodesBuffer;
    FShaderResourceViewRHIRef BVHNodesSRV;
    uint32 NumBVHNodes = 0;
    uint32 BVHBufferCapacity = 0;  // float4 slots currently allocated; grow-only
    // SplatGrowth/SphereUnion bake input — decimated splat-spheres (zero-length edges)
    // + their BVH, consumed ONLY by SDFBakeCS to produce the baked SDF volume. Held
    // apart from the conform skeleton buffers above: the bake's sphere set used to be
    // written into SkeletonEdges*, where it shadowed a real skeleton under the union
    // path (SDFSource=3) and forced RepulsionCS to march all ~Ne spheres per eval.
    FBufferRHIRef BakeEdgesABuffer;
    FShaderResourceViewRHIRef BakeEdgesASRV;
    FBufferRHIRef BakeEdgesBBuffer;
    FShaderResourceViewRHIRef BakeEdgesBSRV;
    uint32 BakeNumEdges = 0;
    FBufferRHIRef BakeBVHNodesBuffer;
    FShaderResourceViewRHIRef BakeBVHNodesSRV;
    uint32 BakeNumBVHNodes = 0;
    // Phase 4.4.4 — per-node positions + density accumulator.
    FBufferRHIRef NodePositionsBuffer;
    FShaderResourceViewRHIRef NodePositionsSRV;
    uint32 NumNodes = 0;
    uint32 NodePositionsCapacity = 0;
    FBufferRHIRef NodeDensityBuffer;
    FUnorderedAccessViewRHIRef NodeDensityUAV;
    uint32 NodeDensityCapacity = 0;
    TUniquePtr<FRHIGPUBufferReadback> NodeDensityReadback;
    mutable bool bNodeDensityReadbackPending = false;
    mutable TArray<uint32> LastNodeDensities;  // mirror for game-thread chemotactic bias
    bool   bDrawSkeletonDebug;
    // Game-thread snapshot of last-pushed edges, used by GetDynamicMeshElements
    // to draw the skeleton wireframe on the render thread without re-reading the
    // UPROPERTY arrays (which would be a cross-thread access).
    TArray<FVector4f> SkeletonDebugA;
    TArray<FVector4f> SkeletonDebugB;
    // Spawn-time snapshot of the skeleton from the component, used in
    // CreateRenderThreadResources for surface-uniform spawn sampling. Filled in
    // the ctor; not touched by per-tick updates.
    TArray<FVector3f> SpawnSkeletonNodes;
    TArray<FIntPoint> SpawnSkeletonEdges;  // (NodeA, NodeB) per edge

    // PLY-import diversion. Ctor copies these from the bound USplatPLYAsset
    // (game-thread access); CreateRTR consumes them on the render thread to fill
    // the GPU buffers, then they're cleared. bStaticAssetMode gates the fork.
    bool bStaticAssetMode = false;
    bool bUseGaussianRasterPipeline = true;
    TArray<FVector3f>    StaticAssetPositions;
    TArray<FQuat4f>      StaticAssetRotations;
    TArray<FVector3f>    StaticAssetScales;
    TArray<FLinearColor> StaticAssetColors;
    TArray<float>        StaticAssetSHRest;   // SH color: flat NumSplats × 45 SH coefs
    // SplatGrowth/FadeConform Step (a) — per-splat fade classifier flag (0/1),
    // computed in the ctor from StaticAssetScales + StaticAssetColors, uploaded to
    // FadeFlagsBuffer in CreateRenderThreadResources. Length == StaticAssetScales.Num().
    TArray<uint32>       StaticAssetFadeFlags;
    FBox3f               StaticAssetBounds = FBox3f(ForceInit);
    // SH color (basis correction): SH basis-frame inverse. Parser applies BasisTransform to positions and
    // quaternions but not to SH coefs; view direction must be rotated back to the
    // asset's original frame before SH eval (see SplatProjectCS.usf MainCS).
    FMatrix44f           StaticAssetSHBasisInverse = FMatrix44f::Identity;

    FConvexHullSDF ConvexHullSDF;

    // GPU mirror of ConvexHullSDF. Packed as float4 = (Direction.xyz, Height.w),
    // length K. Created once in CreateRenderThreadResources; never updated.
    FBufferRHIRef             ConvexHullBuffer;
    FShaderResourceViewRHIRef ConvexHullSRV;
    uint32                    ConvexHullK = 0;

    // Marching-cubes extraction of the hull's zero-isosurface, flattened as
    // pairs of segment endpoints (3 edges per triangle, no de-dup). Built once
    // alongside the GPU upload; drawn by GetDynamicMeshElements when the
    // ConvexHullDebugMesh CVar is set.
    TArray<FVector3f> ConvexHullDebugLines;

    // SphereUnion (SplatGrowth/SphereUnion-Step-a) debug artifacts. Both built
    // once in CreateRenderThreadResources from the PLY splats treated as
    // zero-length-edge spheres; drawn by GetDynamicMeshElements when the
    // corresponding CVar is set.
    TArray<FVector4f> SphereUnionBVHNodes;    // flattened BVH (SplatBVH.ush layout); retained for box viz
    TArray<FVector3f> SphereUnionDebugLines;  // marching-cubes wireframe of the union surface

    // SplatGrowth/SphereUnion Step (b.5) Bake — baked SDF volume. A dense grid of
    // SDF samples over StaticAssetBounds, flattened row-major (x fastest), held in a
    // typed Buffer<float>. RepulsionCS samples it via manual trilinear (SDFSource 2)
    // for an O(1) eval, decoupling SDF cost from the 1.5M splat count. Built once in
    // CreateRenderThreadResources when SphereUnionTest is on. Dims == 0 => no volume.
    FBufferRHIRef               SDFVolumeBuffer;
    FShaderResourceViewRHIRef   SDFVolumeSRV;
    FUnorderedAccessViewRHIRef  SDFVolumeUAV;   // bake target (written by SDFBakeCS, then read as SRV)
    FIntVector                  SDFVolumeDims = FIntVector::ZeroValue;  // grid resolution per axis
    FVector3f                   SDFVolumeMin = FVector3f::ZeroVector;   // grid origin (world-of-sim)
    FVector3f                   SDFVolumeInvCell = FVector3f::ZeroVector; // 1 / cell size per axis; grid coord = (P - Min) * InvCell
    bool                        bAlive = false;         // registry-lifetime flag; see IsRegisteredAndAlive(). Set after RegisterProxy in CreateRTR, cleared (+ unregister) in dtor / DestroyRTR
    bool                        bNeedsSDFBake = false;  // set at proxy-create; cleared by the slab that finishes the bake
    uint32                      SDFBakeVoxelCursor = 0; // next voxel for the watchdog-safe slab bake; 0 -> Total across frames, reset to 0 when a re-bake is armed
    uint32                      LastSimFrame = 0xFFFFFFFFu; // GFrameNumberRenderThread of the last sim step; clamps the whole per-proxy sim to once/frame across view families (PIE-in-editor)
    // Fingerprint of the in-flight bake; committed to the process-global SDF cache on
    // completion (see GSplatRHIGlobalSDFBakeCache in the .cpp). The baked volume itself is no
    // longer held here — it lives in that global map, keyed by this fingerprint, so it
    // survives this proxy (and its world) being torn down.
    uint64                      PendingBakeFingerprint = 0;

    // Gaussian raster pipeline buffers — allocated only in static-asset mode.
    // Per-splat input: rotation quat + 3 scales (drive Σ_3D = R·diag(s²)·Rᵀ).
    FBufferRHIRef RotationsBuffer;
    FShaderResourceViewRHIRef RotationsSRV;
    FBufferRHIRef ScalesBuffer;
    FShaderResourceViewRHIRef ScalesSRV;
    // SplatGrowth/FadeConform Step (a) — per-splat fade flag (uint 0/1) as compute input.
    FBufferRHIRef FadeFlagsBuffer;
    FShaderResourceViewRHIRef FadeFlagsSRV;
    // SplatGrowth/FadeConform FadeConform: Gated Projection — frozen original PLY positions (float4, xyz used)
    // as the Gated Falloff Projection lerp anchor. Always allocated (zero in sim mode).
    FBufferRHIRef OriginalPositionsBuffer;
    FShaderResourceViewRHIRef OriginalPositionsSRV;
    // SplatGrowth/FadeConform — per-splat Engagement weight in [0,1] (float).
    // Always allocated, init to 1.0 (full participation). Written by
    // SplatComputeEngagementCS, read by RepulsionCS.
    FBufferRHIRef EngagementBuffer;
    FShaderResourceViewRHIRef EngagementSRV;
    FUnorderedAccessViewRHIRef EngagementUAV;
    // SplatGrowth/FadeConform FadeConform: Branch Coverage — Branch Coverage appearance pass.
    // Per-branch-splat inherited DC color (Kerbl-encoded f_dc, 3 floats packed into
    // float4 for alignment). Sized to the reserve count (= NumSplats - NumInitialActiveAtSpawn),
    // addressed by (splatIdx - NumInitialActiveAtSpawn). Allocated only in static-asset
    // mode with reserve > 0. Written by BranchInheritColorCS, read by RepulsionCS.
    FBufferRHIRef BranchInheritedColorBuffer;
    FShaderResourceViewRHIRef BranchInheritedColorSRV;
    FUnorderedAccessViewRHIRef BranchInheritedColorUAV;
    // SH color: SH coefficients (degree 1+2+3) per splat; 45 floats each.
    FBufferRHIRef SHRestCoefsBuffer;
    FShaderResourceViewRHIRef SHRestCoefsSRV;
    bool bHasSHRest = false;
    // SH color: per-frame evaluated RGB per splat (compute writes, VF reads).
    FBufferRHIRef ColorEvaluatedBuffer;
    FShaderResourceViewRHIRef ColorEvaluatedSRV;
    FUnorderedAccessViewRHIRef ColorEvaluatedUAV;
    // Per-splat projection output (8 floats):
    //   [0..3] = (screen.x, screen.y, depth, opacity)
    //   [4..7] = (Σ_2D.uu, Σ_2D.uv, Σ_2D.vv, _)
    // Rewritten per frame by SplatProjectCS.
    FBufferRHIRef ProjectedDataBuffer;
    FShaderResourceViewRHIRef ProjectedDataSRV;
    FUnorderedAccessViewRHIRef ProjectedDataUAV;
    // Cull output (atomic-append): index of visible splat into ProjectedData.
    FBufferRHIRef VisibleIndicesBuffer;
    FShaderResourceViewRHIRef VisibleIndicesSRV;
    FUnorderedAccessViewRHIRef VisibleIndicesUAV;
    // Cull-parallel write: per-visible-splat depth key (uint32 encoding of camera-Z).
    FBufferRHIRef DepthKeysBuffer;
    FShaderResourceViewRHIRef DepthKeysSRV;
    FUnorderedAccessViewRHIRef DepthKeysUAV;
    // Single-uint atomic counter; cleared per frame, holds visible splat count.
    FBufferRHIRef VisibleCountBuffer;
    FShaderResourceViewRHIRef VisibleCountSRV;
    FUnorderedAccessViewRHIRef VisibleCountUAV;
    // DrawIndexedIndirect args (5 uints): IndexCountPerInstance, InstanceCount,
    // StartIndexLocation, BaseVertexLocation, StartInstanceLocation.
    FBufferRHIRef IndirectArgsBuffer;
    FUnorderedAccessViewRHIRef IndirectArgsUAV;
    int32 RDReadIndex = 0;
    mutable FReactiveSplatVertexFactory VertexFactory;

#if RHI_RAYTRACING
    // H7-8 HWRT spike: single fat BLAS holding all 10k splat quads pre-baked
    // in 3D world-local space. 4 verts per splat, 6 indices per splat, 2 tris
    // per splat. One ray-tracing instance with identity transform.
    FBufferRHIRef RTVertexBuffer;
    FBufferRHIRef RTIndexBuffer;
    FRayTracingGeometry RayTracingGeometry;

    // H8 BLAS-refit instrumentation: cache positions + frame counter so the
    // proxy can perturb per-frame and trigger BLAS update.
    TArray<FVector4f> CachedPositions;
    uint32 RTFrameCounter = 0;
    static constexpr float RTSplatScale = 5.0f;
#endif
};
