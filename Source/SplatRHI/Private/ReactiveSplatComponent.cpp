#include "ReactiveSplatComponent.h"
#include "SplatSimParams.h"
#include "ReactiveSplatSceneProxy.h"
#include "ReactiveSplatViewExtension.h"
#include "SplatPLYAsset.h"
#include "SplatSkeletalAffectorComponent.h"
#include "SplatSkeletalAffectorSubsystem.h"
#include "SplatBVHBuilder.h"
#include "Engine/World.h"
#include "SceneViewExtension.h"
#include "RenderingThread.h"
#include "HAL/PlatformApplicationMisc.h"
#include "HAL/IConsoleManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

// SplatGrowth/FadeConform act 5 follow-up — decoupled reserve-activation throttle.
// Growth spawns ReserveSplatsPerNewEdge splats per new edge as a burst tied to when
// edges happen to split/branch. This caps how many queued reserve splats actually
// commit per second, draining the FIFO backlog at a steady rate independent of edge
// timing. <= 0 disables the throttle (drain the whole backlog each tick — the original
// burst). Read on the game thread inside TickComponent.
static TAutoConsoleVariable<float> CVarSplatRHIReserveActivationRate(
    TEXT("r.SplatRHI.ReserveActivationRate"),
    750.0f,
    TEXT("Max reserve splats activated per second onto growing branch edges, draining the ")
    TEXT("pending-activation backlog at a steady rate (DeltaTime-scaled, so framerate-")
    TEXT("independent) regardless of when edges spawn. <= 0 disables the throttle (the whole ")
    TEXT("backlog drains the tick it is queued — original burst). Oldest queued edges drain first. ")
    TEXT("Default 750/sec — drip mode, paces the trunk-outward fill (also enables visible ")
    TEXT("ordering for the seed-edge burst from ResetSkeletonToStar / ResetSkeletonToCentroidStar)."),
    ECVF_Default);

UReactiveSplatComponent::UReactiveSplatComponent()
{
    PrimaryComponentTick.bCanEverTick = true;  // per-tick skeleton push to render thread
    PrimaryComponentTick.bStartWithTickEnabled = true;
    PrimaryComponentTick.bTickEvenWhenPaused = false;
    // Editor mode (no PIE) also drives the sim — skeleton edits / Sequencer preview / future
    // growth-rule iteration all visible in the editor viewport without spawning play. Cost is
    // one render-command per tick at ~edge-count × 32 bytes; negligible.
    bTickInEditor = true;
    SetMobility(EComponentMobility::Movable);
    bUseAsOccluder = false;
    CastShadow = true;
    bAffectDynamicIndirectLighting = false;
    bAffectDistanceFieldLighting = false;
    SetCollisionEnabled(ECollisionEnabled::NoCollision);

    // Default skeleton = Y shape. Matches the pre-skeleton SplatSDF.ush macros exactly:
    //   trunk:        (0,0,-400) → (0,0,0)
    //   right branch: (0,0,   0) → (300,0,300)
    //   left  branch: (0,0,   0) → (-300,0,300)
    SkeletonNodes.Reset();
    SkeletonNodes.Add({ FVector(   0,    0, -400) });  // 0 — trunk base
    SkeletonNodes.Add({ FVector(   0,    0,    0) });  // 1 — junction
    SkeletonNodes.Add({ FVector( 300,    0,  300) });  // 2 — right tip
    SkeletonNodes.Add({ FVector(-300,    0,  300) });  // 3 — left  tip

    SkeletonEdges.Reset();
    SkeletonEdges.Add({ 0, 1, 1.0f });
    SkeletonEdges.Add({ 1, 2, 1.0f });
    SkeletonEdges.Add({ 1, 3, 1.0f });
}

FPrimitiveSceneProxy* UReactiveSplatComponent::CreateSceneProxy()
{
    return new FReactiveSplatSceneProxy(this);
}

FBoxSphereBounds UReactiveSplatComponent::CalcBounds(const FTransform& LocalToWorld) const
{
    if (StaticSplatAsset)
    {
        // PLY-import diversion: render bounds = asset's local-space bounding box.
        // Inflate slightly for splat extents that reach past their center.
        const FBox3f& B = StaticSplatAsset->BoundingBox;
        const FBox LocalBox(FVector(B.Min.X, B.Min.Y, B.Min.Z), FVector(B.Max.X, B.Max.Y, B.Max.Z));
        return FBoxSphereBounds(LocalBox.ExpandBy(50.0).TransformBy(LocalToWorld));
    }
    const FBox LocalBox(FVector(-WorldExtent), FVector(WorldExtent));
    return FBoxSphereBounds(LocalBox.TransformBy(LocalToWorld));
}

void UReactiveSplatComponent::GetUsedMaterials(TArray<UMaterialInterface*>& OutMaterials, bool bGetDebugMaterials) const
{
    // Must mirror FReactiveSplatSceneProxy::ResolveSplatMaterial so the renderer's
    // VerifyUsedMaterial cross-check passes. Component override wins; null falls back
    // to WorldGridMaterial (the H6-7 VSM-diagnostic safety net the proxy also uses).
    if (Material)
    {
        OutMaterials.Add(Material);
    }
    else if (UMaterialInterface* WorldGrid = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/EngineMaterials/WorldGridMaterial")))
    {
        OutMaterials.Add(WorldGrid);
    }
}

void UReactiveSplatComponent::OnRegister()
{
    Super::OnRegister();
    if (!ViewExtension.IsValid())
    {
        ViewExtension = FSceneViewExtensions::NewExtension<FReactiveSplatViewExtension>();
    }
}

void UReactiveSplatComponent::OnUnregister()
{
    ViewExtension.Reset();
    Super::OnUnregister();
}

namespace SplatSkeletonSerial
{
    // Plain-text format used by both the clipboard and file save/load paths:
    //   SPLAT_SKELETON v1
    //   NODES <count>
    //   <x> <y> <z>     ...
    //   EDGES <count>
    //   <nodeA> <nodeB> <thicknessMultiplier>     ...
    //   END
    static FString Serialize(const TArray<FSplatSkeletonNode>& InNodes, const TArray<FSplatSkeletonEdge>& InEdges)
    {
        FString Out;
        Out.Reserve(64 + InNodes.Num() * 32 + InEdges.Num() * 24);
        Out += TEXT("SPLAT_SKELETON v1\n");
        Out += FString::Printf(TEXT("NODES %d\n"), InNodes.Num());
        for (const FSplatSkeletonNode& N : InNodes)
        {
            Out += FString::Printf(TEXT("%.6f %.6f %.6f\n"), N.Position.X, N.Position.Y, N.Position.Z);
        }
        Out += FString::Printf(TEXT("EDGES %d\n"), InEdges.Num());
        for (const FSplatSkeletonEdge& E : InEdges)
        {
            Out += FString::Printf(TEXT("%d %d %.6f\n"), E.NodeA, E.NodeB, E.ThicknessMultiplier);
        }
        Out += TEXT("END\n");
        return Out;
    }

    static bool Deserialize(const FString& In, TArray<FSplatSkeletonNode>& OutNodes, TArray<FSplatSkeletonEdge>& OutEdges, FString& OutDiag)
    {
        if (!In.StartsWith(TEXT("SPLAT_SKELETON")))
        {
            OutDiag = FString::Printf(TEXT("expected header 'SPLAT_SKELETON', got first %d chars: %s"),
                FMath::Min(40, In.Len()), *In.Left(40));
            return false;
        }
        TArray<FString> Lines;
        In.ParseIntoArrayLines(Lines, /*bCullEmpty*/true);
        enum class EState : uint8 { Header, Nodes, Edges, Done };
        EState State = EState::Header;
        int32 NodesExpected = 0, EdgesExpected = 0;
        for (const FString& RawLine : Lines)
        {
            const FString L = RawLine.TrimStartAndEnd();
            if (L.IsEmpty()) continue;
            if (L == TEXT("END")) { State = EState::Done; break; }
            if (State == EState::Header)
            {
                if (L.StartsWith(TEXT("SPLAT_SKELETON"))) continue;
                if (L.StartsWith(TEXT("NODES")))
                {
                    FString L0, L1;
                    L.Split(TEXT(" "), &L0, &L1);
                    NodesExpected = FCString::Atoi(*L1);
                    OutNodes.Reserve(NodesExpected);
                    State = EState::Nodes;
                    continue;
                }
            }
            else if (State == EState::Nodes)
            {
                if (L.StartsWith(TEXT("EDGES")))
                {
                    FString L0, L1;
                    L.Split(TEXT(" "), &L0, &L1);
                    EdgesExpected = FCString::Atoi(*L1);
                    OutEdges.Reserve(EdgesExpected);
                    State = EState::Edges;
                    continue;
                }
                TArray<FString> Tokens;
                L.ParseIntoArrayWS(Tokens);
                if (Tokens.Num() < 3) continue;
                OutNodes.Add({ FVector(FCString::Atod(*Tokens[0]), FCString::Atod(*Tokens[1]), FCString::Atod(*Tokens[2])) });
            }
            else if (State == EState::Edges)
            {
                TArray<FString> Tokens;
                L.ParseIntoArrayWS(Tokens);
                if (Tokens.Num() < 3) continue;
                OutEdges.Add({ FCString::Atoi(*Tokens[0]), FCString::Atoi(*Tokens[1]), FCString::Atof(*Tokens[2]) });
            }
        }
        if (OutNodes.Num() == 0)
        {
            OutDiag = TEXT("parse produced 0 nodes");
            return false;
        }
        OutDiag = FString::Printf(TEXT("%d nodes, %d edges (expected %d/%d)"),
            OutNodes.Num(), OutEdges.Num(), NodesExpected, EdgesExpected);
        return true;
    }

    // Resolve a user-supplied path: absolute paths used as-is; relative paths
    // resolve under <ProjectDir>/Saved/SplatSkeletons/.
    static FString ResolvePath(const FString& UserPath)
    {
        if (FPaths::IsRelative(UserPath))
        {
            return FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("SplatSkeletons"), UserPath);
        }
        return UserPath;
    }
}

void UReactiveSplatComponent::SaveSkeletonToClipboard()
{
    const FString Out = SplatSkeletonSerial::Serialize(SkeletonNodes, SkeletonEdges);
    FPlatformApplicationMisc::ClipboardCopy(*Out);
    UE_LOG(LogTemp, Log, TEXT("SplatRHI: copied skeleton to clipboard (%d nodes, %d edges, %d bytes)"),
        SkeletonNodes.Num(), SkeletonEdges.Num(), Out.Len());
}

void UReactiveSplatComponent::LoadSkeletonFromClipboard()
{
    FString In;
    FPlatformApplicationMisc::ClipboardPaste(In);
    TArray<FSplatSkeletonNode> NewNodes;
    TArray<FSplatSkeletonEdge> NewEdges;
    FString Diag;
    if (!SplatSkeletonSerial::Deserialize(In, NewNodes, NewEdges, Diag))
    {
        UE_LOG(LogTemp, Warning, TEXT("SplatRHI: clipboard parse failed — %s"), *Diag);
        return;
    }
    SkeletonNodes = MoveTemp(NewNodes);
    SkeletonEdges = MoveTemp(NewEdges);
    Modify();
    MarkPackageDirty();
    RespawnSplats();
    UE_LOG(LogTemp, Log, TEXT("SplatRHI: loaded skeleton from clipboard — %s"), *Diag);
}

void UReactiveSplatComponent::SaveSkeletonToFile(const FString& FilePath)
{
    const FString Resolved = SplatSkeletonSerial::ResolvePath(FilePath);
    const FString Out = SplatSkeletonSerial::Serialize(SkeletonNodes, SkeletonEdges);
    if (FFileHelper::SaveStringToFile(Out, *Resolved))
    {
        UE_LOG(LogTemp, Log, TEXT("SplatRHI: saved skeleton to %s (%d nodes, %d edges)"),
            *Resolved, SkeletonNodes.Num(), SkeletonEdges.Num());
    }
    else
    {
        UE_LOG(LogTemp, Warning, TEXT("SplatRHI: SaveSkeletonToFile failed for path %s"), *Resolved);
    }
}

void UReactiveSplatComponent::LoadSkeletonFromFile(const FString& FilePath)
{
    const FString Resolved = SplatSkeletonSerial::ResolvePath(FilePath);
    FString In;
    if (!FFileHelper::LoadFileToString(In, *Resolved))
    {
        UE_LOG(LogTemp, Warning, TEXT("SplatRHI: LoadSkeletonFromFile could not read %s"), *Resolved);
        return;
    }
    TArray<FSplatSkeletonNode> NewNodes;
    TArray<FSplatSkeletonEdge> NewEdges;
    FString Diag;
    if (!SplatSkeletonSerial::Deserialize(In, NewNodes, NewEdges, Diag))
    {
        UE_LOG(LogTemp, Warning, TEXT("SplatRHI: file parse failed for %s — %s"), *Resolved, *Diag);
        return;
    }
    SkeletonNodes = MoveTemp(NewNodes);
    SkeletonEdges = MoveTemp(NewEdges);
    Modify();
    MarkPackageDirty();
    RespawnSplats();
    UE_LOG(LogTemp, Log, TEXT("SplatRHI: loaded skeleton from %s — %s"), *Resolved, *Diag);
}

void UReactiveSplatComponent::ResetSkeletonToStar()
{
    // Wipe the existing skeleton and build a fresh star: node 0 at origin,
    // 5-9 outer nodes at StarSpokeLength along uniformly-random unit directions,
    // each connected to node 0 by one edge.
    SkeletonNodes.Reset();
    SkeletonEdges.Reset();

    SkeletonNodes.Add({ FVector::ZeroVector });  // node 0 — center

    const int32 NumSpokes = FMath::RandRange(5, 9);
    for (int32 i = 0; i < NumSpokes; ++i)
    {
        const FVector Dir = FMath::VRand();  // uniform on unit sphere
        const FVector OuterPos = Dir * (double)StarSpokeLength;
        const int32 OuterIdx = SkeletonNodes.Add({ OuterPos });
        SkeletonEdges.Add({ 0, OuterIdx, 1.0f });
    }

    // Respawn splats on the new skeleton so they don't lag behind the geometry change.
    // RespawnSplats clears PendingReserveActivations as a side-effect, so seed-edge
    // sampling MUST come after — otherwise the queued activations get wiped before
    // the next drain tick can ship them. See the SampleEdgeSurfacePositions loop below.
    RespawnSplats();
    // Seed-edge branch-coverage burst — without this the trunk is bare by construction
    // (only TickGrowth_CPU edges queue activations otherwise) and splats first appear
    // out at the growing tips, leaving a gap between the PLY origin and the splat cloud.
    for (int32 EdgeIdx = 0; EdgeIdx < SkeletonEdges.Num(); ++EdgeIdx)
    {
        SampleEdgeSurfacePositions(EdgeIdx, ReserveSplatsPerNewEdge,
                                   FrameCounter ^ (uint32)(EdgeIdx * 0x9e3779b1u),
                                   PendingReserveActivations);
    }
}

void UReactiveSplatComponent::ResetSkeletonToCentroidStar()
{
    // Branch-out seed (SplatGrowth/FadeConform act 3): a tiny radial star buried at the
    // static asset's centroid (bounding-box center, which is sim space — the parser
    // baked ImportScale into the positions). At t=0 the whole star is inside the berry,
    // so the union smin(volume, skeleton) equals the berry; growth then pushes the spoke
    // tips out through the skin to form branches. RespawnSplats at the end so previously-
    // activated reserve splats from the prior session don't linger with stale tangents —
    // accepts the PLY-SDF re-bake cost (identical to the auto-rebake on bevel smoothness
    // changes), which is the explicit ask: start the splats over too.
    if (!StaticSplatAsset)
    {
        UE_LOG(LogTemp, Warning, TEXT("SplatRHI: ResetSkeletonToCentroidStar with no StaticSplatAsset — skipped."));
        return;
    }

    const FBox3f& Box = StaticSplatAsset->BoundingBox;
    const FVector3f C3 = (Box.Min + Box.Max) * 0.5f;
    const FVector3f E3 = (Box.Max - Box.Min) * 0.5f;
    const FVector  Center(C3.X, C3.Y, C3.Z);
    const float    MinHalfExtent = FMath::Max(FMath::Min3(E3.X, E3.Y, E3.Z), KINDA_SMALL_NUMBER);
    const float    Radius    = FMath::Max(SeedStarRadiusFrac, 0.f) * MinHalfExtent;
    const int32    NumSpokes = FMath::Max(SeedStarSpokes, 1);

    SkeletonNodes.Reset();
    SkeletonEdges.Reset();
    SkeletonNodes.Add({ Center });  // node 0 — centroid
    for (int32 i = 0; i < NumSpokes; ++i)
    {
        const FVector Dir = FMath::VRand();  // uniform on unit sphere
        const int32 OuterIdx = SkeletonNodes.Add({ Center + Dir * (double)Radius });
        SkeletonEdges.Add({ 0, OuterIdx, 1.0f });
    }

    UE_LOG(LogTemp, Log, TEXT("SplatRHI: centroid star seed — center=(%.1f,%.1f,%.1f) radius=%.2f spokes=%d"),
        Center.X, Center.Y, Center.Z, Radius, NumSpokes);

    // Respawn first (clears PendingReserveActivations as a side-effect; see note in
    // ResetSkeletonToStar), then seed-edge sampling queues activations for the new
    // proxy. This way previously-activated reserves are wiped and the trunk gets
    // its initial branch-coverage burst — no gap between PLY origin and splat cloud.
    RespawnSplats();
    for (int32 EdgeIdx = 0; EdgeIdx < SkeletonEdges.Num(); ++EdgeIdx)
    {
        SampleEdgeSurfacePositions(EdgeIdx, ReserveSplatsPerNewEdge,
                                   FrameCounter ^ (uint32)(EdgeIdx * 0x9e3779b1u),
                                   PendingReserveActivations);
    }
}

void UReactiveSplatComponent::RespawnSplats()
{
    // Clear any pending activations so they don't fire on the new proxy with
    // stale edge indices that may no longer be meaningful.
    PendingReserveActivations.Reset();
    // Reset the HUD counter — new proxy will start with 0 activations.
    TotalReservesActivated = 0;
    // MarkRenderStateDirty destroys the current proxy (FPrimitiveSceneProxy::~)
    // and triggers CreateSceneProxy → new FReactiveSplatSceneProxy → CreateRenderThreadResources.
    // The new proxy re-runs the surface-uniform spawn with the current skeleton,
    // re-allocates all per-particle buffers fresh, and resets NextFreeReserveIdx.
    MarkRenderStateDirty();
}

void UReactiveSplatComponent::SetEnableGrowth(bool bNewEnable)
{
    // Growth runs CPU-side in TickComponent and reads bEnableGrowth directly;
    // no proxy state to push, no render-thread round-trip. Just flip the bool.
    bEnableGrowth = bNewEnable;
}

FSplatSimParams UReactiveSplatComponent::MakeSimParams() const
{
    // Start from the canonical defaults — a bare FSplatSimParams is uninitialized
    // (UB structs carry no C++ member initializers; see SplatSimParams.h). The
    // fields this function doesn't set below (NumAffectors + the two affector
    // arrays, plus the proxy-populated smoothness knobs) must be zeroed here, or
    // the proxy renders with a garbage NumAffectors until the first SetAffectors_RT
    // — overrunning the affector [loop] (GPU TDR) and the debug-viz loop (CPU AV).
    FSplatSimParams P = MakeDefaultSplatSimParams();
    // Bools → uint32; F/K → FeedRate/KillRate; FadeDurationSeconds → pre-derived FadeRate.
    P.bEnableReactionDiffusion = bEnableReactionDiffusion ? 1u : 0u;
    P.Da          = Da;
    P.Db          = Db;
    P.FeedRate    = F;
    P.KillRate    = K;
    P.RDStepScale = RDStepScale;
    P.InhibitorSeedProbability = InhibitorSeedProbability;
    P.BumpRadius = BumpRadius;
    // The three role-split smoothness fields are populated by the proxy (CVar ×
    // BoundRadius) at create + live-CVar-change time; MakeSimParams leaves them
    // at the MakeDefaultSplatSimParams baseline. See SplatSimParams.h.
    P.RepulsionRadiusBase = RepulsionRadiusBase;
    P.RepulsionRadiusMin  = RepulsionRadiusMin;
    P.RepulsionRadiusMax  = RepulsionRadiusMax;
    P.TargetNeighborCount = TargetNeighborCount;
    P.RAdaptRate          = RAdaptRate;
    P.NSmoothRate         = NSmoothRate;
    P.RepulsionStrength   = RepulsionStrength;
    P.Damping             = Damping;
    P.SigmaSmoothRate = SigmaSmoothRate;
    P.AnisotropyFloor = AnisotropyFloor;
    P.bVoronoiFillMode = bVoronoiFillMode ? 1u : 0u;
    P.bWriteNewtonResidual = bWriteNewtonResidual ? 1u : 0u;
    P.bReuseSurfaceN       = bReuseSurfaceN ? 1u : 0u;
    P.bEnableFade         = bEnableFade ? 1u : 0u;
    P.FadeRate            = 1.0f / FMath::Max(FadeDurationSeconds, 0.01f);
    return P;
}

// SmoothMinK split — the old UPROPERTY setter is gone; the three role-split
// knobs are CVar-driven. See docs/adr/0001-split-smoothmink-into-three-roles.md.

// ---------------------------------------------------------------------------
// BVH builder moved to the shared header SplatBVHBuilder.h so the PLY
// splat-sphere path (FReactiveSplatSceneProxy SphereUnion) can reuse the same
// median-split recursion. The gather phase below stays skeleton-specific.

void UReactiveSplatComponent::BuildEdgeBVH(TArray<FVector4f>& OutNodes) const
{
    OutNodes.Reset();
    if (SkeletonEdges.Num() == 0)
    {
        return;
    }

    // Gather per-edge AABBs (capsule = swept sphere of radius R between A and B).
    TArray<SplatBVHBuilder::FEdgeInfo> Edges;
    Edges.Reserve(SkeletonEdges.Num());
    for (int32 EdgeIdx = 0; EdgeIdx < SkeletonEdges.Num(); ++EdgeIdx)
    {
        const FSplatSkeletonEdge& E = SkeletonEdges[EdgeIdx];
        if (!SkeletonNodes.IsValidIndex(E.NodeA) || !SkeletonNodes.IsValidIndex(E.NodeB)) continue;
        const FVector A = SkeletonNodes[E.NodeA].Position;
        const FVector B = SkeletonNodes[E.NodeB].Position;
        const double R  = (double)(E.ThicknessMultiplier * BumpRadius);
        SplatBVHBuilder::FEdgeInfo Info;
        Info.AABBMin   = A.ComponentMin(B) - FVector(R, R, R);
        Info.AABBMax   = A.ComponentMax(B) + FVector(R, R, R);
        Info.Centroid  = (A + B) * 0.5;
        Info.EdgeIndex = EdgeIdx;
        Edges.Add(Info);
    }
    if (Edges.Num() == 0) return;

    OutNodes.Reserve(2 * Edges.Num());  // exact node count for median-split BVH
    SplatBVHBuilder::BuildRecursive(Edges, 0, Edges.Num(), OutNodes);
}

void UReactiveSplatComponent::SampleEdgeSurfacePositions(int32 EdgeIdx, int32 NumToSpawn, uint32 BaseHashSeed, TArray<FBranchActivation>& OutActivations) const
{
    if (!SkeletonEdges.IsValidIndex(EdgeIdx) || NumToSpawn <= 0) return;
    const FSplatSkeletonEdge& E = SkeletonEdges[EdgeIdx];
    if (!SkeletonNodes.IsValidIndex(E.NodeA) || !SkeletonNodes.IsValidIndex(E.NodeB)) return;
    const FVector A = SkeletonNodes[E.NodeA].Position;
    const FVector B = SkeletonNodes[E.NodeB].Position;
    const FVector Axis = B - A;
    const FVector AxisN = Axis.GetSafeNormal();
    if (AxisN.IsNearlyZero()) return;
    // Tangent is the edge's local-space unit direction — fed into the per-splat
    // rotation at activation so branch splats orient along their tube. SkeletonNodes
    // already live in component-local space, so no transform needed here.
    const FVector3f TangentLocal((float)AxisN.X, (float)AxisN.Y, (float)AxisN.Z);
    const FVector UpRef = (FMath::Abs(AxisN.Z) < 0.99) ? FVector(0, 0, 1) : FVector(1, 0, 0);
    const FVector T_per = FVector::CrossProduct(UpRef, AxisN).GetSafeNormal();
    const FVector B_per = FVector::CrossProduct(AxisN, T_per);
    const double  R     = (double)(E.ThicknessMultiplier * BumpRadius);

    auto WangHash = [](uint32 H) -> uint32 {
        H = (H ^ 61u) ^ (H >> 16);
        H *= 9u; H = H ^ (H >> 4);
        H *= 0x27d4eb2du; H = H ^ (H >> 15);
        return H;
    };

    OutActivations.Reserve(OutActivations.Num() + NumToSpawn);
    for (int32 k = 0; k < NumToSpawn; ++k)
    {
        const uint32 H1 = WangHash(BaseHashSeed ^ (uint32)(k * 0x9e3779b1));
        const uint32 H2 = WangHash(BaseHashSeed ^ (uint32)(k * 0x85ebca77) ^ 0xfeedface);
        const float U1 = (float)(H1 & 0xFFFFFFu) / (float)0x1000000u;
        const float U2 = (float)(H2 & 0xFFFFFFu) / (float)0x1000000u;
        const FVector CenterOnAxis = A + Axis * U1;
        const double  Theta        = U2 * 2.0 * PI;
        const FVector SurfaceOff   = (FMath::Cos(Theta) * T_per + FMath::Sin(Theta) * B_per) * R;
        const FVector P3           = CenterOnAxis + SurfaceOff;
        FBranchActivation Act;
        Act.Pos     = FVector4f((float)P3.X, (float)P3.Y, (float)P3.Z, 1.0f);
        Act.Tangent = TangentLocal;
        OutActivations.Add(Act);
    }
}

// Wang hash for deterministic per-(node, frame, salt) dice in the growth pass.
// Same hash as the GPU side uses for spawn seeding — keeps CPU/GPU stylistically
// consistent and avoids pulling FRandomStream's RNG state across re-registers.
static FORCEINLINE uint32 GrowthWangHash(uint32 Seed)
{
    Seed = (Seed ^ 61u) ^ (Seed >> 16);
    Seed *= 9u;
    Seed = Seed ^ (Seed >> 4);
    Seed *= 0x27d4eb2du;
    Seed = Seed ^ (Seed >> 15);
    return Seed;
}

static FORCEINLINE float GrowthRandom01(uint32 NodeIdx, uint32 FrameCounter, uint32 Salt)
{
    const uint32 Mixed = GrowthWangHash(NodeIdx * 0x9e3779b1u
                                      ^ GrowthWangHash(FrameCounter)
                                      ^ (Salt * 0x85ebca77u));
    return float(GrowthWangHash(Mixed)) / 4294967295.0f;
}

void UReactiveSplatComponent::TickGrowth_CPU(float DeltaTime)
{
    // Step A — edge split. Iterate over a frozen snapshot of the original edge count
    // so newly-appended split-edges aren't re-considered this tick. Splitting one
    // edge per pass per overlong edge is enough: the next tick re-checks fresh.
    {
        const int32 NumEdgesAtStart = SkeletonEdges.Num();
        const float MaxLenSq = MaxEdgeLength * MaxEdgeLength;
        for (int32 EdgeIdx = 0; EdgeIdx < NumEdgesAtStart; ++EdgeIdx)
        {
            if (SkeletonNodes.Num() >= MaxSkeletonNodes) break;
            const FSplatSkeletonEdge& E = SkeletonEdges[EdgeIdx];
            if (!SkeletonNodes.IsValidIndex(E.NodeA) || !SkeletonNodes.IsValidIndex(E.NodeB)) continue;
            const FVector A = SkeletonNodes[E.NodeA].Position;
            const FVector B = SkeletonNodes[E.NodeB].Position;
            if (FVector::DistSquared(A, B) <= MaxLenSq) continue;

            const int32 OldB = E.NodeB;
            const float ThickMul = E.ThicknessMultiplier;
            const int32 MidIdx = SkeletonNodes.Add({ (A + B) * 0.5 });
            SkeletonEdges[EdgeIdx].NodeB = MidIdx;
            const int32 NewEdgeIdx = SkeletonEdges.Add({ MidIdx, OldB, ThickMul });
            // Reserve-pool activation for the new edge.
            SampleEdgeSurfacePositions(NewEdgeIdx, ReserveSplatsPerNewEdge,
                                       FrameCounter ^ (uint32)(NewEdgeIdx * 0x9e3779b1u),
                                       PendingReserveActivations);
        }
    }

    // Step B — tip extension + branching. Walk fixed initial node range so newly-
    // appended tip nodes don't fire again this tick. Adjacency built once over the
    // edge list (post-split) — degree=1 marks a leaf eligible for extension.
    {
        const int32 NumNodesAtStart = SkeletonNodes.Num();
        TArray<int32> Degree;
        Degree.Init(0, NumNodesAtStart);
        // ParentEdge[n] = index of an edge touching n (used to recover the outward
        // direction from the one neighbor). Any edge works since a leaf has exactly one.
        TArray<int32> ParentEdge;
        ParentEdge.Init(INDEX_NONE, NumNodesAtStart);
        for (int32 EdgeIdx = 0; EdgeIdx < SkeletonEdges.Num(); ++EdgeIdx)
        {
            const FSplatSkeletonEdge& E = SkeletonEdges[EdgeIdx];
            if (SkeletonNodes.IsValidIndex(E.NodeA) && E.NodeA < NumNodesAtStart)
            {
                ++Degree[E.NodeA];
                ParentEdge[E.NodeA] = EdgeIdx;
            }
            if (SkeletonNodes.IsValidIndex(E.NodeB) && E.NodeB < NumNodesAtStart)
            {
                ++Degree[E.NodeB];
                ParentEdge[E.NodeB] = EdgeIdx;
            }
        }

        for (int32 NodeIdx = 0; NodeIdx < NumNodesAtStart; ++NodeIdx)
        {
            if (SkeletonNodes.Num() >= MaxSkeletonNodes) break;
            if (Degree[NodeIdx] != 1) continue;

            const int32 EdgeIdx = ParentEdge[NodeIdx];
            if (EdgeIdx == INDEX_NONE) continue;
            const FSplatSkeletonEdge& Parent = SkeletonEdges[EdgeIdx];
            const int32 OtherIdx = (Parent.NodeA == NodeIdx) ? Parent.NodeB : Parent.NodeA;
            if (!SkeletonNodes.IsValidIndex(OtherIdx)) continue;

            const FVector TipPos = SkeletonNodes[NodeIdx].Position;
            FVector OutDir = (TipPos - SkeletonNodes[OtherIdx].Position).GetSafeNormal();
            if (OutDir.IsNearlyZero()) continue;

            // Phase 4.4.4 — chemotactic bias. Pull tip direction away from
            // high-density neighbors (where the particle layer is already
            // dense) toward low-density regions (uncovered substrate). Skips
            // if density data isn't available yet (first few frames) or bias
            // strength is zero (revert to pre-4.4.4 random behavior).
            if (ChemotacticBiasStrength > 0.0f)
            {
                const FReactiveSplatSceneProxy* ChemRTProxy = static_cast<const FReactiveSplatSceneProxy*>(SceneProxy);
                if (ChemRTProxy)
                {
                    const TArray<uint32>& Densities = ChemRTProxy->GetLastNodeDensities();
                    if (Densities.Num() == SkeletonNodes.Num())
                    {
                        // Weighted gradient: each neighbor within ChemotacticRadius
                        // contributes a vector pointing AWAY from itself, weighted by
                        // its density (heavier neighbors push the tip harder away).
                        FVector Gradient = FVector::ZeroVector;
                        const double RSq = (double)(ChemotacticRadius * ChemotacticRadius);
                        for (int32 NeighIdx = 0; NeighIdx < SkeletonNodes.Num(); ++NeighIdx)
                        {
                            if (NeighIdx == NodeIdx) continue;
                            const FVector Delta = TipPos - SkeletonNodes[NeighIdx].Position;
                            const double  DSq   = Delta.SizeSquared();
                            if (DSq < 1e-3 || DSq > RSq) continue;
                            const double  Dist  = FMath::Sqrt(DSq);
                            // Push away from neighbor weighted by its density / distance.
                            const double  W     = (double)Densities[NeighIdx] / Dist;
                            Gradient += (Delta / Dist) * W;
                        }
                        if (!Gradient.IsNearlyZero())
                        {
                            const FVector BiasDir = Gradient.GetSafeNormal();
                            OutDir = FMath::Lerp(OutDir, BiasDir, (double)ChemotacticBiasStrength).GetSafeNormal();
                            if (OutDir.IsNearlyZero())
                            {
                                OutDir = BiasDir;  // degenerate cancel; pick bias outright
                            }
                        }
                    }
                }
            }

            // Probabilistic gate
            const float Roll = GrowthRandom01((uint32)NodeIdx, FrameCounter, 0u);
            if (Roll >= TipGrowthRate * DeltaTime) continue;

            // Tip jitter — small wander around the parent direction. Pick a random
            // azimuth around OutDir so successive ticks don't bias the same way.
            const FVector AxisHint = (FMath::Abs(OutDir.Z) < 0.99f) ? FVector(0, 0, 1) : FVector(1, 0, 0);
            FVector Perp = FVector::CrossProduct(AxisHint, OutDir).GetSafeNormal();
            const float Azimuth = GrowthRandom01((uint32)NodeIdx, FrameCounter, 1u) * 360.0f;
            Perp = Perp.RotateAngleAxis(Azimuth, OutDir);
            const FVector ExtendDir = OutDir.RotateAngleAxis(TipJitterDegrees, Perp);

            const FVector NewPos = TipPos + ExtendDir * GrowthStep;
            // Soft frontier clamp — never spawn a node past 0.85·WorldExtent from origin.
            // The 0.85 factor leaves headroom for the SDF-projected splat surface (BumpRadius)
            // plus Newton wander to settle without crossing the spatial-hash boundary, where
            // the SimToUnit transform aliases positions to the boundary cell and reproduces
            // the "cyan blob" pile-up failure mode. Hardcoded fraction is fine until Phase 4
            // step 4 replaces this with adaptive WorldExtent.
            if (NewPos.SizeSquared() > FMath::Square(0.85f * WorldExtent)) continue;
            const int32 NewIdx = SkeletonNodes.Add({ NewPos });
            const int32 TipEdgeIdx = SkeletonEdges.Add({ NodeIdx, NewIdx, Parent.ThicknessMultiplier });
            // Reserve-pool activation for the new tip edge.
            SampleEdgeSurfacePositions(TipEdgeIdx, ReserveSplatsPerNewEdge,
                                       FrameCounter ^ (uint32)(TipEdgeIdx * 0x85ebca77u),
                                       PendingReserveActivations);

            // Branching — second edge off the same tip, rotated harder, fresh azimuth.
            if (SkeletonNodes.Num() >= MaxSkeletonNodes) continue;
            const float BranchRoll = GrowthRandom01((uint32)NodeIdx, FrameCounter, 2u);
            if (BranchRoll >= BranchProbability) continue;

            const float BranchAzimuth = GrowthRandom01((uint32)NodeIdx, FrameCounter, 3u) * 360.0f;
            FVector BranchPerp = FVector::CrossProduct(AxisHint, OutDir).GetSafeNormal();
            BranchPerp = BranchPerp.RotateAngleAxis(BranchAzimuth, OutDir);
            const FVector BranchDir = OutDir.RotateAngleAxis(BranchJitterDegrees, BranchPerp);

            const FVector BranchPos = TipPos + BranchDir * GrowthStep;
            if (BranchPos.SizeSquared() > FMath::Square(0.85f * WorldExtent)) continue;
            const int32 BranchNodeIdx = SkeletonNodes.Add({ BranchPos });
            const int32 BranchEdgeIdx = SkeletonEdges.Add({ NodeIdx, BranchNodeIdx, Parent.ThicknessMultiplier });
            // Reserve-pool activation for the new branch edge.
            SampleEdgeSurfacePositions(BranchEdgeIdx, ReserveSplatsPerNewEdge,
                                       FrameCounter ^ (uint32)(BranchEdgeIdx * 0xc2b2ae3du),
                                       PendingReserveActivations);
        }
    }

    // Step C — node-node repulsion (O(N²); cheap at N<200, the MaxSkeletonNodes cap
    // is also our perf budget). Force ~ 1/r² inside NodeRepulsionRadius. Symmetric,
    // so accumulate in a temp force array and apply at the end.
    {
        const int32 N = SkeletonNodes.Num();
        if (N >= 2 && NodeRepulsionStrength > 0.0f && NodeRepulsionRadius > 0.0f)
        {
            TArray<FVector> Force;
            Force.Init(FVector::ZeroVector, N);
            const float CutoffSq = NodeRepulsionRadius * NodeRepulsionRadius;
            for (int32 i = 0; i < N; ++i)
            {
                const FVector Pi = SkeletonNodes[i].Position;
                for (int32 j = i + 1; j < N; ++j)
                {
                    const FVector D = SkeletonNodes[j].Position - Pi;
                    const float R2 = D.SizeSquared();
                    if (R2 < 1e-6f || R2 > CutoffSq) continue;
                    const float R = FMath::Sqrt(R2);
                    // F_ij on i = -Strength/r² · (D_hat) = -Strength · D / r³
                    const FVector Push = D * (NodeRepulsionStrength / (R2 * R));
                    Force[i] -= Push;
                    Force[j] += Push;
                }
            }
            for (int32 i = 0; i < N; ++i)
            {
                // Pin the centroid star center (node 0) when seeded from a static
                // asset — keeps the seed anchored at the berry centroid while
                // branches still drift freely. Procedural sim mode (no static seed)
                // is unaffected; node 0 there is just the first node.
                if (bPinSeedCenter && bStaticSeedBuilt && i == 0) continue;
                SkeletonNodes[i].Position += Force[i] * DeltaTime;
            }
        }
    }
}

void UReactiveSplatComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
    Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

    FReactiveSplatSceneProxy* RTProxy = static_cast<FReactiveSplatSceneProxy*>(SceneProxy);
    if (!RTProxy) return;

    // SplatGrowth/Affectors Step (c) Capsule — affector snapshot. Hoisted above
    // the IsStaticAssetMode growth-gate so affectors run every tick whenever there
    // is a proxy, regardless of bEnableGrowth / PromoteStaticSplats. Affectors are
    // peers of Vol + Skel in the SDFSource==3 union and have nothing to do with the
    // growth path; gating them behind the growth-gate was a wiring mistake. World →
    // component-local for each position so it composes cleanly with Vol / Skel
    // (both already authored in sim-local space == component-local under identity
    // actor scale). The CVar Enable master gates the whole set; null/stale entries
    // are skipped and the survivors packed contiguously. When the master is off or
    // no valid actor is bound we push an empty set (NumAffectors=0), so the shader
    // takes the no-affector path (and the FadeConform: Gated Projection fast-reject
    // re-engages). Each affector packs two entries: (originLocal.xyz, radiusFrac.w)
    // and (fwdLocal.xyz unit, trailLenFrac.w), where the fracs are CVar fraction ×
    // the actor's transform scale; the proxy scales by the smoothness reference
    // length and resolves the segment endpoints (head at the origin, tail trailing
    // behind along -forward) on the render thread. The forward axis is the affector
    // actor's +X (Affector_Length == 0 → sphere at the origin).
    {
        IConsoleManager& CM = IConsoleManager::Get();
        IConsoleVariable* CVarEnable = CM.FindConsoleVariable(TEXT("r.SplatRHI.Affector_Enable"));
        IConsoleVariable* CVarRadius = CM.FindConsoleVariable(TEXT("r.SplatRHI.Affector_Radius"));
        IConsoleVariable* CVarLength = CM.FindConsoleVariable(TEXT("r.SplatRHI.Affector_Length"));
        const bool  bCVarEnable  = CVarEnable && CVarEnable->GetInt() != 0;
        const float RadiusFrac   = CVarRadius ? CVarRadius->GetFloat() : 0.f;
        const float TrailLenFrac = CVarLength ? CVarLength->GetFloat() : 0.f;

        // AffectorActors (a–c): (originLocal.xyz, radiusFrac·scale) and
        // (fwdLocal.xyz unit, trailLenFrac·scale), resolved × Ref on the proxy.
        TArray<FVector4f, TInlineAllocator<SplatMaxAffectors>> Packed;
        TArray<FVector4f, TInlineAllocator<SplatMaxAffectors>> PackedAxis;
        // Skeletal bone capsules (d): absolute local endpoints (A.xyz, radiusAbs.w)
        // and (B.xyz, _), written straight through (no × Ref) on the proxy.
        TArray<FVector4f, TInlineAllocator<SplatMaxAffectors>> BoneA;
        TArray<FVector4f, TInlineAllocator<SplatMaxAffectors>> BoneB;
        if (bCVarEnable)
        {
            const FTransform& Xform = GetComponentTransform();
            for (const TObjectPtr<AActor>& ActorPtr : AffectorActors)
            {
                if (Packed.Num() >= SplatMaxAffectors) break;
                AActor* Actor = ActorPtr.Get();
                if (!IsValid(Actor)) continue;
                const FVector Local = Xform.InverseTransformPosition(Actor->GetActorLocation());
                const float   Scale = (float)Actor->GetActorScale3D().GetAbsMax();
                // Capsule axis = actor +X (forward), world → component-local. NoScale
                // keeps it a rotation so the direction stays unit; the proxy puts the
                // head at the origin and trails the tail back along -forward by the
                // length. GetSafeNormal guards a degenerate transform.
                const FVector Fwd = Xform.InverseTransformVectorNoScale(Actor->GetActorForwardVector()).GetSafeNormal();
                Packed.Emplace((float)Local.X, (float)Local.Y, (float)Local.Z, RadiusFrac * Scale);
                PackedAxis.Emplace((float)Fwd.X, (float)Fwd.Y, (float)Fwd.Z, TrailLenFrac * Scale);
            }

            // SplatGrowth/Affectors Step (d) Skeletal Bridge — auto-discover the
            // registered skeletal characters from the per-world registry and append
            // their bone capsules into the remaining slot budget. Endpoints come back
            // in world space; transform to component-local so they compose with the
            // AffectorActors entries and the Vol / Skel operands. Per character is
            // atomic: a character is included only if all of its capsules fit the
            // remaining budget, so none is ever half-packed (overflow drops whole
            // characters in registry order). The radius is absolute world cm — passed
            // through untouched (the proxy does NOT × Ref it).
            if (UWorld* World = GetWorld())
            {
                if (USplatSkeletalAffectorSubsystem* Sub = World->GetSubsystem<USplatSkeletalAffectorSubsystem>())
                {
                    TArray<FVector> WA, WB;
                    TArray<float>   WR;
                    for (USplatSkeletalAffectorComponent* SkelAff : Sub->GetComponents())
                    {
                        const int32 Remaining = SplatMaxAffectors - (Packed.Num() + BoneA.Num());
                        if (Remaining <= 0) break;
                        WA.Reset(); WB.Reset(); WR.Reset();
                        SkelAff->AppendWorldCapsules(WA, WB, WR);
                        if (WA.Num() == 0 || WA.Num() > Remaining) continue;  // atomic: whole character or skip
                        for (int32 j = 0; j < WA.Num(); ++j)
                        {
                            const FVector LA = Xform.InverseTransformPosition(WA[j]);
                            const FVector LB = Xform.InverseTransformPosition(WB[j]);
                            BoneA.Emplace((float)LA.X, (float)LA.Y, (float)LA.Z, WR[j]);
                            BoneB.Emplace((float)LB.X, (float)LB.Y, (float)LB.Z, 0.f);
                        }
                    }
                }
            }
        }

        ENQUEUE_RENDER_COMMAND(SplatRHI_UpdateAffectors)(
            [RTProxy, Packed = MoveTemp(Packed), PackedAxis = MoveTemp(PackedAxis),
             BoneA = MoveTemp(BoneA), BoneB = MoveTemp(BoneB)](FRHICommandListImmediate&)
            {
                RTProxy->SetAffectors_RT(Packed, PackedAxis, BoneA, BoneB);
            });
    }

    // PLY-import diversion: when a static asset drives the splats, the sim pipeline is
    // normally inert. EXCEPTION (SplatGrowth/FadeConform act 3 — branch-out): a *promoted*
    // static asset with growth enabled falls through to the full growth path below, so
    // the berry can branch out. The grown skeleton MUST be pushed every frame or
    // RepulsionCS projects splats onto a frozen skeleton; the reserve drain safely
    // no-ops (static proxies have zero reserve slots, ActivateReserves_RT early-returns).
    if (IsStaticAssetMode())
    {
        IConsoleVariable* CVarPromote =
            IConsoleManager::Get().FindConsoleVariable(TEXT("r.SplatRHI.ConvexHullTest_PromoteStaticSplats"));
        const bool bPromoted = CVarPromote && CVarPromote->GetInt() != 0;
        if (!(bEnableGrowth && bPromoted))
        {
            // Inert static path. Debug HUD still surfaces here — under PromoteStaticSplats
            // every loaded splat is active (no dormant reserve), so the count is NumSplats.
            if (bDrawCountHUD && GEngine)
            {
                const uint32 DropCount = RTProxy->GetLastDropCount();
                const FString Msg = FString::Printf(
                    TEXT("SplatRHI (static)  |  Active: %d  |  Drops/frame: %u"),
                    NumSplats, DropCount);
                GEngine->AddOnScreenDebugMessage((int32)(UPTRINT)this, 0.0f, FColor::Cyan, Msg);
            }
            return;
        }
        // First static-growth tick: replace whatever skeleton is loaded (the default Y
        // sits outside the berry) with a centroid star buried inside it. Then fall
        // through to the growth + skeleton-push path below.
        if (!bStaticSeedBuilt)
        {
            ResetSkeletonToCentroidStar();
            bStaticSeedBuilt = true;
        }
    }

    ++FrameCounter;  // bump regardless of bEnableGrowth so resumed growth de-syncs from prior phase

    if (bEnableGrowth)
    {
        TickGrowth_CPU(DeltaTime);
    }

    // Pack the skeleton edges into a GPU-friendly layout (two float4 per edge:
    // (A.xyz, ThicknessMultiplier) + (B.xyz, _padding)) and ship to the render
    // thread. Cheap at expected edge counts (<1000); push every tick to keep the
    // architecture honest for Phase 4 step 3+ growth-rule iteration where edges
    // mutate continuously. RTProxy was captured at the top of TickComponent.
    const int32 NumEdges = SkeletonEdges.Num();
    TArray<FVector4f> PackedA;
    TArray<FVector4f> PackedB;
    PackedA.Reserve(NumEdges);
    PackedB.Reserve(NumEdges);
    for (const FSplatSkeletonEdge& E : SkeletonEdges)
    {
        const bool bValidA = SkeletonNodes.IsValidIndex(E.NodeA);
        const bool bValidB = SkeletonNodes.IsValidIndex(E.NodeB);
        if (!bValidA || !bValidB) continue;
        const FVector A = SkeletonNodes[E.NodeA].Position;
        const FVector B = SkeletonNodes[E.NodeB].Position;
        PackedA.Add(FVector4f((float)A.X, (float)A.Y, (float)A.Z, E.ThicknessMultiplier));
        PackedB.Add(FVector4f((float)B.X, (float)B.Y, (float)B.Z, 0.0f));
    }

    // Build BVH on the game thread alongside the edge pack. Cheap at expected
    // edge counts (<10k); ships to the render thread with the skeleton in the
    // same render command so they update atomically.
    TArray<FVector4f> BVHNodes;
    if (bUseEdgeBVH)
    {
        BuildEdgeBVH(BVHNodes);
    }

    // Phase 4.4.4 — pack node positions for the density-readback / chemotactic-bias path.
    TArray<FVector4f> NodePositions;
    NodePositions.Reserve(SkeletonNodes.Num());
    for (const FSplatSkeletonNode& N : SkeletonNodes)
    {
        NodePositions.Add(FVector4f((float)N.Position.X, (float)N.Position.Y, (float)N.Position.Z, 0.0f));
    }

    ENQUEUE_RENDER_COMMAND(SplatRHI_UpdateSkeleton)(
        [RTProxy, PackedA = MoveTemp(PackedA), PackedB = MoveTemp(PackedB),
         BVH = MoveTemp(BVHNodes), Nodes = MoveTemp(NodePositions)](FRHICommandListImmediate& RHICmdList)
        {
            RTProxy->SetSkeleton_RT(RHICmdList, PackedA, PackedB);
            RTProxy->SetEdgeBVH_RT(RHICmdList, BVH);
            RTProxy->SetNodePositions_RT(RHICmdList, Nodes);
        });

    // Phase 4.4.2 reserve-pool — drain pending activations to the render thread.
    // act-5 throttle: r.SplatRHI.ReserveActivationRate caps how many queued reserve
    // splats commit per tick so a burst of new edges drips onto the front at a steady
    // rate instead of flooding in one frame. <= 0 = original drain-all burst.
    if (PendingReserveActivations.Num() > 0)
    {
        const float Rate = CVarSplatRHIReserveActivationRate.GetValueOnGameThread();
        int32 NumToShip;
        if (Rate <= 0.0f)
        {
            // Throttle disabled — drain the whole backlog this tick (original burst).
            NumToShip = PendingReserveActivations.Num();
            ReserveActivationCarry = 0.0f;
        }
        else
        {
            // Accumulate a fractional per-tick budget so low rates aren't quantized up
            // to the framerate (e.g. 50/sec at 120 fps must not become 120/sec).
            ReserveActivationCarry += Rate * DeltaTime;
            NumToShip = (int32)ReserveActivationCarry;
            ReserveActivationCarry -= (float)NumToShip;
            NumToShip = FMath::Min(NumToShip, PendingReserveActivations.Num());
        }

        if (NumToShip > 0)
        {
            // FIFO: ship the oldest NumToShip queued activations, keep the remainder for
            // later ticks. Backlog depth is bounded (~MaxSkeletonNodes * ReserveSplatsPerNewEdge),
            // so the front-removal shift is cheap — no cursor needed.
            TArray<FBranchActivation> Batch(PendingReserveActivations.GetData(), NumToShip);
            PendingReserveActivations.RemoveAt(0, NumToShip, EAllowShrinking::No);
            ENQUEUE_RENDER_COMMAND(SplatRHI_ActivateReserves)(
                [RTProxy, Activations = MoveTemp(Batch)](FRHICommandListImmediate& RHICmdList)
                {
                    RTProxy->ActivateReserves_RT(RHICmdList, Activations);
                });
            // Bump CPU-side counter for HUD readout. May slightly overshoot if the
            // proxy clamps activations to remaining reserves — close enough for
            // diagnostic display.
            TotalReservesActivated = FMath::Min(TotalReservesActivated + NumToShip, NumSplats - NumInitialActive);
        }
    }

    // Phase 4.4.2 — on-screen debug HUD. Gated by bDrawCountHUD (split out from
    // bDrawSkeletonDebug 2026-05-27) so the count readout toggles independently of
    // the skeleton wireframe overlay.
    if (bDrawCountHUD && GEngine)
    {
        const int32 InitialActive = FMath::Clamp(NumInitialActive, 0, NumSplats);
        const int32 ActiveCount   = FMath::Min(InitialActive + TotalReservesActivated, NumSplats);
        const int32 DormantCount  = NumSplats - ActiveCount;
        const uint32 DropCount    = RTProxy->GetLastDropCount();
        const int32 HUDNodes      = SkeletonNodes.Num();
        const int32 HUDEdges      = SkeletonEdges.Num();
        const FString Msg = FString::Printf(
            TEXT("SplatRHI  |  Active: %d / Dormant: %d / Total: %d  |  Drops/frame: %u  |  Skeleton: %d nodes, %d edges"),
            ActiveCount, DormantCount, NumSplats, DropCount, HUDNodes, HUDEdges);
        // Unique key per component so multiple actors don't overwrite each other.
        const uint64 Key = (uint64)(UPTRINT)this;
        GEngine->AddOnScreenDebugMessage((int32)Key, 0.0f, FColor::Cyan, Msg);
    }
}

void UReactiveSplatComponent::SetBumpRadius(float NewRadius)
{
    BumpRadius = NewRadius;
    // Push to render-thread proxy without recreate. Sequencer Float Property Track
    // calls this every frame during animation; recreating the proxy each tick would
    // thrash sim state and tank perf. SceneProxy may be null between scene-proxy
    // recreates (post-Mark-Dirty); silently skip in that window — next CreateSceneProxy
    // will pick up the current UPROPERTY value via the ctor.
    if (FReactiveSplatSceneProxy* RTProxy = static_cast<FReactiveSplatSceneProxy*>(SceneProxy))
    {
        ENQUEUE_RENDER_COMMAND(SplatRHI_UpdateBumpRadius)(
            [RTProxy, NewRadius](FRHICommandListImmediate&)
            {
                RTProxy->SetBumpRadius_RT(NewRadius);
            });
    }
}

#if WITH_EDITOR
void UReactiveSplatComponent::PostEditChangeProperty(FPropertyChangedEvent& PropertyChangedEvent)
{
    Super::PostEditChangeProperty(PropertyChangedEvent);
    // Fast path for runtime-tunable properties that have a render-thread setter —
    // avoid blanket proxy recreate so editor scrubbing stays smooth and sim state
    // survives the edit. Add cases here as more properties grow setters.
    const FName Changed = PropertyChangedEvent.GetPropertyName();
    if (Changed == GET_MEMBER_NAME_CHECKED(UReactiveSplatComponent, BumpRadius))
    {
        SetBumpRadius(BumpRadius);
        return;
    }
    if (Changed == GET_MEMBER_NAME_CHECKED(UReactiveSplatComponent, bEnableGrowth))
    {
        // No proxy state to update; the bool is read on the game thread in TickComponent.
        return;
    }
    if (Changed == GET_MEMBER_NAME_CHECKED(UReactiveSplatComponent, StaticSplatAsset))
    {
        // Switching between sim and static-asset mode reshapes the proxy's buffer
        // contents — fall through to the structural-recreate path below.
    }
    // Structural / uniform-buffer-bound properties (NumSplats, NumCells, color ramps,
    // mode toggles) need a full proxy recreate to flow through CS uniforms + VF UB.
    MarkRenderStateDirty();
}
#endif