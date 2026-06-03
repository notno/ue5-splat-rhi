#include "SplatRHI.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "ShaderCore.h"
#include "HAL/IConsoleManager.h"
#include "UObject/UObjectIterator.h"
#include "ReactiveSplatComponent.h"
#include "ReactiveSplatSceneProxy.h"
#include "ReactiveSplatViewExtension.h"
#include "RenderingThread.h"
#include "Containers/Ticker.h"

#define LOCTEXT_NAMESPACE "FSplatRHIModule"

// SplatGrowth/FadeConform — the sphere-union SDF volume is baked at proxy creation,
// gated on the SphereUnion_* CVars' values at that moment. Flipping them after the
// proxy exists is otherwise a no-op (the classic "twisted manifold" first-light trap,
// where SDFSource silently falls back to the skeleton). Recreating a static-asset proxy
// re-bakes its volume — no manual RespawnSplats.
//
// Debounced: each bake-CVar change is a ~25k-edge / 1.7M-voxel re-bake, and scrubbing a
// slider in the CVar panel pushes a change every frame of the drag — a per-frame re-bake
// storm that sat right under the GPU watchdog ceiling (DXGI_DEVICE_HUNG). So a change no
// longer recreates immediately; it arms a trailing timer and recreates once the slider has
// been quiet for r.SplatRHI.SphereUnion_RebakeDebounce seconds. Set the CVar to 0 to
// restore the old immediate behavior (e.g. scripted one-shot sets).
static TAutoConsoleVariable<float> CVarSplatRHIRebakeDebounce(
	TEXT("r.SplatRHI.SphereUnion_RebakeDebounce"),
	0.2f,
	TEXT("Seconds of slider quiet before a bake-CVar change re-bakes the sphere-union ")
	TEXT("volume. Coalesces a slider drag into one re-bake instead of one per frame. 0 = immediate."),
	ECVF_Default);

// The actual work — recreate every live static-asset proxy, re-running the bake.
static void SplatRHIRecreateStaticAssetProxiesNow()
{
	for (TObjectIterator<UReactiveSplatComponent> It; It; ++It)
	{
		UReactiveSplatComponent* Comp = *It;
		if (IsValid(Comp) && !Comp->IsTemplate() && Comp->IsStaticAssetMode())
		{
			Comp->MarkRenderStateDirty();
		}
	}
}

// Manual SDF re-bake trigger. The bake is process-global-cached by fingerprint, so
// identical inputs never re-bake on their own — that cache is what makes PIE re-entry
// instant. A bake-CVar change (VolumeRes/Bevel) already re-bakes via the fingerprint
// changing; this command forces a re-bake with NO input change by dropping the cache
// first, so the recreate misses instead of re-adopting the cached volume. Reuses the
// same static-asset proxy recreate as the bake-CVar path, so it also reallocates the
// volume (handles a VolumeRes change) and re-runs CPU decimation + BVH — same cost as
// a PIE entry. For a lighter same-resolution GPU-only re-bake we'd re-arm in place; not
// what was asked for here.
static FAutoConsoleCommand GSplatRHISDFBakeRebakeCmd(
	TEXT("r.SplatRHI.SDFBake.Rebake"),
	TEXT("Drop the global SDF bake cache and force all active reactive-splat components to re-bake their SDF volume next frame."),
	FConsoleCommandDelegate::CreateLambda([]()
	{
		if (!IsInGameThread())
		{
			return;  // MarkRenderStateDirty is game-thread only; console commands fire on the game thread.
		}
		// Drop first (enqueues onto the render thread now), then recreate (its render
		// commands are deferred to end-of-frame), so the cache is empty when the
		// recreated proxies look up their fingerprint and they re-bake.
		ReactiveSplat::DropSDFBakeCache();
		SplatRHIRecreateStaticAssetProxiesNow();
	}));

// Debounce state. Game-thread only — the core ticker fires on the game thread, and bake-
// CVar change callbacks arrive on the game thread, so no synchronization is needed.
static bool                       GSplatRHIRebakePending = false;
static double                     GSplatRHIRebakeDueTime = 0.0;
static FTSTicker::FDelegateHandle GSplatRHIRebakeTickerHandle;

// Bake-CVar change callback — arms (or extends) a trailing-debounce timer instead of
// recreating immediately, so a continuous slider drag coalesces into a single re-bake
// fired once the value has settled. The final value always wins: each change pushes the
// due time out, and the one-shot ticker fires after the last change + the debounce window.
static void SplatRHIRecreateStaticAssetProxies(IConsoleVariable*)
{
	if (!IsInGameThread())
	{
		return;  // MarkRenderStateDirty is game-thread only; console sets are game-thread.
	}

	const float Interval = FMath::Max(0.f, CVarSplatRHIRebakeDebounce.GetValueOnGameThread());
	if (Interval <= 0.f)
	{
		SplatRHIRecreateStaticAssetProxiesNow();  // immediate path (debounce disabled)
		return;
	}

	GSplatRHIRebakeDueTime = FPlatformTime::Seconds() + Interval;
	if (!GSplatRHIRebakePending)
	{
		GSplatRHIRebakePending = true;
		GSplatRHIRebakeTickerHandle = FTSTicker::GetCoreTicker().AddTicker(
			FTickerDelegate::CreateLambda([](float) -> bool
			{
				// Poll each frame until the slider has been quiet past the due time.
				if (FPlatformTime::Seconds() < GSplatRHIRebakeDueTime)
				{
					return true;  // keep waiting (reschedule)
				}
				GSplatRHIRebakePending = false;
				SplatRHIRecreateStaticAssetProxiesNow();
				return false;  // one-shot: stop the ticker
			}),
			0.0f);  // poll every frame while pending
	}
}

// Smooth-min K split (see docs/adr/0001-split-smoothmink-into-three-roles.md).
// JointsSmoothness and ProjectionBandWidth are LIVE (no re-bake required), so their
// CVar change callbacks just push the new × PLY size fraction into the proxy via a
// render command — much cheaper than the bake-CVar recreate-proxy path. Bevel stays
// on BakeCVarNames because it's a bake-time input.
enum class ESplatRHILiveSmoothness : uint8 { Joints, ProjectionBand };

template<ESplatRHILiveSmoothness Role>
static void SplatRHIPushLiveSmoothness(IConsoleVariable* CVar)
{
	if (!IsInGameThread() || !CVar)
	{
		return;
	}
	const float Frac = CVar->GetFloat();
	for (TObjectIterator<UReactiveSplatComponent> It; It; ++It)
	{
		UReactiveSplatComponent* Comp = *It;
		if (!IsValid(Comp) || Comp->IsTemplate()) { continue; }
		FReactiveSplatSceneProxy* Proxy = static_cast<FReactiveSplatSceneProxy*>(Comp->SceneProxy);
		if (!Proxy) { continue; }
		ENQUEUE_RENDER_COMMAND(SplatRHI_PushLiveSmoothness)(
			[Proxy, Frac](FRHICommandListImmediate&)
			{
				if constexpr (Role == ESplatRHILiveSmoothness::Joints)
				{
					Proxy->SetJointsSmoothnessFromCVarFraction_RT(Frac);
				}
				else
				{
					Proxy->SetProjectionBandWidthFromCVarFraction_RT(Frac);
				}
			});
	}
}

void FSplatRHIModule::StartupModule()
{
	const FString PluginShaderDir = FPaths::Combine(
		IPluginManager::Get().FindPlugin(TEXT("SplatRHI"))->GetBaseDir(),
		TEXT("Shaders"));
	AddShaderSourceDirectoryMapping(TEXT("/SplatRHI"), PluginShaderDir);

	UE_LOG(LogTemp, Display, TEXT("SplatRHI: shader dir mapped to %s"), *PluginShaderDir);

	// Re-bake the sphere-union volume when its inputs change at runtime. These all
	// feed the create-time bake (ReactiveSplatSceneProxy.cpp); without a recreate,
	// editing them mid-run does nothing.
	static const TCHAR* BakeCVarNames[] = {
		TEXT("r.SplatRHI.SphereUnionTest"),
		TEXT("r.SplatRHI.SphereUnion_ConstantRadius"),
		TEXT("r.SplatRHI.SphereUnion_BevelSmoothness"),
		TEXT("r.SplatRHI.SphereUnion_RadiusMode"),
		TEXT("r.SplatRHI.SphereUnion_RadiusScale"),
		TEXT("r.SplatRHI.SphereUnion_RadiusMax"),
		TEXT("r.SplatRHI.SphereUnion_GridDiv"),
		TEXT("r.SplatRHI.SphereUnion_VolumeRes"),
		TEXT("r.SplatRHI.SphereUnion_Decimate"),
		TEXT("r.SplatRHI.SphereUnion_DecimateRes"),
	};
	const FConsoleVariableDelegate Cb =
		FConsoleVariableDelegate::CreateStatic(&SplatRHIRecreateStaticAssetProxies);
	for (const TCHAR* Name : BakeCVarNames)
	{
		if (IConsoleVariable* CVar = IConsoleManager::Get().FindConsoleVariable(Name))
		{
			CVar->SetOnChangedCallback(Cb);
		}
	}

	// Live smin K's — no re-bake, just push the new × PLY size fraction to every
	// proxy's SimParams. See ADR-0001.
	if (IConsoleVariable* JointsCVar = IConsoleManager::Get().FindConsoleVariable(TEXT("r.SplatRHI.JointsSmoothness")))
	{
		JointsCVar->SetOnChangedCallback(FConsoleVariableDelegate::CreateStatic(
			&SplatRHIPushLiveSmoothness<ESplatRHILiveSmoothness::Joints>));
	}
	if (IConsoleVariable* ProjBandCVar = IConsoleManager::Get().FindConsoleVariable(TEXT("r.SplatRHI.ProjectionBandWidth")))
	{
		ProjBandCVar->SetOnChangedCallback(FConsoleVariableDelegate::CreateStatic(
			&SplatRHIPushLiveSmoothness<ESplatRHILiveSmoothness::ProjectionBand>));
	}
}

void FSplatRHIModule::ShutdownModule()
{
	// Cancel a pending debounced re-bake so the ticker doesn't fire into a torn-down module.
	if (GSplatRHIRebakePending && GSplatRHIRebakeTickerHandle.IsValid())
	{
		FTSTicker::GetCoreTicker().RemoveTicker(GSplatRHIRebakeTickerHandle);
		GSplatRHIRebakePending = false;
	}
}

IMPLEMENT_MODULE(FSplatRHIModule, SplatRHI);