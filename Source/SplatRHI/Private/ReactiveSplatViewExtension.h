#pragma once

#include "CoreMinimal.h"
#include "SceneViewExtension.h"

class FReactiveSplatSceneProxy;

class FReactiveSplatViewExtension : public FSceneViewExtensionBase
{
public:
    FReactiveSplatViewExtension(const FAutoRegister& AutoRegister);
    
    virtual ~FReactiveSplatViewExtension() override = default;

    // ISceneViewExtension
    virtual void SetupViewFamily(FSceneViewFamily& InViewFamily) override {}
    virtual void SetupView(FSceneViewFamily& InViewFamily, FSceneView& InView) override {}
    virtual void BeginRenderViewFamily(FSceneViewFamily& InViewFamily) override {}
    virtual void PreRenderViewFamily_RenderThread(FRDGBuilder& GraphBuilder, FSceneViewFamily& InViewFamily) override;

    // Step (a) tonemap-pass callback spike for Option 3 (gamma-space RT + post-tonemap composite).
    // Gated by CVar r.SplatRHI.TonemapSpike; harmless when off. Will be replaced by the real
    // composite path once steps (b)-(g) ship.
    virtual void SubscribeToPostProcessingPass(
        EPostProcessingPass Pass,
        const FSceneView& InView,
        FPostProcessingPassDelegateArray& InOutPassCallbacks,
        bool bIsPassEnabled) override;
};

namespace ReactiveSplat
{
    // Render-thread-only registry of live splat proxies. Populated from the
    // proxy's CreateRenderThreadResources / DestroyRenderThreadResources.
    void RegisterProxy_RenderThread(FReactiveSplatSceneProxy* Proxy);
    void UnregisterProxy_RenderThread(FReactiveSplatSceneProxy* Proxy);

    // Drops the process-global SDF bake cache so the next proxy (re)create re-bakes
    // instead of adopting a cached volume. Game-thread callable — enqueues the actual
    // clear onto the render thread (the cache is render-thread-owned). Backs the
    // r.SplatRHI.SDFBake.Rebake console command.
    void DropSDFBakeCache();
}
