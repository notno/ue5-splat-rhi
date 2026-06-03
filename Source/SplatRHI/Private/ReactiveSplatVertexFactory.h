#pragma once

#include "CoreMinimal.h"
#include "VertexFactory.h"
#include "RenderResource.h"
#include "RHIResources.h"
#include "ShaderParameterMacros.h"

// Uniform buffer holding the splat-position SRV; bound per-VF.
BEGIN_GLOBAL_SHADER_PARAMETER_STRUCT(FReactiveSplatVFParameters, )
    SHADER_PARAMETER_SRV(Buffer<float4>, SplatPositions)
    SHADER_PARAMETER_SRV(Buffer<float4>, SplatSurfaceNormals)
    SHADER_PARAMETER_SRV(Buffer<float>,  SplatNeighborCounts)
    SHADER_PARAMETER_SRV(Buffer<float>,  SplatCustomData)
    SHADER_PARAMETER_SRV(Buffer<uint>,   SplatVisibleIndices)
    SHADER_PARAMETER_SRV(Buffer<float>,  SplatProjectedData)
    SHADER_PARAMETER_SRV(Buffer<float>,  SplatColorEvaluated)   // SH color: SH-evaluated RGB
    SHADER_PARAMETER(float,        SplatScale)
    SHADER_PARAMETER(float,        SplatAlphaThreshold)
    SHADER_PARAMETER(uint32,       OrientToSurface)
    SHADER_PARAMETER(uint32,       ColorFromNeighborCount)
    SHADER_PARAMETER(uint32,       StaticAssetMode)
    SHADER_PARAMETER(uint32,       StaticPipelineMode)
    SHADER_PARAMETER(uint32,       NumCustomDataFloats)
    SHADER_PARAMETER(float,        NeighborTargetCount)
    SHADER_PARAMETER(FLinearColor, NeighborColorLow)
    SHADER_PARAMETER(FLinearColor, NeighborColorHigh)
END_GLOBAL_SHADER_PARAMETER_STRUCT()
typedef TUniformBufferRef<FReactiveSplatVFParameters> FReactiveSplatVFParametersRef;

class FReactiveSplatVertexFactory : public FVertexFactory
{
    DECLARE_VERTEX_FACTORY_TYPE(FReactiveSplatVertexFactory);

public:
    FReactiveSplatVertexFactory(ERHIFeatureLevel::Type InFeatureLevel)
        : FVertexFactory(InFeatureLevel)
    {}

    virtual void InitRHI(FRHICommandListBase& RHICmdList) override;
    virtual void ReleaseRHI() override;

    static bool ShouldCompilePermutation(const FVertexFactoryShaderPermutationParameters& Params);
    static void ModifyCompilationEnvironment(const FVertexFactoryShaderPermutationParameters& Params, FShaderCompilerEnvironment& OutEnvironment);

    void SetParameters(FRHICommandListBase& RHICmdList,
        FRHIShaderResourceView* InPositionsSRV,
        FRHIShaderResourceView* InSurfaceNormalsSRV,
        FRHIShaderResourceView* InNeighborCountsSRV,
        FRHIShaderResourceView* InCustomDataSRV,
        FRHIShaderResourceView* InVisibleIndicesSRV,
        FRHIShaderResourceView* InProjectedDataSRV,
        FRHIShaderResourceView* InColorEvaluatedSRV,
        FVertexBuffer* InQuadVB,
        float InSplatScale,
        float InSplatAlphaThreshold,
        bool InOrientToSurface,
        bool InColorFromNeighborCount,
        bool InStaticAssetMode,
        bool InStaticPipelineMode,
        uint32 InNumCustomDataFloats,
        float InNeighborTargetCount,
        FLinearColor InNeighborColorLow,
        FLinearColor InNeighborColorHigh);

    const FUniformBufferRHIRef& GetVFUniformBuffer() const { return UniformBuffer; }

private:
    FVertexStreamComponent QuadCornerStream;
    FUniformBufferRHIRef UniformBuffer;
};

// Shared 4-corner quad VB (positions in unit billboard space).
class FSplatQuadVertexBuffer : public FVertexBuffer
{
public:
    virtual void InitRHI(FRHICommandListBase& RHICmdList) override;
};

// Shared 6-index IB.
class FSplatQuadIndexBuffer : public FIndexBuffer
{
public:
    virtual void InitRHI(FRHICommandListBase& RHICmdList) override;
};

extern TGlobalResource<FSplatQuadVertexBuffer> GSplatQuadVB;
extern TGlobalResource<FSplatQuadIndexBuffer> GSplatQuadIB;
