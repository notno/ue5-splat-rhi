#include "ReactiveSplatVertexFactory.h"
#include "MeshMaterialShader.h"
#include "MeshDrawShaderBindings.h"
#include "DataDrivenShaderPlatformInfo.h"
#include "MaterialDomain.h"
#include "RHIBufferInitializer.h"

IMPLEMENT_GLOBAL_SHADER_PARAMETER_STRUCT(FReactiveSplatVFParameters, "ReactiveSplatVF");

class FReactiveSplatVFShaderParameters : public FVertexFactoryShaderParameters
{
    DECLARE_TYPE_LAYOUT(FReactiveSplatVFShaderParameters, NonVirtual);
public:
    void Bind(const FShaderParameterMap& ParameterMap) {}

    void GetElementShaderBindings(
        const FSceneInterface*, const FSceneView*, const FMeshMaterialShader* Shader,
        const EVertexInputStreamType, ERHIFeatureLevel::Type,
        const FVertexFactory* InVF, const FMeshBatchElement&,
        FMeshDrawSingleShaderBindings& Bindings,
        FVertexInputStreamArray&) const
    {
        const FReactiveSplatVertexFactory* VF = static_cast<const FReactiveSplatVertexFactory*>(InVF);
        Bindings.Add(Shader->GetUniformBufferParameter<FReactiveSplatVFParameters>(), VF->GetVFUniformBuffer());
    }
};

IMPLEMENT_TYPE_LAYOUT(FReactiveSplatVFShaderParameters);
IMPLEMENT_VERTEX_FACTORY_PARAMETER_TYPE(FReactiveSplatVertexFactory, SF_Vertex, FReactiveSplatVFShaderParameters);
IMPLEMENT_VERTEX_FACTORY_TYPE(FReactiveSplatVertexFactory,
    "/SplatRHI/Private/ReactiveSplatVertexFactory.ush",
    EVertexFactoryFlags::UsedWithMaterials
    | EVertexFactoryFlags::SupportsDynamicLighting
    | EVertexFactoryFlags::SupportsPrimitiveIdStream
    | EVertexFactoryFlags::SupportsCachingMeshDrawCommands
    | EVertexFactoryFlags::SupportsRayTracing);

bool FReactiveSplatVertexFactory::ShouldCompilePermutation(const FVertexFactoryShaderPermutationParameters& P)
{
    // H6-7 VSM diagnostic: widen compile gate. Previous gate required manual
    // vertex fetch — wrong, this VF uses a vertex stream. Gate was excluding
    // shadow-depth shader permutations on platforms where the check failed.
    return P.MaterialParameters.MaterialDomain == EMaterialDomain::MD_Surface;
}

void FReactiveSplatVertexFactory::ModifyCompilationEnvironment(const FVertexFactoryShaderPermutationParameters&, FShaderCompilerEnvironment& Env)
{
    Env.SetDefine(TEXT("VF_REACTIVE_SPLAT"), TEXT("1"));
}

void FReactiveSplatVertexFactory::InitRHI(FRHICommandListBase& RHICmdList)
{
    FVertexFactory::InitRHI(RHICmdList);
}

void FReactiveSplatVertexFactory::ReleaseRHI()
{
    UniformBuffer.SafeRelease();
    FVertexFactory::ReleaseRHI();
}

void FReactiveSplatVertexFactory::SetParameters(FRHICommandListBase& RHICmdList,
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
    FLinearColor InNeighborColorHigh)
{
    QuadCornerStream.VertexBuffer = InQuadVB;
    QuadCornerStream.Offset = 0;
    QuadCornerStream.Stride = sizeof(float) * 2;
    QuadCornerStream.StreamOffset = 0;
    QuadCornerStream.Type = EVertexElementType::VET_Float2;
    QuadCornerStream.VertexStreamUsage = EVertexStreamUsage::Default;

    check(Streams.Num() == 0);
    FVertexDeclarationElementList Elements;
    Elements.Add(AccessStreamComponent(QuadCornerStream, 0, EVertexInputStreamType::Default));
    InitDeclaration(Elements, EVertexInputStreamType::Default);

    FReactiveSplatVFParameters Params;
    Params.SplatPositions          = InPositionsSRV;
    Params.SplatSurfaceNormals     = InSurfaceNormalsSRV;
    Params.SplatNeighborCounts     = InNeighborCountsSRV;
    Params.SplatCustomData         = InCustomDataSRV;
    Params.SplatVisibleIndices     = InVisibleIndicesSRV;
    Params.SplatProjectedData      = InProjectedDataSRV;
    Params.SplatColorEvaluated     = InColorEvaluatedSRV;
    Params.SplatScale              = InSplatScale;
    Params.SplatAlphaThreshold     = InSplatAlphaThreshold;
    Params.OrientToSurface         = InOrientToSurface ? 1u : 0u;
    Params.ColorFromNeighborCount  = InColorFromNeighborCount ? 1u : 0u;
    Params.StaticAssetMode         = InStaticAssetMode ? 1u : 0u;
    Params.StaticPipelineMode      = InStaticPipelineMode ? 1u : 0u;
    Params.NumCustomDataFloats     = InNumCustomDataFloats;
    Params.NeighborTargetCount     = InNeighborTargetCount;
    Params.NeighborColorLow        = InNeighborColorLow;
    Params.NeighborColorHigh       = InNeighborColorHigh;
    UniformBuffer = FReactiveSplatVFParametersRef::CreateUniformBufferImmediate(Params, UniformBuffer_MultiFrame);
}

// ---------------------------------------------------------------------------
// Shared quad VB / IB
// ---------------------------------------------------------------------------

void FSplatQuadVertexBuffer::InitRHI(FRHICommandListBase& RHICmdList)
{
    const FVector2f Corners[4] = {
        FVector2f(-1.f, -1.f),
        FVector2f( 1.f, -1.f),
        FVector2f( 1.f,  1.f),
        FVector2f(-1.f,  1.f),
    };
    const FRHIBufferCreateDesc Desc =
        FRHIBufferCreateDesc::Create(TEXT("SplatQuadVB"), sizeof(Corners), sizeof(FVector2f),
            EBufferUsageFlags::VertexBuffer | EBufferUsageFlags::Static)
        .SetInitActionInitializer()
        .DetermineInitialState();
    FRHIBufferInitializer Init = RHICmdList.CreateBufferInitializer(Desc);
    Init.WriteData(Corners, sizeof(Corners));
    VertexBufferRHI = Init.Finalize();
}

void FSplatQuadIndexBuffer::InitRHI(FRHICommandListBase& RHICmdList)
{
    const uint16 Indices[6] = { 0, 1, 2, 0, 2, 3 };
    const FRHIBufferCreateDesc Desc =
        FRHIBufferCreateDesc::Create(TEXT("SplatQuadIB"), sizeof(Indices), sizeof(uint16),
            EBufferUsageFlags::IndexBuffer | EBufferUsageFlags::Static)
        .SetInitActionInitializer()
        .DetermineInitialState();
    FRHIBufferInitializer Init = RHICmdList.CreateBufferInitializer(Desc);
    Init.WriteData(Indices, sizeof(Indices));
    IndexBufferRHI = Init.Finalize();
}

TGlobalResource<FSplatQuadVertexBuffer> GSplatQuadVB;
TGlobalResource<FSplatQuadIndexBuffer> GSplatQuadIB;
