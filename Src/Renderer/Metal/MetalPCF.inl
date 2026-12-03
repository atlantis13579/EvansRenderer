#include <type_traits>
TextureShaderVariants<std::array<ObjCObject, 8>> PCFLibraries;
TextureShaderVariants<std::unordered_map<std::uint32_t, ObjCObject>> PCFSurfacePipelines;
TextureShaderVariants<std::unordered_map<std::uint32_t, ObjCObject>> PCFScreenPipelines;
ObjCObject PCFLibrary(std::size_t program)
{
    std::add_pointer_t<void>& library = PCFLibraries.Current()[program];
    if (library)
    {
        return library;
    }
    std::string source;
    if (!LoadTechniqueShaderSource("Metal", "PCF.metal", source, LastError))
    {
        return nullptr;
    }
    source.insert(0, "#define EVANS_PCF_PROGRAM " + std::to_string(program) + "\n");
    ObjCObject error = nullptr;
    library = Evans::Renderer::CompileCachedMetalLibrary(Device, MakeString(source.c_str()), nullptr, &error);
    if (!library)
    {
        Fail("Metal PCF shader compilation failed: " + ErrorDescription(error));
    }
    return library;
}

ObjCObject PCFSurfacePipeline(bool hdr, NSUInteger samples)
{
    const unsigned int model = static_cast<std::uint32_t>(BoundPipeline.Shading);
    constexpr std::uint32_t SampleShift = 4, HdrBit = 1u << 8, WriteBit = 1u << 9, BlendBit = 1u << 10,
                            WeightedBit = 1u << 11;
    const unsigned int key = model | (std::uint32_t(samples) << SampleShift) | (hdr ? HdrBit : 0u) |
                             (BoundPipeline.ColorWrite ? WriteBit : 0u) | (BoundPipeline.BlendEnabled ? BlendBit : 0u) |
                             (WeightedPass ? WeightedBit : 0u);
    std::add_pointer_t<void>& pipeline = PCFSurfacePipelines.Current()[key];
    if (pipeline)
    {
        return pipeline;
    }
    const std::add_pointer_t<void> library = PCFLibrary(model);
    if (!library)
    {
        return nullptr;
    }
    pipeline = CreatePipeline(PassType::Color, BoundPipeline.ColorWrite, BoundPipeline.BlendEnabled, hdr, samples,
                              WeightedPass, library);
    return pipeline;
}

ObjCObject PCFScreenPipeline(std::uint32_t program, NSUInteger samples = 1)
{
    constexpr std::uint32_t ProgramShift = 16;
    std::add_pointer_t<void>& pipeline =
        PCFScreenPipelines.Current()[(program << ProgramShift) | std::uint32_t(samples)];
    if (pipeline)
    {
        return pipeline;
    }
    const std::add_pointer_t<void> library = PCFLibrary(program);
    if (!library)
    {
        return nullptr;
    }
    const bool volume = program == 7;
    pipeline = CreateTechniquePipeline("PCF.metal", volume ? "VolumeVertexMain" : "DeferredLightingVertex",
                                       volume         ? "VolumeFragmentMain"
                                       : program == 6 ? "DeferredLightingSampleFragment"
                                                      : "DeferredLightingFragment",
                                       samples, {volume ? PixelFormatRGBA32Float : PixelFormatRGBA16Float}, false,
                                       ColorWriteMaskAll, false, library);
    return pipeline;
}

void BindPCF(ObjCObject encoder, bool enabled)
{
    constexpr NSUInteger ReceiverSlot = 6;
    const Evans::Renderer::PCFConstants constants = BuildPCFConstants(FrameShadowFilter, enabled);
    Send<void, const void*, NSUInteger, NSUInteger>(encoder, "setFragmentBytes:length:atIndex:", &constants,
                                                    sizeof(constants), ReceiverSlot);
}
void DestroyPCF()
{
    ReleaseTexturePrograms(PCFLibraries.All());
    ReleaseTexturePrograms(PCFScreenPipelines.All());
    ReleaseTexturePrograms(PCFSurfacePipelines.All());

    for (std::pair<const unsigned int, void*>& pair : PCFSurfacePipelines.Current())
    {
        ReleaseObject(pair.second);
    }
    for (std::pair<const unsigned int, void*>& pair : PCFScreenPipelines.Current())
    {
        ReleaseObject(pair.second);
    }
    PCFSurfacePipelines.Current().clear();
    PCFScreenPipelines.Current().clear();
    for (std::add_pointer_t<void>& library : PCFLibraries.Current())
    {
        ReleaseObject(library);
        library = nullptr;
    }
}
