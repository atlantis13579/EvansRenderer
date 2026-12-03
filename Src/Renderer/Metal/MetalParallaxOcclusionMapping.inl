TextureShaderVariants<ObjCObject> ParallaxLibrary;
TextureShaderVariants<std::unordered_map<unsigned, ObjCObject>> ParallaxPipelines;
void DestroyParallax()
{
    ReleaseTexturePrograms(ParallaxLibrary.All());
    ReleaseTexturePrograms(ParallaxPipelines.All());

    for (std::pair<const unsigned int, void*> pair : ParallaxPipelines.Current())
    {
        ReleaseObject(pair.second);
    }
    ParallaxPipelines.Current().clear();
    ReleaseObject(ParallaxLibrary.Current());
    ParallaxLibrary.Current() = nullptr;
}
ObjCObject ParallaxMaterialPipeline(unsigned samples, bool colorWrite)
{
    const unsigned key = (samples << 1) | (colorWrite ? 1u : 0u);
    const auto found = ParallaxPipelines.Current().find(key);
    if (found != ParallaxPipelines.Current().end())
    {
        return found->second;
    }
    if (!ParallaxLibrary.Current())
    {
        std::string source;
        if (!LoadTechniqueShaderSource("Metal", "ParallaxOcclusionMapping.metal", source, LastError))
        {
            return nullptr;
        }
        ObjCObject options = PositionInvariantCompileOptions(), error = nullptr;
        if (!SupportsPositionInvariance(options))
        {
            ReleaseObject(options);
            Fail("Metal POM requires position-invariance compilation");
            return nullptr;
        }
        ParallaxLibrary.Current() =
            Evans::Renderer::CompileCachedMetalLibrary(Device, MakeString(source.c_str()), options, &error);
        ReleaseObject(options);
        if (!ParallaxLibrary.Current())
        {
            Fail("Metal POM compilation failed: " + ErrorDescription(error));
            return nullptr;
        }
    }
    const std::vector<NSUInteger> formats(GBufferAttachmentCount, PixelFormatRGBA16Float);
    ObjCObject pipeline =
        CreateTechniquePipeline("ParallaxOcclusionMapping.metal", "VSMain", "PSMain", samples, formats, true,
                                colorWrite ? ColorWriteMaskAll : 0, false, ParallaxLibrary.Current());
    if (pipeline)
    {
        ParallaxPipelines.Current().emplace(key, pipeline);
    }
    return pipeline;
}
bool BindParallaxDraw()
{
    ParallaxConstants constants;
    if (!BuildParallaxConstants(BoundPipeline.Parallax, BoundPipeline.ParallaxBoundsMinimum,
                                BoundPipeline.ParallaxBoundsMaximum, constants))
    {
        return Fail("POM requires finite nonempty local object bounds");
    }
    Send<void, const void*, NSUInteger, NSUInteger>(RenderEncoder, "setFragmentBytes:length:atIndex:", &constants,
                                                    sizeof(constants), 2);
    return true;
}
