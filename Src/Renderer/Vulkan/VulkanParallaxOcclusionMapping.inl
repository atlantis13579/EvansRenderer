// Material images use the ordinary immutable-per-draw descriptor set. The
// height block is a native push snapshot, so no later object can overwrite it.
TextureShaderVariants<std::array<VkShaderModule, 2>> ParallaxModules;
void DestroyParallax()
{
    DestroyTextureHandles(ParallaxModules.All(), true);

    for (unsigned long long& module : ParallaxModules.Current())
    {
        if (module && DestroyShaderModuleFunction)
        {
            DestroyShaderModuleFunction(Device, module, nullptr);
        }
        module = 0;
    }
}
bool EnsureParallax()
{
    for (std::size_t stage = 0; stage < ParallaxModules.Current().size(); ++stage)
    {
        if (!ParallaxModules.Current()[stage] &&
            !CreateVulkanShaderModule(Device, CreateShaderModuleFunction, VulkanParallaxOcclusionShaders[stage],
                                      ParallaxModules.Current()[stage], LastError))
        {
            return false;
        }
    }
    return true;
}
bool BindParallaxDraw()
{
    ParallaxConstants constants;
    if (!BuildParallaxConstants(BoundPipeline.Parallax, BoundPipeline.ParallaxBoundsMinimum,
                                BoundPipeline.ParallaxBoundsMaximum, constants))
    {
        return Fail("POM requires finite nonempty local object bounds");
    }
    CmdPushConstants(CommandBuffer, PipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(constants), &constants);
    return true;
}
