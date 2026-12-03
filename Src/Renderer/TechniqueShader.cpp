#include "Renderer/TechniqueShader.h"
#include "Renderer/ShaderPreparationProgress.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <vector>

namespace Evans::Renderer
{
    namespace
    {
        thread_local std::size_t TextureVariant = 0;
    }
    std::size_t CurrentTextureShaderVariant() noexcept
    {
        return TextureVariant;
    }
    TextureShaderScope::TextureShaderScope(bool virtualTextures) noexcept : Previous(TextureVariant)
    {
        TextureVariant = virtualTextures ? 1 : 0;
    }
    TextureShaderScope::~TextureShaderScope()
    {
        TextureVariant = Previous;
    }

    std::size_t HdrShaderIndex(Techniques::HdrPassKind pass) noexcept
    {
        switch (pass)
        {
        case Techniques::HdrPassKind::ColorGrading:
            return 1;
        case Techniques::HdrPassKind::ToneMapping:
            return 2;
        case Techniques::HdrPassKind::FlareExtract:
        case Techniques::HdrPassKind::FlareFeatures:
        case Techniques::HdrPassKind::FlareBlurHorizontal:
        case Techniques::HdrPassKind::FlareBlurVertical:
        case Techniques::HdrPassKind::FlareComposite:
            return 3;
        default:
            return 0;
        }
    }
    const char* HdrShaderFilename(Techniques::HdrPassKind pass) noexcept
    {
        switch (pass)
        {
        case Techniques::HdrPassKind::BloomExtract:
        case Techniques::HdrPassKind::BloomBlurHorizontal:
        case Techniques::HdrPassKind::BloomBlurVertical:
        case Techniques::HdrPassKind::BloomComposite:
            return "Bloom";
        case Techniques::HdrPassKind::ColorGrading:
            return "ColorGrading";
        case Techniques::HdrPassKind::ToneMapping:
            return "ToneMapping";
        case Techniques::HdrPassKind::FlareExtract:
        case Techniques::HdrPassKind::FlareFeatures:
        case Techniques::HdrPassKind::FlareBlurHorizontal:
        case Techniques::HdrPassKind::FlareBlurVertical:
        case Techniques::HdrPassKind::FlareComposite:
            return "LensFlare";
        }
        return nullptr;
    }

    const char* PostProcessTechniqueFile(Techniques::PostProcessPassKind pass) noexcept
    {
        switch (pass)
        {
        case Techniques::PostProcessPassKind::SMAA:
            return "SMAA";
        case Techniques::PostProcessPassKind::FXAA:
            return "FXAA";
        case Techniques::PostProcessPassKind::Vignette:
            return "Vignette";
        case Techniques::PostProcessPassKind::FilmGrain:
            return "FilmGrain";
        case Techniques::PostProcessPassKind::ScreenSpaceDistortion:
            return "ScreenSpaceDistortion";
        case Techniques::PostProcessPassKind::NPR:
            return "NPR";
        case Techniques::PostProcessPassKind::Pixelation:
            return "Pixelation";
        case Techniques::PostProcessPassKind::ColorEdgeOutline:
            return "ColorEdgeOutline";
        case Techniques::PostProcessPassKind::DynamicDistortion:
            return "DynamicDistortion";
        case Techniques::PostProcessPassKind::OilPaint:
            return "OilPaint";
        case Techniques::PostProcessPassKind::Watercolor:
            return "Watercolor";
        case Techniques::PostProcessPassKind::DepthNormalOutline:
            return "DepthNormalOutline";
        case Techniques::PostProcessPassKind::Count:
            break;
        }
        return nullptr;
    }

    const char* ShadingTechniqueFile(Techniques::ShadingModel model, bool areaLights) noexcept
    {
        if (areaLights && model == Techniques::ShadingModel::PBR)
        {
            return "AreaLights";
        }
        switch (model)
        {
        case Techniques::ShadingModel::Phong:
            return "Phong";
        case Techniques::ShadingModel::Flat:
            return "Flat";
        case Techniques::ShadingModel::Gouraud:
            return "Gouraud";
        case Techniques::ShadingModel::PBR:
            return "PBR";
        case Techniques::ShadingModel::Toon:
            return "Toon";
        }
        return nullptr;
    }

    namespace
    {
        bool ExpandShaderIncludes(const std::filesystem::path& root, const std::filesystem::path& path,
                                  std::vector<std::filesystem::path>& active, std::string& source, std::string& error)
        {
            const std::filesystem::path relative = path.lexically_relative(root);
            if (relative.empty() || relative.is_absolute() || *relative.begin() == "..")
            {
                error = "Shader includes must stay inside their backend: " + path.string();
                return false;
            }
            if (std::find(active.begin(), active.end(), path) != active.end())
            {
                error = "Cyclic shader include: " + path.string();
                return false;
            }
            std::ifstream stream(path, std::ios::binary);
            if (!stream)
            {
                error = "Cannot read shader source: " + path.string();
                return false;
            }
            const std::string text{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
            if (text.empty())
            {
                error = "Shader source is empty: " + path.string();
                return false;
            }
            active.push_back(path);
            std::istringstream lines(text);
            std::string line;
            bool success = true;
            while (std::getline(lines, line))
            {
                unsigned long long at = line.find_first_not_of(" \t");
                if (at != std::string::npos && line[at] == '#')
                {
                    at = line.find_first_not_of(" \t", at + 1);
                    if (at != std::string::npos && line.compare(at, 7, "include") == 0)
                    {
                        at = line.find_first_not_of(" \t", at + 7);
                        if (at != std::string::npos && line[at] == '"')
                        {
                            const unsigned long long end = line.find('"', at + 1);
                            if (end == std::string::npos)
                            {
                                error = "Unterminated shader include in " + path.string();
                                success = false;
                                break;
                            }
                            const std::string include = line.substr(at + 1, end - at - 1);
                            const std::filesystem::path includedPath =
                                (path.parent_path() / include).lexically_normal();
                            source += "// Begin include: " + include + '\n';
                            if (!ExpandShaderIncludes(root, includedPath, active, source, error))
                            {
                                success = false;
                                break;
                            }
                            source += "// End include: " + include + '\n';
                            continue;
                        }
                    }
                }
                // Preserve #version ordering and native system includes such as metal_stdlib.
                source += line;
                source += '\n';
            }
            active.pop_back();
            return success;
        }
    } // namespace

    bool LoadTechniqueShaderSource(const char* api, const char* techniqueFile, std::string& source, std::string& error)
    {
        source.clear();
        error.clear();
#if defined(EVANS_SHADER_SOURCE_DIRECTORY)
        const std::filesystem::path shaders = EVANS_SHADER_SOURCE_DIRECTORY;
#else
        const std::filesystem::path shaders = std::filesystem::path(__FILE__).parent_path().parent_path() / "Shaders";
#endif
        const std::filesystem::path root = std::filesystem::absolute(shaders / api).lexically_normal();
        const std::filesystem::path path = (root / techniqueFile).lexically_normal();
        std::vector<std::filesystem::path> active;
        // Expand only backend-local quoted includes before hashing the source.
        // Changes to a shared module therefore invalidate every consuming shader cache entry.
        if (!ExpandShaderIncludes(root, path, active, source, error))
        {
            source.clear();
            return false;
        }
        const unsigned long long sampling = source.find("// Begin include: TextureSampling.");
        if (sampling != std::string::npos)
        {
            source.insert(sampling, CurrentTextureShaderVariant() ? "#define EVANS_VIRTUAL_TEXTURES 1\n"
                                                                  : "#define EVANS_VIRTUAL_TEXTURES 0\n");
        }
        ShaderPreparationScope::SourceLoaded(api, techniqueFile);
        return true;
    }
} // namespace Evans::Renderer
