#include "Renderer/Types.h"
#include "Renderer/DX12/DXILShaderCache.h"
#include "Renderer/DX12/DX12PipelineCache.h"
#include "Techniques/LightRange.h"
#include "Renderer/DX12/DxrRayTracingRHI.h"

#include "Renderer/RayTracing/RayTracingBackendCommon.h"
#include "Renderer/DX12/DxrTransportScene.h"
#include "Renderer/DX12/DxrTransportContract.h"
#include "Renderer/TechniqueShader.h"
#include <type_traits>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <Windows.h>
#include <d3d12.h>
#include <dxcapi.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif

namespace Evans
{
    namespace RayTracing
    {
        namespace
        {
#if defined(_WIN32)
            using Microsoft::WRL::ComPtr;

            constexpr std::uint32_t SphereLatitudeSegments = 12u;
            constexpr std::uint32_t SphereLongitudeSegments = 24u;
            constexpr std::uint64_t SphereTriangleCount =
                static_cast<std::uint64_t>(SphereLongitudeSegments) * (SphereLatitudeSegments - 1u) * 2u;
            constexpr DWORD GpuWaitTimeoutMilliseconds = 5000;

            constexpr uint64_t AlignUp(uint64_t value, uint64_t alignment)
            {
                return (value + alignment - 1) & ~(alignment - 1);
            }

            struct DynamicModule
            {
                DynamicModule() = default;
                ~DynamicModule()
                {
                    if (Handle)
                    {
                        FreeLibrary(Handle);
                    }
                }

                DynamicModule(const DynamicModule&) = delete;
                DynamicModule& operator=(const DynamicModule&) = delete;

                bool Load(const wchar_t* name)
                {
                    Handle = LoadLibraryW(name);
                    return Handle != nullptr;
                }

                template <typename Function> Function Get(const char* name) const
                {
                    return reinterpret_cast<Function>(GetProcAddress(Handle, name));
                }

                HMODULE Handle = nullptr;
            };

            struct EventHandle
            {
                ~EventHandle()
                {
                    if (Handle)
                    {
                        CloseHandle(Handle);
                    }
                }

                EventHandle(const EventHandle&) = delete;
                EventHandle& operator=(const EventHandle&) = delete;
                EventHandle() = default;

                HANDLE Handle = nullptr;
            };

            using GpuVertex = Renderer::Float4;
            using GpuTriangle = Renderer::RaySceneTriangle;
            using GpuMaterial = DxrSurfaceMaterial;
            using GpuLight = Renderer::ShaderLight;

            bool IsFinite(const Float3& value)
            {
                return std::isfinite(value.X) && std::isfinite(value.Y) && std::isfinite(value.Z);
            }

            bool IsNonNegative(const Float3& value)
            {
                return value.X >= 0.0f && value.Y >= 0.0f && value.Z >= 0.0f;
            }

            bool CheckedMultiply(std::uint64_t left, std::uint64_t right, std::uint64_t& result)
            {
                if (left != 0u && right > std::numeric_limits<std::uint64_t>::max() / left)
                {
                    return false;
                }

                result = left * right;
                return true;
            }

            bool CheckedAdd(std::uint64_t left, std::uint64_t right, std::uint64_t& result)
            {
                if (right > std::numeric_limits<std::uint64_t>::max() - left)
                {
                    return false;
                }

                result = left + right;
                return true;
            }

            bool ValidateDxrInput(const Scene& scene, const Camera& camera, const RenderSettings& settings,
                                  std::string& error)
            {
                if (settings.Width == 0u || settings.Height == 0u)
                {
                    error = "Render dimensions must be non-zero.";
                    return false;
                }

                constexpr std::uint32_t MaxRenderDimension = 16384u;
                if (settings.Width > MaxRenderDimension || settings.Height > MaxRenderDimension)
                {
                    error = "Render dimensions exceed the supported limit.";
                    return false;
                }

                if (settings.SamplesPerPixel == 0u || settings.SamplesPerPixel > 4096u)
                {
                    error = "Samples per pixel must be in the range [1, 4096].";
                    return false;
                }

                if (settings.MaxReflectionBounces > 32u)
                {
                    error = "Reflection bounce count exceeds the supported limit.";
                    return false;
                }

                if (!std::isfinite(settings.ShadowStrength) || settings.ShadowStrength < 0.0f ||
                    settings.ShadowStrength > 1.0f)
                {
                    error = "Shadow strength must be finite and in the range [0, 1].";
                    return false;
                }

                if (!IsFinite(camera.Position) || !IsFinite(camera.Target) || !IsFinite(camera.Up) ||
                    !std::isfinite(camera.VerticalFieldOfViewDegrees))
                {
                    error = "Camera parameters must be finite.";
                    return false;
                }

                if (camera.VerticalFieldOfViewDegrees <= 1.0f || camera.VerticalFieldOfViewDegrees >= 179.0f)
                {
                    error = "Camera vertical field of view must be in the range (1, 179) degrees.";
                    return false;
                }

                const Float3 cameraForward = {camera.Target.X - camera.Position.X, camera.Target.Y - camera.Position.Y,
                                              camera.Target.Z - camera.Position.Z};
                const float forwardLengthSquared = cameraForward.X * cameraForward.X +
                                                   cameraForward.Y * cameraForward.Y +
                                                   cameraForward.Z * cameraForward.Z;
                const float upLengthSquared =
                    camera.Up.X * camera.Up.X + camera.Up.Y * camera.Up.Y + camera.Up.Z * camera.Up.Z;
                if (!IsFinite(cameraForward) || !std::isfinite(forwardLengthSquared) ||
                    !std::isfinite(upLengthSquared) || forwardLengthSquared < 1.0e-10f || upLengthSquared < 1.0e-10f)
                {
                    error = "Camera direction and up vectors must be finite and non-zero.";
                    return false;
                }

                const float inverseForwardLength = 1.0f / std::sqrt(forwardLengthSquared);
                const float inverseUpLength = 1.0f / std::sqrt(upLengthSquared);
                const Float3 normalizedForward = {cameraForward.X * inverseForwardLength,
                                                  cameraForward.Y * inverseForwardLength,
                                                  cameraForward.Z * inverseForwardLength};
                const Float3 normalizedUp = {camera.Up.X * inverseUpLength, camera.Up.Y * inverseUpLength,
                                             camera.Up.Z * inverseUpLength};
                const Float3 cameraRight = {normalizedForward.Y * normalizedUp.Z - normalizedForward.Z * normalizedUp.Y,
                                            normalizedForward.Z * normalizedUp.X - normalizedForward.X * normalizedUp.Z,
                                            normalizedForward.X * normalizedUp.Y -
                                                normalizedForward.Y * normalizedUp.X};
                const float rightLengthSquared =
                    cameraRight.X * cameraRight.X + cameraRight.Y * cameraRight.Y + cameraRight.Z * cameraRight.Z;
                if (!std::isfinite(rightLengthSquared) || rightLengthSquared < 1.0e-10f)
                {
                    error = "Camera direction and up vectors must not be parallel.";
                    return false;
                }

                if (scene.Materials.empty() && (!scene.Triangles.empty() || !scene.Spheres.empty()))
                {
                    error = "Scene geometry requires at least one material.";
                    return false;
                }

                if (!IsFinite(scene.BackgroundBottom) || !IsFinite(scene.BackgroundTop) ||
                    !std::isfinite(scene.AmbientIntensity) || scene.AmbientIntensity < 0.0f)
                {
                    error = "Scene environment parameters must be finite and non-negative.";
                    return false;
                }

                const std::uint64_t materialCount = static_cast<std::uint64_t>(scene.Materials.size());
                std::uint64_t lightCount = static_cast<std::uint64_t>(scene.DirectionalLights.size());
                if (!CheckedAdd(lightCount, static_cast<std::uint64_t>(scene.PointLights.size()), lightCount) ||
                    !CheckedAdd(lightCount, static_cast<std::uint64_t>(scene.RectAreaLights.size()), lightCount) ||
                    !CheckedAdd(lightCount, static_cast<std::uint64_t>(scene.SpotLights.size()), lightCount) ||
                    materialCount > std::numeric_limits<std::uint32_t>::max() ||
                    lightCount > std::numeric_limits<std::uint32_t>::max())
                {
                    error = "DXR material or light count exceeds 32-bit shader indexing limits.";
                    return false;
                }

                std::uint64_t expandedSphereTriangleCount = 0u;
                std::uint64_t totalTriangleCount = 0u;
                std::uint64_t vertexCount = 0u;
                if (!CheckedMultiply(static_cast<std::uint64_t>(scene.Spheres.size()), SphereTriangleCount,
                                     expandedSphereTriangleCount) ||
                    !CheckedAdd(static_cast<std::uint64_t>(scene.Triangles.size()), expandedSphereTriangleCount,
                                totalTriangleCount) ||
                    !CheckedMultiply(totalTriangleCount, 3u, vertexCount) ||
                    vertexCount > std::numeric_limits<std::uint32_t>::max())
                {
                    error = "DXR geometry count exceeds 32-bit acceleration structure indexing limits.";
                    return false;
                }

                std::uint64_t vertexBytes = 0u;
                std::uint64_t triangleBytes = 0u;
                std::uint64_t materialBytes = 0u;
                std::uint64_t lightBytes = 0u;
                if (!CheckedMultiply(vertexCount, sizeof(GpuVertex), vertexBytes) ||
                    !CheckedMultiply(totalTriangleCount, sizeof(GpuTriangle), triangleBytes) ||
                    !CheckedMultiply(materialCount, sizeof(GpuMaterial), materialBytes) ||
                    !CheckedMultiply(lightCount, sizeof(GpuLight), lightBytes) ||
                    vertexBytes > std::numeric_limits<std::size_t>::max() ||
                    triangleBytes > std::numeric_limits<std::size_t>::max() ||
                    materialBytes > std::numeric_limits<std::size_t>::max() ||
                    lightBytes > std::numeric_limits<std::size_t>::max())
                {
                    error = "DXR scene buffer size overflow.";
                    return false;
                }

                std::uint64_t pixelCount = 0u;
                std::uint64_t outputBytes = 0u;
                std::uint64_t primaryRayCount = 0u;
                std::uint64_t maximumPathRayCount = 0u;
                if (!CheckedMultiply(settings.Width, settings.Height, pixelCount) ||
                    !CheckedMultiply(pixelCount, sizeof(std::uint32_t), outputBytes) ||
                    !CheckedMultiply(pixelCount, settings.SamplesPerPixel, primaryRayCount) ||
                    !CheckedMultiply(primaryRayCount, settings.MaxReflectionBounces + 1u, maximumPathRayCount) ||
                    outputBytes > std::numeric_limits<std::size_t>::max())
                {
                    error = "DXR output or dispatch size overflow.";
                    return false;
                }

                for (const Material& material : scene.Materials)
                {
                    if (!IsFinite(material.Albedo) || !IsFinite(material.AmbientColor) ||
                        !IsFinite(material.SpecularColor) || !IsFinite(material.Emission) ||
                        !std::isfinite(material.Shininess) || !std::isfinite(material.Reflectivity) ||
                        !IsNonNegative(material.AmbientColor) || !IsNonNegative(material.SpecularColor) ||
                        material.Shininess < 0.0f)
                    {
                        error = "Material parameters must be finite; ambient, specular, and shininess must be "
                                "non-negative.";
                        return false;
                    }
                }

                for (const Triangle& triangle : scene.Triangles)
                {
                    if (triangle.MaterialIndex >= scene.Materials.size())
                    {
                        error = "Triangle material index is out of range.";
                        return false;
                    }

                    if (!IsFinite(triangle.Position0) || !IsFinite(triangle.Position1) ||
                        !IsFinite(triangle.Position2) || !IsFinite(triangle.Normal0) || !IsFinite(triangle.Normal1) ||
                        !IsFinite(triangle.Normal2) || !IsFinite(triangle.Color0) || !IsFinite(triangle.Color1) ||
                        !IsFinite(triangle.Color2) || !std::isfinite(triangle.TexCoord0.X) ||
                        !std::isfinite(triangle.TexCoord0.Y) || !std::isfinite(triangle.TexCoord1.X) ||
                        !std::isfinite(triangle.TexCoord1.Y) || !std::isfinite(triangle.TexCoord2.X) ||
                        !std::isfinite(triangle.TexCoord2.Y))
                    {
                        error = "Triangle geometry must be finite.";
                        return false;
                    }

                    const Float3 edge1 = {triangle.Position1.X - triangle.Position0.X,
                                          triangle.Position1.Y - triangle.Position0.Y,
                                          triangle.Position1.Z - triangle.Position0.Z};
                    const Float3 edge2 = {triangle.Position2.X - triangle.Position0.X,
                                          triangle.Position2.Y - triangle.Position0.Y,
                                          triangle.Position2.Z - triangle.Position0.Z};
                    const Float3 areaVector = {edge1.Y * edge2.Z - edge1.Z * edge2.Y,
                                               edge1.Z * edge2.X - edge1.X * edge2.Z,
                                               edge1.X * edge2.Y - edge1.Y * edge2.X};
                    const float edge1LengthSquared = edge1.X * edge1.X + edge1.Y * edge1.Y + edge1.Z * edge1.Z;
                    const float edge2LengthSquared = edge2.X * edge2.X + edge2.Y * edge2.Y + edge2.Z * edge2.Z;
                    const float areaSquared =
                        areaVector.X * areaVector.X + areaVector.Y * areaVector.Y + areaVector.Z * areaVector.Z;
                    if (!IsFinite(edge1) || !IsFinite(edge2) || !IsFinite(areaVector) ||
                        !std::isfinite(edge1LengthSquared) || !std::isfinite(edge2LengthSquared) ||
                        !std::isfinite(areaSquared) || edge1LengthSquared < 1.0e-16f || edge2LengthSquared < 1.0e-16f ||
                        areaSquared < 1.0e-16f)
                    {
                        error = "Triangle geometry must be non-degenerate and within finite float range.";
                        return false;
                    }
                }

                for (const Sphere& sphere : scene.Spheres)
                {
                    if (sphere.MaterialIndex >= scene.Materials.size())
                    {
                        error = "Sphere material index is out of range.";
                        return false;
                    }

                    if (!IsFinite(sphere.Center) || !std::isfinite(sphere.Radius) || sphere.Radius <= 0.0f)
                    {
                        error = "Sphere center and radius must be finite, and radius must be positive.";
                        return false;
                    }

                    const Float3 minimum = {sphere.Center.X - sphere.Radius, sphere.Center.Y - sphere.Radius,
                                            sphere.Center.Z - sphere.Radius};
                    const Float3 maximum = {sphere.Center.X + sphere.Radius, sphere.Center.Y + sphere.Radius,
                                            sphere.Center.Z + sphere.Radius};
                    if (!IsFinite(minimum) || !IsFinite(maximum))
                    {
                        error = "Sphere bounds exceed finite float range.";
                        return false;
                    }
                }

                for (const DirectionalLight& light : scene.DirectionalLights)
                {
                    if (!IsFinite(light.DirectionToLight) || !IsFinite(light.Color) ||
                        !std::isfinite(light.Intensity) || light.Intensity < 0.0f)
                    {
                        error = "Directional light parameters must be finite and intensity must be non-negative.";
                        return false;
                    }

                    const float directionLengthSquared = light.DirectionToLight.X * light.DirectionToLight.X +
                                                         light.DirectionToLight.Y * light.DirectionToLight.Y +
                                                         light.DirectionToLight.Z * light.DirectionToLight.Z;
                    if (!std::isfinite(directionLengthSquared) || directionLengthSquared < 1.0e-12f)
                    {
                        error = "Directional light direction must be finite and non-zero.";
                        return false;
                    }
                }
                for (const PointLight& light : scene.PointLights)
                {
                    if (!IsFinite(light.Position) || !IsFinite(light.Color) || !std::isfinite(light.Intensity) ||
                        light.Intensity < 0.0f)
                    {
                        error = "Point light parameters must be finite and intensity "
                                "must be non-negative.";
                        return false;
                    }
                }
                for (const RectAreaLight& light : scene.RectAreaLights)
                {
                    const float directionLengthSquared = light.Direction.X * light.Direction.X +
                                                         light.Direction.Y * light.Direction.Y +
                                                         light.Direction.Z * light.Direction.Z;
                    if (!IsFinite(light.Position) || !IsFinite(light.Direction) || !IsFinite(light.Color) ||
                        !std::isfinite(light.Size.X) || !std::isfinite(light.Size.Y) ||
                        !std::isfinite(light.Intensity) || light.Intensity < 0.0f ||
                        !std::isfinite(directionLengthSquared) || directionLengthSquared < 1.0e-12f ||
                        light.Size.X <= 0.0f || light.Size.Y <= 0.0f)
                    {
                        error = "Rect area light parameters must be finite with a "
                                "non-zero direction, positive size, and non-negative "
                                "intensity.";
                        return false;
                    }
                    const Float3 emissionDirection = Normalize(light.Direction);
                    const Float3 helper =
                        std::fabs(emissionDirection.Y) < 0.999f ? Float3(0.0f, 1.0f, 0.0f) : Float3(1.0f, 0.0f, 0.0f);
                    const Float3 tangent = Normalize(Cross(helper, emissionDirection));
                    const Float3 bitangent = Normalize(Cross(emissionDirection, tangent));
                    const Float3 halfTangent = tangent * (light.Size.X * 0.5f);
                    const Float3 halfBitangent = bitangent * (light.Size.Y * 0.5f);
                    if (!IsFinite(light.Position + halfTangent + halfBitangent) ||
                        !IsFinite(light.Position + halfTangent - halfBitangent) ||
                        !IsFinite(light.Position - halfTangent + halfBitangent) ||
                        !IsFinite(light.Position - halfTangent - halfBitangent))
                    {
                        error = "Rect area light bounds exceed finite float range.";
                        return false;
                    }
                }

                for (const SpotLight& light : scene.SpotLights)
                {
                    const float length = Dot(light.Direction, light.Direction);
                    if (!IsFinite(light.Position) || !IsFinite(light.Direction) || !IsFinite(light.Color) ||
                        !std::isfinite(light.Intensity) || light.Intensity < 0 || !std::isfinite(length) ||
                        length < 1e-12f || !std::isfinite(light.InnerConeDegrees) ||
                        !std::isfinite(light.OuterConeDegrees))
                    {
                        error =
                            "Spot light parameters must be finite with a nonzero direction and nonnegative intensity";
                        return false;
                    }
                }

                return true;
            }

            std::string HResultMessage(const char* operation, HRESULT result)
            {
                std::ostringstream stream;
                stream << operation << " failed with HRESULT 0x" << std::hex << static_cast<uint32_t>(result) << '.';
                return stream.str();
            }

            std::string Narrow(const wchar_t* value)
            {
                if (!value || !*value)
                {
                    return {};
                }
                const int required = WideCharToMultiByte(CP_UTF8, 0, value, -1, nullptr, 0, nullptr, nullptr);
                if (required <= 1)
                {
                    return {};
                }
                std::string result(static_cast<size_t>(required), '\0');
                WideCharToMultiByte(CP_UTF8, 0, value, -1, result.data(), required, nullptr, nullptr);
                result.pop_back();
                return result;
            }

            D3D12_HEAP_PROPERTIES HeapProperties(D3D12_HEAP_TYPE type)
            {
                D3D12_HEAP_PROPERTIES properties{};
                properties.Type = type;
                properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
                properties.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
                properties.CreationNodeMask = 1;
                properties.VisibleNodeMask = 1;
                return properties;
            }

            D3D12_RESOURCE_DESC BufferDescription(uint64_t size, D3D12_RESOURCE_FLAGS flags)
            {
                D3D12_RESOURCE_DESC description{};
                description.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                description.Width = std::max<uint64_t>(size, 4);
                description.Height = 1;
                description.DepthOrArraySize = 1;
                description.MipLevels = 1;
                description.Format = DXGI_FORMAT_UNKNOWN;
                description.SampleDesc.Count = 1;
                description.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                description.Flags = flags;
                return description;
            }

            D3D12_RESOURCE_BARRIER TransitionBarrier(ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                                                     D3D12_RESOURCE_STATES after)
            {
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Transition.pResource = resource;
                barrier.Transition.StateBefore = before;
                barrier.Transition.StateAfter = after;
                barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                return barrier;
            }

            D3D12_RESOURCE_BARRIER UavBarrier(ID3D12Resource* resource)
            {
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                barrier.UAV.pResource = resource;
                return barrier;
            }

#endif
        } // namespace

        struct DxrRayTracingRHI::Impl
        {
            Impl()
            {
#if defined(_WIN32)
                Initialize();
#else
                AvailabilityError = "DXR is available only on Windows.";
#endif
            }

            RenderJob Submit(const Scene* scene, std::shared_ptr<const Scene> owner, Camera camera,
                             RenderSettings settings, CancellationToken external = CancellationToken()) const
            {
                return RHIQueue.Submit(
                    [this, scene, owner = std::move(owner), camera, settings,
                     external](const CancellationToken& queued) mutable
                    {
                        (void)owner;
                        if (!scene)
                        {
                            return Detail::MakeFailedResult("The DXR submission has no scene.");
                        }
                        const Detail::CancellationProbe cancellation = Detail::CombineCancellation(queued, external);
                        if (cancellation())
                        {
                            return Detail::MakeCancelledResult();
                        }
                        if (!Available)
                        {
                            return Detail::MakeFailedResult(std::string("DXR is unavailable: ") + AvailabilityError);
                        }
                        ++DispatchRaysSequence;
#if defined(_WIN32)
                        return RenderNative(*scene, owner, camera, settings, cancellation);
#else
                        return Detail::MakeFailedResult("DXR is available only on Windows.");
#endif
                    });
            }

#if defined(_WIN32)
            using CreateFactoryFunction = HRESULT(WINAPI*)(UINT, REFIID, void**);
            using CreateDeviceFunction = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
            using SerializeRootSignatureFunction = HRESULT(WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*,
                                                                    D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);

            bool Initialize()
            {
                if (!DxgiModule.Load(L"dxgi.dll"))
                {
                    AvailabilityError = "dxgi.dll could not be loaded.";
                    return false;
                }
                if (!D3D12Module.Load(L"d3d12.dll"))
                {
                    AvailabilityError = "d3d12.dll could not be loaded.";
                    return false;
                }

                const CreateFactoryFunction createFactory = DxgiModule.Get<CreateFactoryFunction>("CreateDXGIFactory2");
                CreateDevice = D3D12Module.Get<CreateDeviceFunction>("D3D12CreateDevice");
                SerializeRootSignature = D3D12Module.Get<SerializeRootSignatureFunction>("D3D12SerializeRootSignature");
                if (!createFactory || !CreateDevice || !SerializeRootSignature)
                {
                    AvailabilityError = "Required DXGI or D3D12 entry points are missing.";
                    return false;
                }

                HRESULT result = createFactory(0, IID_PPV_ARGS(&Factory));
                if (FAILED(result))
                {
                    AvailabilityError = HResultMessage("CreateDXGIFactory2", result);
                    return false;
                }

                for (UINT adapterIndex = 0;; ++adapterIndex)
                {
                    ComPtr<IDXGIAdapter1> candidate;
                    if (Factory->EnumAdapters1(adapterIndex, &candidate) == DXGI_ERROR_NOT_FOUND)
                    {
                        break;
                    }
                    DXGI_ADAPTER_DESC1 description{};
                    candidate->GetDesc1(&description);
                    if ((description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0)
                    {
                        continue;
                    }

                    ComPtr<ID3D12Device> baseDevice;
                    result = CreateDevice(candidate.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&baseDevice));
                    if (FAILED(result))
                    {
                        continue;
                    }
                    ComPtr<ID3D12Device5> rayTracingDevice;
                    if (FAILED(baseDevice.As(&rayTracingDevice)))
                    {
                        continue;
                    }

                    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options{};
                    if (FAILED(rayTracingDevice->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options,
                                                                     sizeof(options))))
                    {
                        continue;
                    }
                    if (options.RaytracingTier == D3D12_RAYTRACING_TIER_NOT_SUPPORTED)
                    {
                        continue;
                    }

                    Adapter = std::move(candidate);
                    Device = std::move(rayTracingDevice);
                    AdapterName = Narrow(description.Description);
                    RayTracingTier = options.RaytracingTier;
                    break;
                }

                if (!Device)
                {
                    AvailabilityError = "No hardware adapter exposes DirectX Raytracing.";
                    return false;
                }

                D3D12_COMMAND_QUEUE_DESC queueDescription{};
                queueDescription.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
                result = Device->CreateCommandQueue(&queueDescription, IID_PPV_ARGS(&CommandQueue));
                if (FAILED(result))
                {
                    AvailabilityError = HResultMessage("ID3D12Device::CreateCommandQueue", result);
                    return false;
                }
                result = Device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&Fence));
                if (FAILED(result))
                {
                    AvailabilityError = HResultMessage("ID3D12Device::CreateFence", result);
                    return false;
                }
                FenceEvent.Handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                if (!FenceEvent.Handle)
                {
                    AvailabilityError = "The DXR fence event could not be created.";
                    return false;
                }

                if (!CreateGlobalRootSignature())
                {
                    return false;
                }
                if (!CreateRayTracingStateObject())
                {
                    return false;
                }
                Available = true;
                return true;
            }

            bool CreateGlobalRootSignature()
            {
                std::array<D3D12_ROOT_PARAMETER, 19> parameters{};
                const std::array<D3D12_ROOT_PARAMETER_TYPE, 19> types{
                    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_TYPE_UAV,
                    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV,
                    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV,
                    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV,
                    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV,
                    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_TYPE_UAV,
                    D3D12_ROOT_PARAMETER_TYPE_CBV};
                const std::array<UINT, 19> registers{0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 2, 3, 4, 0};
                for (size_t index = 0; index < parameters.size(); ++index)
                {
                    parameters[index].ParameterType = types[index];
                    parameters[index].Descriptor.ShaderRegister = registers[index];
                    parameters[index].Descriptor.RegisterSpace = 0;
                    parameters[index].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                }

                D3D12_ROOT_SIGNATURE_DESC description{};
                description.NumParameters = static_cast<UINT>(parameters.size());
                description.pParameters = parameters.data();
                description.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
                ComPtr<ID3DBlob> serialized;
                ComPtr<ID3DBlob> errors;
                HRESULT result =
                    SerializeRootSignature(&description, D3D_ROOT_SIGNATURE_VERSION_1, &serialized, &errors);
                if (FAILED(result))
                {
                    AvailabilityError =
                        errors && errors->GetBufferPointer()
                            ? std::string(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize())
                            : HResultMessage("D3D12SerializeRootSignature", result);
                    return false;
                }
                result = Evans::Renderer::CreateCachedRootSignature(Device, 0, serialized->GetBufferPointer(),
                                                                    serialized->GetBufferSize(),
                                                                    IID_PPV_ARGS(&RootSignature));
                if (FAILED(result))
                {
                    AvailabilityError = HResultMessage("ID3D12Device::CreateRootSignature", result);
                    return false;
                }
                return true;
            }

            bool CompileShaderLibrary(ComPtr<IDxcBlob>& library)
            {
                if (!DxcModule.Load(L"dxcompiler.dll"))
                {
                    AvailabilityError = "dxcompiler.dll is required to compile the DXR transport library.";
                    return false;
                }
                const DxcCreateInstanceProc createInstance = DxcModule.Get<DxcCreateInstanceProc>("DxcCreateInstance");
                if (!createInstance)
                {
                    AvailabilityError = "DxcCreateInstance is missing from dxcompiler.dll.";
                    return false;
                }

                std::string code;
                if (!Renderer::LoadTechniqueShaderSource("DX12", "DxrTransport.hlsl", code, AvailabilityError))
                {
                    return false;
                }
                DxcBuffer source{};
                source.Ptr = code.data();
                source.Size = code.size();
                source.Encoding = DXC_CP_UTF8;
                const wchar_t* arguments[] = {L"-T", L"lib_6_3", L"-HV", L"2021", L"-O3", L"-Qstrip_debug"};
                return Evans::Renderer::CompileCachedDXIL(createInstance, source, arguments,
                                                          UINT32(std::size(arguments)),
                                                          library.ReleaseAndGetAddressOf(), AvailabilityError);
            }

            bool CreateRayTracingStateObject()
            {
                ComPtr<IDxcBlob> shaderLibrary;
                if (!CompileShaderLibrary(shaderLibrary))
                {
                    return false;
                }
                const void* shaderBytecode = shaderLibrary->GetBufferPointer();
                const unsigned long long shaderBytecodeSize = shaderLibrary->GetBufferSize();

                D3D12_EXPORT_DESC libraryExports[] = {{L"RayGen", nullptr, D3D12_EXPORT_FLAG_NONE},
                                                      {L"Miss", nullptr, D3D12_EXPORT_FLAG_NONE},
                                                      {L"ClosestHit", nullptr, D3D12_EXPORT_FLAG_NONE},
                                                      {L"AnyHit", nullptr, D3D12_EXPORT_FLAG_NONE}};
                D3D12_DXIL_LIBRARY_DESC libraryDescription{};
                libraryDescription.DXILLibrary.pShaderBytecode = shaderBytecode;
                libraryDescription.DXILLibrary.BytecodeLength = shaderBytecodeSize;
                libraryDescription.NumExports = static_cast<UINT>(std::size(libraryExports));
                libraryDescription.pExports = libraryExports;

                D3D12_HIT_GROUP_DESC hitGroup{};
                hitGroup.HitGroupExport = L"HitGroup";
                hitGroup.ClosestHitShaderImport = L"ClosestHit";
                hitGroup.AnyHitShaderImport = L"AnyHit";
                hitGroup.Type = D3D12_HIT_GROUP_TYPE_TRIANGLES;

                D3D12_RAYTRACING_SHADER_CONFIG shaderConfig{};
                shaderConfig.MaxPayloadSizeInBytes = 20;
                shaderConfig.MaxAttributeSizeInBytes = D3D12_RAYTRACING_MAX_ATTRIBUTE_SIZE_IN_BYTES;

                D3D12_GLOBAL_ROOT_SIGNATURE globalRoot{};
                globalRoot.pGlobalRootSignature = RootSignature.Get();

                D3D12_RAYTRACING_PIPELINE_CONFIG pipelineConfig{};
                pipelineConfig.MaxTraceRecursionDepth = 1;

                std::array<D3D12_STATE_SUBOBJECT, 6> subobjects{};
                subobjects[0] = {D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &libraryDescription};
                subobjects[1] = {D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hitGroup};
                subobjects[2] = {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shaderConfig};
                const wchar_t* associatedExports[] = {L"RayGen", L"Miss", L"HitGroup"};
                D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION association{};
                association.pSubobjectToAssociate = &subobjects[2];
                association.NumExports = static_cast<UINT>(std::size(associatedExports));
                association.pExports = associatedExports;
                subobjects[3] = {D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION, &association};
                subobjects[4] = {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &globalRoot};
                subobjects[5] = {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pipelineConfig};

                D3D12_STATE_OBJECT_DESC description{};
                description.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
                description.NumSubobjects = static_cast<UINT>(subobjects.size());
                description.pSubobjects = subobjects.data();
                HRESULT result = Device->CreateStateObject(&description, IID_PPV_ARGS(&StateObject));
                if (FAILED(result))
                {
                    AvailabilityError = HResultMessage("ID3D12Device5::CreateStateObject", result);
                    return false;
                }
                result = StateObject.As(&StateObjectProperties);
                if (FAILED(result))
                {
                    AvailabilityError = HResultMessage("ID3D12StateObject::QueryInterface", result);
                    return false;
                }

                const void* rayGeneration = StateObjectProperties->GetShaderIdentifier(L"RayGen");
                const void* miss = StateObjectProperties->GetShaderIdentifier(L"Miss");
                const void* hit = StateObjectProperties->GetShaderIdentifier(L"HitGroup");
                if (!rayGeneration || !miss || !hit)
                {
                    AvailabilityError = "The DXR state object did not expose all shader identifiers.";
                    return false;
                }
                std::memcpy(ShaderIdentifiers.data(), rayGeneration, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
                std::memcpy(ShaderIdentifiers.data() + D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES, miss,
                            D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
                std::memcpy(ShaderIdentifiers.data() + D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES * 2, hit,
                            D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
                return true;
            }

            bool CreateBuffer(uint64_t size, D3D12_HEAP_TYPE heapType, D3D12_RESOURCE_STATES initialState,
                              D3D12_RESOURCE_FLAGS flags, ComPtr<ID3D12Resource>& resource, std::string& error) const
            {
                const D3D12_HEAP_PROPERTIES heap = HeapProperties(heapType);
                const D3D12_RESOURCE_DESC description = BufferDescription(size, flags);
                const HRESULT result = Device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &description,
                                                                       initialState, nullptr, IID_PPV_ARGS(&resource));
                if (FAILED(result))
                {
                    error = HResultMessage("ID3D12Device::CreateCommittedResource", result);
                    return false;
                }
                return true;
            }

            bool CreateUploadBuffer(const void* data, uint64_t size, ComPtr<ID3D12Resource>& resource,
                                    std::string& error) const
            {
                if (!CreateBuffer(std::max<uint64_t>(size, 4), D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, resource, error))
                {
                    return false;
                }
                if (data && size != 0)
                {
                    void* destination = nullptr;
                    const D3D12_RANGE noRead{0, 0};
                    const HRESULT result = resource->Map(0, &noRead, &destination);
                    if (FAILED(result))
                    {
                        error = HResultMessage("ID3D12Resource::Map", result);
                        return false;
                    }
                    std::memcpy(destination, data, static_cast<size_t>(size));
                    resource->Unmap(0, nullptr);
                }
                return true;
            }

            bool ExecuteAndWait(ID3D12CommandList* commandList, std::string& error) const
            {
                ID3D12CommandList* commandLists[] = {commandList};
                CommandQueue->ExecuteCommandLists(1, commandLists);
                const uint64_t value = ++FenceValue;
                HRESULT result = CommandQueue->Signal(Fence.Get(), value);
                if (FAILED(result))
                {
                    error = HResultMessage("ID3D12CommandQueue::Signal", result);
                    return false;
                }
                if (Fence->GetCompletedValue() < value)
                {
                    result = Fence->SetEventOnCompletion(value, FenceEvent.Handle);
                    if (FAILED(result))
                    {
                        error = HResultMessage("ID3D12Fence::SetEventOnCompletion", result);
                        return false;
                    }
                    const DWORD waitResult = WaitForSingleObject(FenceEvent.Handle, GpuWaitTimeoutMilliseconds);
                    if (waitResult != WAIT_OBJECT_0)
                    {
                        const HRESULT removedReason = Device->GetDeviceRemovedReason();
                        error = FAILED(removedReason)        ? HResultMessage("DXR device removal", removedReason)
                                : waitResult == WAIT_TIMEOUT ? "Waiting for the DXR command queue timed out."
                                                             : "Waiting for the DXR command queue failed.";
                        return false;
                    }
                }
                return true;
            }

            struct GpuSurface
            {
                ComPtr<ID3D12Resource> Texture;
                HANDLE Handle = nullptr;
                ~GpuSurface()
                {
                    if (Handle)
                    {
                        CloseHandle(Handle);
                    }
                }
            };
            mutable std::vector<std::shared_ptr<GpuSurface>> GpuSurfaces;

#include "Renderer/DX12/DxrTransport.inl"

            struct NativeSceneResources
            {
                std::shared_ptr<const Scene> Owner;
                std::uint64_t Revision = 0, Hash = 0;
                DxrTransportScene Transport;
                std::array<ComPtr<ID3D12Resource>, 7> Buffers;
                ComPtr<ID3D12Resource> BottomLevel, TopLevel;
            };
            mutable std::shared_ptr<NativeSceneResources> CachedNativeScene;

            RenderResult RenderNative(const Scene& scene, const std::shared_ptr<const Scene>& owner,
                                      const Camera& camera, const RenderSettings& settings,
                                      const Detail::CancellationProbe& cancellation) const
            {
                RenderResult renderResult;
                if (!ValidateDxrInput(scene, camera, settings, renderResult.Error))
                {
                    return renderResult;
                }
                if (cancellation())
                {
                    return Detail::MakeCancelledResult();
                }

                // A revision is a caller promise about an immutable, owned snapshot.
                // Unversioned synchronous callers retain the rebuild-on-call contract.
                const bool reusable = owner && settings.SceneRevision != 0;
                const bool reuse = reusable && CachedNativeScene && CachedNativeScene->Owner == owner &&
                                   CachedNativeScene->Revision == settings.SceneRevision;
                if (!reuse)
                {
                    CachedNativeScene.reset();
                }
                std::shared_ptr<Evans::RayTracing::DxrRayTracingRHI::Impl::NativeSceneResources> resources =
                    reuse ? CachedNativeScene : std::make_shared<NativeSceneResources>();
                Evans::RayTracing::DxrTransportScene& transport = resources->Transport;
                if (!reuse)
                {
                    if (!BuildDxrTransportScene(scene, transport, renderResult.Error))
                    {
                        return renderResult;
                    }
                    resources->Hash = TransportSceneHash(transport);
                    resources->Owner = owner;
                    resources->Revision = settings.SceneRevision;
                }
                const std::vector<Evans::Renderer::Float4>& vertices = transport.Vertices;
                const std::vector<Evans::Renderer::RaySceneTriangle>& triangles = transport.Geometry.Triangles;
                ComPtr<ID3D12Resource> vertexBuffer;
                std::array<ComPtr<ID3D12Resource>, 7> sceneUploads;
                std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, 7>& sceneBuffers = resources->Buffers;
                if (!reuse && !CreateUploadBuffer(vertices.data(), vertices.size() * sizeof(GpuVertex), vertexBuffer,
                                                  renderResult.Error))
                {
                    return renderResult;
                }
                const std::array<Renderer::RaySceneBufferData, 7> sceneData{
                    Renderer::RaySceneData(triangles),
                    Renderer::RaySceneData(transport.Geometry.Materials),
                    Renderer::RaySceneData(transport.Geometry.CoverageTexels),
                    Renderer::RaySceneData(transport.Shading.Surfaces),
                    Renderer::RaySceneData(transport.Materials),
                    Renderer::RaySceneData(transport.Shading.Texels),
                    Renderer::RaySceneData(transport.Lights)};
                if (!reuse)
                {
                    for (std::size_t i = 0; i < sceneBuffers.size(); ++i)
                    {
                        if (!CreateUploadBuffer(sceneData[i].Data, sceneData[i].Bytes, sceneUploads[i],
                                                renderResult.Error) ||
                            !CreateBuffer(std::max<std::uint64_t>(sceneData[i].Bytes, 4), D3D12_HEAP_TYPE_DEFAULT,
                                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, sceneBuffers[i],
                                          renderResult.Error))
                        {
                            return renderResult;
                        }
                    }
                }

                ComPtr<ID3D12CommandAllocator> allocator;
                ComPtr<ID3D12GraphicsCommandList> baseCommandList;
                ComPtr<ID3D12GraphicsCommandList4> commandList;
                HRESULT result =
                    Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator));
                if (FAILED(result))
                {
                    renderResult.Error = HResultMessage("ID3D12Device::CreateCommandAllocator", result);
                    return renderResult;
                }
                result = Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                                   IID_PPV_ARGS(&baseCommandList));
                if (SUCCEEDED(result))
                {
                    result = baseCommandList.As(&commandList);
                }
                if (FAILED(result))
                {
                    renderResult.Error = HResultMessage("ID3D12Device::CreateCommandList", result);
                    return renderResult;
                }

                // Static ray data is read many times per pixel. Keep it in device
                // memory after one upload instead of sampling the PCIe upload heap.
                if (!reuse)
                {
                    for (std::size_t i = 0; i < sceneBuffers.size(); ++i)
                    {
                        commandList->CopyResource(sceneBuffers[i].Get(), sceneUploads[i].Get());
                        const D3D12_RESOURCE_BARRIER barrier =
                            TransitionBarrier(sceneBuffers[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                        commandList->ResourceBarrier(1, &barrier);
                    }
                }
                Microsoft::WRL::ComPtr<ID3D12Resource>& bottomLevel = resources->BottomLevel;
                ComPtr<ID3D12Resource> bottomScratch;
                Microsoft::WRL::ComPtr<ID3D12Resource>& topLevel = resources->TopLevel;
                ComPtr<ID3D12Resource> topScratch;
                ComPtr<ID3D12Resource> instanceBuffer;
                D3D12_GPU_VIRTUAL_ADDRESS topLevelAddress = topLevel ? topLevel->GetGPUVirtualAddress() : 0;
                const std::chrono::time_point<std::chrono::steady_clock> buildBegin = std::chrono::steady_clock::now();
                if (!reuse && !triangles.empty())
                {
                    D3D12_RAYTRACING_GEOMETRY_DESC geometry{};
                    geometry.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
                    geometry.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
                    geometry.Triangles.VertexBuffer.StartAddress = vertexBuffer->GetGPUVirtualAddress();
                    geometry.Triangles.VertexBuffer.StrideInBytes = sizeof(GpuVertex);
                    geometry.Triangles.VertexCount = static_cast<UINT>(vertices.size());
                    geometry.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
                    geometry.Triangles.IndexFormat = DXGI_FORMAT_UNKNOWN;

                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bottomInputs{};
                    bottomInputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
                    bottomInputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
                    bottomInputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
                    bottomInputs.NumDescs = 1;
                    bottomInputs.pGeometryDescs = &geometry;
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO bottomInfo{};
                    Device->GetRaytracingAccelerationStructurePrebuildInfo(&bottomInputs, &bottomInfo);
                    if (bottomInfo.ResultDataMaxSizeInBytes == 0)
                    {
                        renderResult.Error = "DXR returned an empty BLAS prebuild description.";
                        return renderResult;
                    }
                    if (!CreateBuffer(AlignUp(bottomInfo.ScratchDataSizeInBytes, 256), D3D12_HEAP_TYPE_DEFAULT,
                                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                      bottomScratch, renderResult.Error) ||
                        !CreateBuffer(AlignUp(bottomInfo.ResultDataMaxSizeInBytes, 256), D3D12_HEAP_TYPE_DEFAULT,
                                      D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, bottomLevel, renderResult.Error))
                    {
                        return renderResult;
                    }

                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bottomBuild{};
                    bottomBuild.Inputs = bottomInputs;
                    bottomBuild.ScratchAccelerationStructureData = bottomScratch->GetGPUVirtualAddress();
                    bottomBuild.DestAccelerationStructureData = bottomLevel->GetGPUVirtualAddress();
                    commandList->BuildRaytracingAccelerationStructure(&bottomBuild, 0, nullptr);
                    D3D12_RESOURCE_BARRIER bottomBarrier = UavBarrier(bottomLevel.Get());
                    commandList->ResourceBarrier(1, &bottomBarrier);

                    D3D12_RAYTRACING_INSTANCE_DESC instance{};
                    instance.Transform[0][0] = 1.0f;
                    instance.Transform[1][1] = 1.0f;
                    instance.Transform[2][2] = 1.0f;
                    instance.InstanceMask = 0xff;
                    instance.AccelerationStructure = bottomLevel->GetGPUVirtualAddress();
                    if (!CreateUploadBuffer(&instance, sizeof(instance), instanceBuffer, renderResult.Error))
                    {
                        return renderResult;
                    }

                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS topInputs{};
                    topInputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
                    topInputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
                    topInputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
                    topInputs.NumDescs = 1;
                    topInputs.InstanceDescs = instanceBuffer->GetGPUVirtualAddress();
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO topInfo{};
                    Device->GetRaytracingAccelerationStructurePrebuildInfo(&topInputs, &topInfo);
                    if (!CreateBuffer(AlignUp(topInfo.ScratchDataSizeInBytes, 256), D3D12_HEAP_TYPE_DEFAULT,
                                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                      topScratch, renderResult.Error) ||
                        !CreateBuffer(AlignUp(topInfo.ResultDataMaxSizeInBytes, 256), D3D12_HEAP_TYPE_DEFAULT,
                                      D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, topLevel, renderResult.Error))
                    {
                        return renderResult;
                    }
                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC topBuild{};
                    topBuild.Inputs = topInputs;
                    topBuild.ScratchAccelerationStructureData = topScratch->GetGPUVirtualAddress();
                    topBuild.DestAccelerationStructureData = topLevel->GetGPUVirtualAddress();
                    commandList->BuildRaytracingAccelerationStructure(&topBuild, 0, nullptr);
                    D3D12_RESOURCE_BARRIER topBarrier = UavBarrier(topLevel.Get());
                    commandList->ResourceBarrier(1, &topBarrier);
                    topLevelAddress = topLevel->GetGPUVirtualAddress();
                }
                result = commandList->Close();
                if (FAILED(result) || !ExecuteAndWait(commandList.Get(), renderResult.Error))
                {
                    if (renderResult.Error.empty())
                    {
                        renderResult.Error = HResultMessage("ID3D12GraphicsCommandList::Close", result);
                    }
                    return renderResult;
                }
                const std::chrono::time_point<std::chrono::steady_clock> buildEnd = std::chrono::steady_clock::now();
                if (reusable)
                {
                    CachedNativeScene = resources;
                }
                if (cancellation())
                {
                    return Detail::MakeCancelledResult();
                }

                result = allocator->Reset();
                if (SUCCEEDED(result))
                {
                    result = commandList->Reset(allocator.Get(), nullptr);
                }
                if (FAILED(result))
                {
                    renderResult.Error = HResultMessage("Resetting the DXR command list", result);
                    return renderResult;
                }

                const uint64_t pixelCount = static_cast<uint64_t>(settings.Width) * settings.Height;
                const uint64_t outputSize = pixelCount * sizeof(uint32_t);
                constexpr uint64_t StatisticsSize = sizeof(uint32_t) * 4;
                ComPtr<ID3D12Resource> outputBuffer;
                ComPtr<ID3D12Resource> outputReadback;
                ComPtr<ID3D12Resource> statisticsBuffer;
                ComPtr<ID3D12Resource> statisticsReadback;
                ComPtr<ID3D12Resource> zeroUpload;
                const std::array<uint8_t, StatisticsSize> zeroData{};
                if (!CreateBuffer(outputSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, outputBuffer, renderResult.Error) ||
                    (!settings.GpuPresentation &&
                     !CreateBuffer(outputSize, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                                   D3D12_RESOURCE_FLAG_NONE, outputReadback, renderResult.Error)) ||
                    !CreateBuffer(StatisticsSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, statisticsBuffer, renderResult.Error) ||
                    !CreateBuffer(StatisticsSize, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                                  D3D12_RESOURCE_FLAG_NONE, statisticsReadback, renderResult.Error) ||
                    !CreateUploadBuffer(zeroData.data(), zeroData.size(), zeroUpload, renderResult.Error))
                {
                    return renderResult;
                }

                ComPtr<ID3D12Resource> constantBuffer;
                TransportCommit transportCommit;

                constexpr uint64_t ShaderRecordSize = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT;
                std::array<uint8_t, ShaderRecordSize * 3> shaderTableData{};
                for (uint32_t record = 0; record < 3; ++record)
                {
                    std::memcpy(shaderTableData.data() + record * ShaderRecordSize,
                                ShaderIdentifiers.data() + record * D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES,
                                D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
                }
                ComPtr<ID3D12Resource> shaderTable;
                if (!CreateUploadBuffer(shaderTableData.data(), shaderTableData.size(), shaderTable,
                                        renderResult.Error))
                {
                    return renderResult;
                }

                commandList->CopyBufferRegion(statisticsBuffer.Get(), 0, zeroUpload.Get(), 0, StatisticsSize);
                D3D12_RESOURCE_BARRIER statisticsTransition = TransitionBarrier(
                    statisticsBuffer.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                commandList->ResourceBarrier(1, &statisticsTransition);
                commandList->SetPipelineState1(StateObject.Get());
                commandList->SetComputeRootSignature(RootSignature.Get());
                commandList->SetComputeRootShaderResourceView(0, topLevelAddress);
                commandList->SetComputeRootUnorderedAccessView(1, outputBuffer->GetGPUVirtualAddress());
                commandList->SetComputeRootUnorderedAccessView(2, statisticsBuffer->GetGPUVirtualAddress());
                for (UINT i = 0; i < sceneBuffers.size(); ++i)
                {
                    commandList->SetComputeRootShaderResourceView(3 + i, sceneBuffers[i]->GetGPUVirtualAddress());
                }

                D3D12_DISPATCH_RAYS_DESC dispatch{};
                const D3D12_GPU_VIRTUAL_ADDRESS shaderTableAddress = shaderTable->GetGPUVirtualAddress();
                dispatch.RayGenerationShaderRecord.StartAddress = shaderTableAddress;
                dispatch.RayGenerationShaderRecord.SizeInBytes = ShaderRecordSize;
                dispatch.MissShaderTable.StartAddress = shaderTableAddress + ShaderRecordSize;
                dispatch.MissShaderTable.SizeInBytes = ShaderRecordSize;
                dispatch.MissShaderTable.StrideInBytes = ShaderRecordSize;
                dispatch.HitGroupTable.StartAddress = shaderTableAddress + ShaderRecordSize * 2;
                dispatch.HitGroupTable.SizeInBytes = ShaderRecordSize;
                dispatch.HitGroupTable.StrideInBytes = ShaderRecordSize;
                dispatch.Width = settings.Width;
                dispatch.Height = settings.Height;
                dispatch.Depth = 1;
                const std::chrono::time_point<std::chrono::steady_clock> renderBegin = std::chrono::steady_clock::now();
                if (!RecordTransport(commandList.Get(), dispatch, scene, transport, camera, settings, resources->Hash,
                                     constantBuffer, transportCommit, renderResult.Error))
                {
                    return renderResult;
                }

                D3D12_RESOURCE_BARRIER dispatchBarriers[] = {
                    UavBarrier(outputBuffer.Get()), UavBarrier(statisticsBuffer.Get()),
                    TransitionBarrier(outputBuffer.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                      D3D12_RESOURCE_STATE_COPY_SOURCE),
                    TransitionBarrier(statisticsBuffer.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                      D3D12_RESOURCE_STATE_COPY_SOURCE)};
                commandList->ResourceBarrier(static_cast<UINT>(std::size(dispatchBarriers)), dispatchBarriers);
                std::shared_ptr<GpuSurface> gpuSurface;
                ComPtr<ID3D12Resource> padded;
                if (settings.GpuPresentation)
                {
                    for (const std::shared_ptr<Evans::RayTracing::DxrRayTracingRHI::Impl::GpuSurface>& item :
                         GpuSurfaces)
                    {
                        if (item.use_count() == 1 && item->Texture->GetDesc().Width == settings.Width &&
                            item->Texture->GetDesc().Height == settings.Height)
                        {
                            gpuSurface = item;
                            break;
                        }
                    }
                    if (!gpuSurface)
                    {
                        GpuSurfaces.erase(
                            std::remove_if(
                                GpuSurfaces.begin(), GpuSurfaces.end(),
                                [](const std::shared_ptr<Evans::RayTracing::DxrRayTracingRHI::Impl::GpuSurface>& p)
                                {
                                    return p.use_count() == 1;
                                }),
                            GpuSurfaces.end());
                        gpuSurface = std::make_shared<GpuSurface>();
                        D3D12_RESOURCE_DESC desc{};
                        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                        desc.Width = settings.Width;
                        desc.Height = settings.Height;
                        desc.DepthOrArraySize = 1;
                        desc.MipLevels = 1;
                        desc.SampleDesc.Count = 1;
                        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
                        const D3D12_HEAP_PROPERTIES heap = HeapProperties(D3D12_HEAP_TYPE_DEFAULT);
                        long status = Device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc,
                                                                      D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                                      IID_PPV_ARGS(gpuSurface->Texture.GetAddressOf()));
                        if (SUCCEEDED(status))
                        {
                            status = Device->CreateSharedHandle(gpuSurface->Texture.Get(), nullptr, GENERIC_ALL,
                                                                nullptr, &gpuSurface->Handle);
                        }
                        if (FAILED(status))
                        {
                            renderResult.Error = HResultMessage("Create DXR GPU viewport", status);
                            return renderResult;
                        }
                        GpuSurfaces.push_back(gpuSurface);
                    }
                    const UINT pitch = UINT(AlignUp(UINT64(settings.Width) * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
                    if (!CreateBuffer(UINT64(pitch) * settings.Height, D3D12_HEAP_TYPE_DEFAULT,
                                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, padded,
                                      renderResult.Error))
                    {
                        return renderResult;
                    }
                    for (UINT y = 0; y < settings.Height; ++y)
                    {
                        commandList->CopyBufferRegion(padded.Get(), UINT64(y) * pitch, outputBuffer.Get(),
                                                      UINT64(y) * settings.Width * 4, UINT64(settings.Width) * 4);
                    }
                    D3D12_RESOURCE_BARRIER barriers[]{TransitionBarrier(padded.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                                                        D3D12_RESOURCE_STATE_COPY_SOURCE),
                                                      TransitionBarrier(gpuSurface->Texture.Get(),
                                                                        D3D12_RESOURCE_STATE_COMMON,
                                                                        D3D12_RESOURCE_STATE_COPY_DEST)};
                    commandList->ResourceBarrier(2, barriers);
                    D3D12_TEXTURE_COPY_LOCATION source{}, target{};
                    source.pResource = padded.Get();
                    source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                    source.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, settings.Width, settings.Height, 1,
                                                        pitch};
                    target.pResource = gpuSurface->Texture.Get();
                    target.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    commandList->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
                    const D3D12_RESOURCE_BARRIER ready = TransitionBarrier(
                        gpuSurface->Texture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
                    commandList->ResourceBarrier(1, &ready);
                }
                else
                {
                    commandList->CopyResource(outputReadback.Get(), outputBuffer.Get());
                }
                commandList->CopyResource(statisticsReadback.Get(), statisticsBuffer.Get());
                result = commandList->Close();
                if (FAILED(result) || !ExecuteAndWait(commandList.Get(), renderResult.Error))
                {
                    if (renderResult.Error.empty())
                    {
                        renderResult.Error = HResultMessage("ID3D12GraphicsCommandList::Close", result);
                    }
                    return renderResult;
                }
                const std::chrono::time_point<std::chrono::steady_clock> renderEnd = std::chrono::steady_clock::now();

                if (settings.GpuPresentation)
                {
                    std::shared_ptr<Evans::Renderer::GpuImage> image = std::make_shared<Renderer::GpuImage>();
                    image->Backend = Renderer::RHIBackend::DX12;
                    image->SharedHandle = gpuSurface->Handle;
                    image->Owner = gpuSurface;
                    renderResult.GpuColor = std::move(image);
                }
                else
                {
                    renderResult.Output = Image(settings.Width, settings.Height);
                    void* mappedOutput = nullptr;
                    const D3D12_RANGE outputReadRange{0, static_cast<SIZE_T>(outputSize)};
                    result = outputReadback->Map(0, &outputReadRange, &mappedOutput);
                    if (FAILED(result))
                    {
                        renderResult.Output = Image();
                        renderResult.Error = HResultMessage("Mapping the DXR output readback", result);
                        return renderResult;
                    }
                    std::memcpy(renderResult.Output.GetPixelsRGBA8().data(), mappedOutput,
                                static_cast<size_t>(outputSize));
                    outputReadback->Unmap(0, nullptr);
                }
                void* mappedStatisticsData = nullptr;
                const D3D12_RANGE statisticsReadRange{0, StatisticsSize};
                result = statisticsReadback->Map(0, &statisticsReadRange, &mappedStatisticsData);
                if (FAILED(result))
                {
                    renderResult.Output = Image();
                    renderResult.Error = HResultMessage("Mapping the DXR statistics readback", result);
                    return renderResult;
                }
                const unsigned int* mappedStatistics = static_cast<const uint32_t*>(mappedStatisticsData);
                renderResult.Statistics.PrimaryRays = mappedStatistics[0];
                renderResult.Statistics.ShadowRays = mappedStatistics[1];
                renderResult.Statistics.ReflectionRays = mappedStatistics[2];
                renderResult.Statistics.CompletedPixels = mappedStatistics[3];
                renderResult.Statistics.PrimitiveTests = 0;
                renderResult.Statistics.AccumulatedSamples = transportCommit.Samples;
                statisticsReadback->Unmap(0, nullptr);
                renderResult.Statistics.BuildMilliseconds =
                    std::chrono::duration<double, std::milli>(buildEnd - buildBegin).count();
                renderResult.Statistics.RenderMilliseconds =
                    std::chrono::duration<double, std::milli>(renderEnd - renderBegin).count();
                renderResult.Status = cancellation() ? RenderStatus::Cancelled : RenderStatus::Completed;
                if (renderResult.Status == RenderStatus::Completed)
                {
                    CommitTransport(transportCommit);
                }
                return renderResult;
            }

            DynamicModule DxgiModule;
            DynamicModule D3D12Module;
            DynamicModule DxcModule;
            EventHandle FenceEvent;
            CreateDeviceFunction CreateDevice = nullptr;
            SerializeRootSignatureFunction SerializeRootSignature = nullptr;
            ComPtr<IDXGIFactory4> Factory;
            ComPtr<IDXGIAdapter1> Adapter;
            ComPtr<ID3D12Device5> Device;
            ComPtr<ID3D12CommandQueue> CommandQueue;
            ComPtr<ID3D12Fence> Fence;
            ComPtr<ID3D12RootSignature> RootSignature;
            ComPtr<ID3D12StateObject> StateObject;
            ComPtr<ID3D12StateObjectProperties> StateObjectProperties;
            std::array<uint8_t, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES * 3> ShaderIdentifiers{};
            D3D12_RAYTRACING_TIER RayTracingTier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
            mutable uint64_t FenceValue = 0;
            std::string AdapterName;
            std::string ShaderCompilerDiagnostics;
#endif
            bool Available = false;
            std::string AvailabilityError;
            mutable uint64_t DispatchRaysSequence = 0;
            mutable Detail::PersistentRenderQueue RHIQueue;
        };

        DxrRayTracingRHI::DxrRayTracingRHI() : m_Impl(std::make_unique<Impl>())
        {
        }

        DxrRayTracingRHI::~DxrRayTracingRHI() = default;

        BackendInfo DxrRayTracingRHI::GetBackendInfo() const
        {
            BackendInfo info;
            info.Type = BackendType::DXR;
            info.Name = "DXR";
            info.IsNative = m_Impl->Available;
            info.IsHardwareAccelerated = m_Impl->Available;
            info.IsAvailable = m_Impl->Available;
            info.Description = m_Impl->Available
#if defined(_WIN32)
                                   ? std::string("Native D3D12 DXR backend on ") + m_Impl->AdapterName
#else
                                   ? "Native D3D12 DXR backend"
#endif
                                   : std::string("Unavailable: ") + m_Impl->AvailabilityError;
            return info;
        }

        RenderResult DxrRayTracingRHI::Render(const Scene& scene, const Camera& camera, const RenderSettings& settings,
                                              const CancellationToken& cancellation) const
        {
            return m_Impl->Submit(&scene, nullptr, camera, settings, cancellation).GetResult();
        }

        RenderJob DxrRayTracingRHI::RenderAsync(Scene scene, Camera camera, RenderSettings settings) const
        {
            return RenderAsync(std::make_shared<Scene>(std::move(scene)), camera, settings);
        }

        RenderJob DxrRayTracingRHI::RenderAsync(std::shared_ptr<const Scene> scene, Camera camera,
                                                RenderSettings settings) const
        {
            const Scene* pointer = scene.get();
            return m_Impl->Submit(pointer, std::move(scene), camera, settings);
        }

        void DxrRayTracingRHI::WaitIdle() const
        {
            m_Impl->RHIQueue.WaitIdle();
        }
    } // namespace RayTracing
} // namespace Evans
