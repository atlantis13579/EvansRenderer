#include <functional>
struct TransportBuffer
{
    ComPtr<ID3D12Resource> Resource;
    std::uint64_t Bytes = 0;
};
mutable std::array<TransportBuffer, 3> TransportPixels, TransportReservoirs;
mutable std::array<TransportBuffer, 2> TransportProbes;
mutable TransportBuffer TransportProbeRays, TransportDummyRead, TransportDummyWrite;
mutable unsigned TransportRead = 0, TransportReservoirRead = 0, TransportProbeRead = 0;
mutable unsigned TransportWidth = 0, TransportHeight = 0, TransportSamples = 0, TransportSequence = 0,
                 TransportProbeCursor = 0;
mutable std::uint64_t TransportHash = 0, TransportProbeHash = 0;
mutable bool TransportValid = false, TransportProbesValid = false;
mutable Renderer::Matrix4 TransportProjection;
mutable RenderSettings TransportSettings;
mutable Techniques::DDGISettings TransportProbeSettings;
mutable float TransportProbeDistance = 0;

struct TransportCommit
{
    unsigned Pixel = 0, Reservoir = 0, Probe = 0, Samples = 0, ProbeCursor = 0;
    bool Probes = false;
    std::uint64_t Hash = 0;
    Renderer::Matrix4 Projection;
    RenderSettings Settings;
};
template <class T> static void HashTransportBytes(std::uint64_t& hash, const std::vector<T>& values)
{
    const unsigned char* first = reinterpret_cast<const unsigned char*>(values.data());
    const std::size_t count = values.size() * sizeof(T);
    for (std::size_t i = 0; i < count; ++i)
    {
        hash ^= first[i];
        hash *= 1099511628211ull;
    }
    hash ^= count;
    hash *= 1099511628211ull;
}
static std::uint64_t TransportSceneHash(const DxrTransportScene& scene)
{
    std::uint64_t hash = 14695981039346656037ull;

    HashTransportBytes(hash, scene.Geometry.Triangles);
    HashTransportBytes(hash, scene.Geometry.Materials);
    HashTransportBytes(hash, scene.Geometry.CoverageTexels);
    HashTransportBytes(hash, scene.Shading.Surfaces);
    HashTransportBytes(hash, scene.Shading.Texels);
    HashTransportBytes(hash, scene.Materials);
    HashTransportBytes(hash, scene.Lights);
    return hash;
}
bool EnsureTransportBuffer(TransportBuffer& buffer, std::uint64_t bytes, bool writable, std::string& error) const
{
    bytes = std::max<std::uint64_t>(bytes, 256);
    if (buffer.Resource && buffer.Bytes == bytes)
    {
        return true;
    }
    ComPtr<ID3D12Resource> candidate;
    if (!CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                      writable ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE, candidate,
                      error))
    {
        return false;
    }
    buffer.Resource = std::move(candidate);
    buffer.Bytes = bytes;
    return true;
}
bool RecordTransport(ID3D12GraphicsCommandList4* commands, D3D12_DISPATCH_RAYS_DESC dispatch, const Scene& scene,
                     const DxrTransportScene& data, const Camera& camera, const RenderSettings& requested,
                     std::uint64_t sceneHash, ComPtr<ID3D12Resource>& uniform, TransportCommit& commit,
                     std::string& error) const
{
    Evans::RayTracing::RenderSettings settings = requested;
    settings.PathTracing = Techniques::SanitizePathTracingSettings(settings.PathTracing);
    settings.Denoising = Techniques::SanitizeDenoisingSettings(settings.Denoising);
    settings.DDGI = Techniques::SanitizeDDGISettings(settings.DDGI);
    unsigned long long hash = sceneHash;
    const float sky[]{scene.BackgroundTop.X,    scene.BackgroundTop.Y,    scene.BackgroundTop.Z,
                      scene.BackgroundBottom.X, scene.BackgroundBottom.Y, scene.BackgroundBottom.Z};
    for (float value : sky)
    {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        hash ^= bits;
        hash *= 1099511628211ull;
    }
    const std::uint64_t pixels = std::uint64_t(settings.Width) * settings.Height;
    const bool resized = TransportWidth != settings.Width || TransportHeight != settings.Height;
    if (resized)
    {
        TransportValid = false;
        TransportRead = TransportReservoirRead = 0;
    }
    for (Evans::RayTracing::DxrRayTracingRHI::Impl::TransportBuffer& buffer : TransportPixels)
    {
        if (!EnsureTransportBuffer(buffer, pixels * sizeof(DxrTransportPixel), true, error))
        {
            return false;
        }
    }
    for (Evans::RayTracing::DxrRayTracingRHI::Impl::TransportBuffer& buffer : TransportReservoirs)
    {
        if (!EnsureTransportBuffer(buffer, pixels * sizeof(Renderer::Float4), true, error))
        {
            return false;
        }
    }
    TransportWidth = settings.Width;
    TransportHeight = settings.Height;
    if (!TransportDummyRead.Resource)
    {
        std::array<std::uint8_t, 256> zero{};
        if (!CreateUploadBuffer(zero.data(), zero.size(), TransportDummyRead.Resource, error))
        {
            return false;
        }
        TransportDummyRead.Bytes = zero.size();
    }
    if (!TransportDummyWrite.Resource)
    {
        if (!CreateBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, TransportDummyWrite.Resource, error))
        {
            return false;
        }
        TransportDummyWrite.Bytes = 256;
    }
    DxrTransportConstants constants{};
    Evans::Renderer::PathTracingConstants& path = constants.Path;
    const Evans::RayTracing::Float3 forward = Normalize(camera.Target - camera.Position),
                                    right = Normalize(Cross(forward, camera.Up)), up = Normalize(Cross(right, forward));
    constexpr float Pi = 3.14159265358979323846f;
    const float halfHeight = std::tan(camera.VerticalFieldOfViewDegrees * Pi / 360),
                halfWidth = halfHeight * settings.Width / settings.Height;
    constants.CameraPosition = {camera.Position.X, camera.Position.Y, camera.Position.Z, 0};
    constants.CameraForward = {forward.X, forward.Y, forward.Z, halfHeight};
    constants.CameraRight = {right.X, right.Y, right.Z, halfWidth};
    constants.CameraUp = {up.X, up.Y, up.Z, 0};
    // The camera-ray implementation uses its basis directly. This projection is
    // retained only for reprojection; rows map the camera's forward axis to +W.
    const float nearPlane = 0.001f, farPlane = std::max(settings.PathTracing.MaximumDistance, nearPlane * 2),
                scale = farPlane / (farPlane - nearPlane);
    path.ViewProjection.Values = {right.X / halfWidth, right.Y / halfWidth,
                                  right.Z / halfWidth, -Dot(right, camera.Position) / halfWidth,
                                  up.X / halfHeight,   up.Y / halfHeight,
                                  up.Z / halfHeight,   -Dot(up, camera.Position) / halfHeight,
                                  forward.X * scale,   forward.Y * scale,
                                  forward.Z * scale,   -Dot(forward, camera.Position) * scale - nearPlane * scale,
                                  forward.X,           forward.Y,
                                  forward.Z,           -Dot(forward, camera.Position)};
    const bool sameScene =
        TransportValid && TransportHash == hash && TransportSettings.ShadowsEnabled == settings.ShadowsEnabled &&
        TransportSettings.ShadowStrength == settings.ShadowStrength && TransportSettings.UseDDGI == settings.UseDDGI &&
        TransportSettings.GIIntensity == settings.GIIntensity;
    const bool sameTransport = sameScene &&
                               Techniques::SamePathTransport(TransportSettings.PathTracing, settings.PathTracing) &&
                               TransportSettings.MaxReflectionBounces == settings.MaxReflectionBounces &&
                               (!settings.UseDDGI || TransportSettings.DDGI == settings.DDGI);
    const bool accumulation = sameTransport && settings.PathTracing.Accumulate && !settings.UseDDGI &&
                              TransportProjection.Values == path.ViewProjection.Values;
    const unsigned previous =
        accumulation && TransportSamples <= settings.PathTracing.AccumulationLimit ? TransportSamples : 0;
    const unsigned samples = std::min(settings.SamplesPerPixel, settings.PathTracing.AccumulationLimit - previous);
    path.Viewport = {float(settings.Width), float(settings.Height), 1.0f / settings.Width, 1.0f / settings.Height};
    path.Trace = {settings.PathTracing.MaximumDistance, settings.PathTracing.NormalBias,
                  settings.PathTracing.MaximumDistance, 0};
    path.Background = {scene.BackgroundTop.X, scene.BackgroundTop.Y, scene.BackgroundTop.Z, 1};
    constants.BackgroundBottom = {scene.BackgroundBottom.X, scene.BackgroundBottom.Y, scene.BackgroundBottom.Z, 1};
    path.SceneCounts = {0, unsigned(data.Geometry.Triangles.size()), unsigned(data.Geometry.Materials.size()),
                        unsigned(data.Geometry.CoverageTexels.size())};
    path.ShadingCounts = {unsigned(data.Shading.Surfaces.size()), unsigned(data.Materials.size()),
                          unsigned(data.Shading.Texels.size()), unsigned(data.Lights.size())};
    path.Sampling = {previous, samples, std::min(settings.MaxReflectionBounces + 1u, 32u), settings.PathTracing.Seed};
    if (!settings.PathTracing.Accumulate || settings.UseDDGI)
    {
        path.Sampling.W ^= TransportSequence * 0x9e3779b9u;
    }
    path.Options = {unsigned(settings.PathTracing.Material), 0,
                    settings.ShadowsEnabled && settings.ShadowStrength > 0 ? 1u : 0u, 0};
    path.Importance = data.Shading.Importance;
    path.Material.Z = settings.ShadowStrength;
    const bool environment = path.Importance.W ? data.Shading.ImportanceWeights.X > 0
                                               : scene.BackgroundTop.X > 0 || scene.BackgroundTop.Y > 0 ||
                                                     scene.BackgroundTop.Z > 0 || scene.BackgroundBottom.X > 0 ||
                                                     scene.BackgroundBottom.Y > 0 || scene.BackgroundBottom.Z > 0;
    const bool emissive = data.Shading.ImportanceWeights.Y > 0;
    path.EmitterSampling = {environment ? (emissive ? 0.5f : 1.0f) : 0, emissive ? (environment ? 0.5f : 1.0f) : 0, 0,
                            0};
    path.ReservoirPreviousViewProjection = TransportProjection;
    const Evans::Techniques::ReSTIRSettings& reservoir = settings.PathTracing.ReSTIR;
    path.ReservoirControl = {unsigned(reservoir.Mode), reservoir.Candidates, reservoir.SpatialNeighbors,
                             sameTransport && reservoir.Temporal ? 1u : 0u};
    path.ReservoirSampling = {float(reservoir.HistoryLimit * reservoir.Candidates), reservoir.SpatialRadius,
                              float(TransportSequence), 0.0001f};
    constants.Stage = {0, sameTransport && TransportSettings.Denoising == settings.Denoising ? 1u : 0u,
                       settings.GammaCorrection ? 1u : 0u, settings.UseDDGI ? 1u : 0u};
    const Evans::Techniques::DenoisingSettings& denoising = settings.Denoising;
    constants.Denoising = {denoising.HistoryWeight, denoising.DepthTolerance, denoising.NormalThreshold,
                           float(denoising.MaximumFrames)};
    constants.Filtering = {denoising.LuminanceSigma, denoising.NormalPower,
                           std::clamp(settings.GIIntensity, 0.0f, 4.0f), 0};
    unsigned probeWidth = 1, probeHeight = 1, probeWrite = TransportProbeRead;
    if (settings.UseDDGI)
    {
        const Evans::Techniques::DDGISettings& probes = settings.DDGI;
        const unsigned int count = probes.CountX * probes.CountY * probes.CountZ;
        const unsigned int columns = std::max(1u, unsigned(std::ceil(std::sqrt(double(count)))));
        probeWidth = columns * 10;
        const unsigned int halfHeight = ((count + columns - 1) / columns) * 10;
        const unsigned int metadataRows = (count + probeWidth - 1) / probeWidth;
        probeHeight = halfHeight * 2 + metadataRows;
        const unsigned long long bytes = std::uint64_t(probeWidth) * probeHeight * sizeof(Renderer::Float4);
        if (TransportProbes[0].Bytes != std::max<std::uint64_t>(bytes, 256))
        {
            TransportProbesValid = false;
        }
        for (Evans::RayTracing::DxrRayTracingRHI::Impl::TransportBuffer& buffer : TransportProbes)
        {
            if (!EnsureTransportBuffer(buffer, bytes, true, error))
            {
                return false;
            }
        }
        if (!EnsureTransportBuffer(
                TransportProbeRays,
                std::uint64_t(probes.RaysPerProbe) * probes.ProbesPerFrame * sizeof(Renderer::Float4), true, error))
        {
            return false;
        }
        const bool reuse = TransportProbesValid && TransportProbeHash == hash && TransportProbeSettings == probes &&
                           TransportProbeDistance == path.Trace.X;
        const unsigned int cursor = reuse ? TransportProbeCursor : 0;
        constants.DDGIOrigin = {probes.Center[0] - probes.Spacing[0] * (probes.CountX - 1) * 0.5f,
                                probes.Center[1] - probes.Spacing[1] * (probes.CountY - 1) * 0.5f,
                                probes.Center[2] - probes.Spacing[2] * (probes.CountZ - 1) * 0.5f, probes.Hysteresis};
        constants.DDGISpacing = {probes.Spacing[0], probes.Spacing[1], probes.Spacing[2], probes.DistanceExponent};
        constants.DDGIEnvironment = {probes.Environment[0], probes.Environment[1], probes.Environment[2],
                                     probes.ViewBias};
        constants.DDGIRelocation = {probes.MinimumFrontfaceDistance, probes.BackfaceThreshold,
                                    probes.Relocation ? 1.0f : 0.0f, reuse ? 1.0f : 0.0f};
        constants.DDGIGrid = {probes.CountX, probes.CountY, probes.CountZ, count};
        constants.DDGIUpdate = {cursor, probes.ProbesPerFrame, probes.RaysPerProbe, TransportSequence};
        constants.DDGIAtlas = {probeWidth, halfHeight, metadataRows, 1};
        probeWrite = 1u - TransportProbeRead;
        commit.ProbeCursor = (cursor + probes.ProbesPerFrame) % count;
    }
    struct Phase
    {
        unsigned Kind, Input, Output, ReservoirInput, ReservoirOutput;
    };
    std::vector<Phase> phases;
    unsigned input = TransportRead, output = (TransportRead + 1) % 3;
    const unsigned firstReservoir = (TransportReservoirRead + 1) % 3, finalReservoir = (TransportReservoirRead + 2) % 3;
    const bool useReservoir = reservoir.Mode != Techniques::ReSTIRMode::Disabled;
    if (settings.UseDDGI)
    {
        phases.push_back({10, input, output, TransportReservoirRead, firstReservoir});
        phases.push_back({11, input, output, TransportReservoirRead, firstReservoir});
    }
    if (useReservoir)
    {
        phases.push_back({0, input, output, TransportReservoirRead, firstReservoir});
        phases.push_back({1, input, output, firstReservoir, finalReservoir});
    }
    const unsigned int sampledReservoir = useReservoir ? finalReservoir : TransportReservoirRead;
    phases.push_back({2, input, output, sampledReservoir, firstReservoir});
    input = output;
    output = (TransportRead + 2) % 3;
    if (settings.Denoising.Enabled)
    {
        phases.push_back({3, input, output, sampledReservoir, firstReservoir});
        std::swap(input, output);
        for (unsigned i = 0; i < settings.Denoising.Iterations; ++i)
        {
            phases.push_back({4 + i, input, output, sampledReservoir, firstReservoir});
            std::swap(input, output);
        }
    }
    phases.push_back({9, input, output, sampledReservoir, firstReservoir});
    constexpr std::uint64_t ConstantStride =
        AlignUp(sizeof(DxrTransportConstants), D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    std::vector<std::uint8_t> packed(phases.size() * ConstantStride);
    for (std::size_t i = 0; i < phases.size(); ++i)
    {
        Evans::RayTracing::DxrTransportConstants frame = constants;
        frame.Stage.X = phases[i].Kind;
        if (frame.Stage.X < 10 && settings.UseDDGI)
        {
            frame.DDGIRelocation.W = 1;
        }
        std::memcpy(packed.data() + i * ConstantStride, &frame, sizeof(frame));
    }
    if (!CreateUploadBuffer(packed.data(), packed.size(), uniform, error))
    {
        return false;
    }
    std::function<void(const Evans::RayTracing::DxrRayTracingRHI::Impl::TransportBuffer&, bool)> write =
        [&](const TransportBuffer& buffer, bool begin)
    {
        const D3D12_RESOURCE_BARRIER barrier = TransitionBarrier(
            buffer.Resource.Get(),
            begin ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            begin ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        commands->ResourceBarrier(1, &barrier);
    };
    const unsigned long long readDummy = TransportDummyRead.Resource->GetGPUVirtualAddress(),
                             writeDummy = TransportDummyWrite.Resource->GetGPUVirtualAddress();
    for (std::size_t i = 0; i < phases.size(); ++i)
    {
        const Phase& phase = phases[i];
        const TransportBuffer* destination = nullptr;
        if (phase.Kind < 2)
        {
            destination = &TransportReservoirs[phase.ReservoirOutput];
        }
        else if (phase.Kind < 9)
        {
            destination = &TransportPixels[phase.Output];
        }
        else if (phase.Kind == 10)
        {
            destination = &TransportProbeRays;
        }
        else if (phase.Kind == 11)
        {
            destination = &TransportProbes[probeWrite];
        }
        if (destination)
        {
            write(*destination, true);
        }
        commands->SetComputeRootShaderResourceView(
            10, TransportValid ? TransportPixels[TransportRead].Resource->GetGPUVirtualAddress() : readDummy);
        commands->SetComputeRootShaderResourceView(
            11, phase.Kind >= 3 && phase.Kind <= 9 ? TransportPixels[phase.Input].Resource->GetGPUVirtualAddress()
                                                   : readDummy);
        commands->SetComputeRootShaderResourceView(
            12, useReservoir ? TransportReservoirs[phase.ReservoirInput].Resource->GetGPUVirtualAddress() : readDummy);
        commands->SetComputeRootShaderResourceView(
            13,
            settings.UseDDGI
                ? TransportProbes[phase.Kind >= 10 ? TransportProbeRead : probeWrite].Resource->GetGPUVirtualAddress()
                : readDummy);
        commands->SetComputeRootShaderResourceView(
            14, phase.Kind == 11 ? TransportProbeRays.Resource->GetGPUVirtualAddress() : readDummy);
        commands->SetComputeRootUnorderedAccessView(
            15, phase.Kind >= 2 && phase.Kind < 9 ? destination->Resource->GetGPUVirtualAddress() : writeDummy);
        commands->SetComputeRootUnorderedAccessView(16, phase.Kind < 2 ? destination->Resource->GetGPUVirtualAddress()
                                                                       : writeDummy);
        commands->SetComputeRootUnorderedAccessView(17, phase.Kind >= 10 ? destination->Resource->GetGPUVirtualAddress()
                                                                         : writeDummy);
        commands->SetComputeRootConstantBufferView(18, uniform->GetGPUVirtualAddress() + i * ConstantStride);
        dispatch.Width = phase.Kind == 10 ? settings.DDGI.RaysPerProbe : phase.Kind == 11 ? probeWidth : settings.Width;
        dispatch.Height = phase.Kind == 10   ? settings.DDGI.ProbesPerFrame
                          : phase.Kind == 11 ? probeHeight
                                             : settings.Height;
        commands->DispatchRays(&dispatch);
        if (destination)
        {
            write(*destination, false);
        }
    }
    commit.Pixel = input;
    commit.Reservoir = useReservoir ? finalReservoir : TransportReservoirRead;
    commit.Probe = probeWrite;
    commit.Probes = settings.UseDDGI;
    commit.Samples = previous + samples;
    commit.Hash = hash;
    commit.Projection = path.ViewProjection;
    commit.Settings = settings;
    return true;
}
void CommitTransport(const TransportCommit& commit) const
{
    TransportRead = commit.Pixel;
    TransportReservoirRead = commit.Reservoir;
    TransportSamples = commit.Samples;
    TransportHash = commit.Hash;
    TransportProjection = commit.Projection;
    TransportSettings = commit.Settings;
    TransportValid = true;
    ++TransportSequence;
    if (commit.Probes)
    {
        TransportProbeRead = commit.Probe;
        TransportProbeCursor = commit.ProbeCursor;
        TransportProbesValid = true;
        TransportProbeHash = commit.Hash;
        TransportProbeSettings = commit.Settings.DDGI;
        TransportProbeDistance = commit.Settings.PathTracing.MaximumDistance;
    }
}
