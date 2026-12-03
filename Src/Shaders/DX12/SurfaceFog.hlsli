#ifndef EVANS_DX12_SURFACE_FOG
#define EVANS_DX12_SURFACE_FOG

// Composite the cumulative fog atlas at the receiver depth.
// Density integration belongs to VolumetricFog; surface coverage is unchanged.
cbuffer SurfaceVolumeParameters : register(b4)
{
    row_major float4x4 VolumeInverseCamera;
    float4 VolumeMedium;
    float4 VolumeAmbientSource;
    float4 VolumeDimensions;
    uint4 VolumeSettings;
};
Texture2D<float4> SurfaceVolume : register(t14);
SamplerState SurfaceVolumeSampler : register(s1);
static const float VolumeDistanceFloor = 1.0e-6f;
static const float VolumeHalfFloatLimit = 65504.0f;

float3 VolumePoint(float2 ndcXY, float depth)
{
    float4 homogeneous = mul(VolumeInverseCamera, float4(ndcXY, depth, 1));
    return homogeneous.xyz / homogeneous.w;
}
// Paired transport planes keep colored extinction separate from source radiance.
static const uint RgbTransportMode = 2;
float4 VolumeBoundaryTransmission(float2 rayUV, uint endpoint)
{
    if (endpoint == 0)
    {
        return float4(1, 1, 1, 1);
    }
    float2 cell = clamp(rayUV * VolumeDimensions.zw, 0.5f, VolumeDimensions.zw - 0.5f);
    cell.x += (endpoint - 1) * VolumeDimensions.z;
    float2 extent = float2(VolumeDimensions.z * VolumeSettings.y, VolumeDimensions.w);
    cell.y = (cell.y + extent.y) * 0.5;
    return SurfaceVolume.SampleLevel(SurfaceVolumeSampler, cell / extent, 0);
}
float4 VolumeBoundary(float2 rayUV, uint endpoint)
{
    if (endpoint == 0)
    {
        return float4(0, 0, 0, 1);
    }
    float2 cell = clamp(rayUV * VolumeDimensions.zw, 0.5f, VolumeDimensions.zw - 0.5f);
    cell.x += (endpoint - 1) * VolumeDimensions.z;
    float2 extent = float2(VolumeDimensions.z * VolumeSettings.y, VolumeDimensions.w);
    if (VolumeSettings.w == RgbTransportMode)
    {
        cell.y *= 0.5;
    }
    return SurfaceVolume.SampleLevel(SurfaceVolumeSampler, cell / extent, 0);
}
float3 ApplySurfaceFog(float3 incoming, float4 pixelPosition)
{
    if (VolumeSettings.w == 0)
    {
        return incoming;
    }
    float2 rayUV = pixelPosition.xy / VolumeDimensions.xy;
    float2 ndcXY = float2(rayUV.x * 2 - 1, 1 - rayUV.y * 2);
    float3 start = VolumePoint(ndcXY, 0);
    float fullDistance = min(length(VolumePoint(ndcXY, 1) - start), VolumeMedium.w);
    float fraction =
        saturate(length(VolumePoint(ndcXY, pixelPosition.z) - start) / max(fullDistance, VolumeDistanceFloor));
    float continuousBoundary = fraction * VolumeSettings.y;
    uint boundary = (uint)continuousBoundary;
    float4 integrated = lerp(VolumeBoundary(rayUV, boundary),
                             VolumeBoundary(rayUV, min(boundary + 1, VolumeSettings.y)), continuousBoundary - boundary);
    float3 mediumTransmission = VolumeSettings.w == RgbTransportMode
                                    ? (lerp(VolumeBoundaryTransmission(rayUV, boundary),
                                            VolumeBoundaryTransmission(rayUV, min(boundary + 1, VolumeSettings.y)),
                                            continuousBoundary - boundary))
                                          .rgb
                                    : integrated.aaa;
    return clamp(incoming * mediumTransmission + integrated.rgb, 0, VolumeHalfFloatLimit);
}

#endif // EVANS_DX12_SURFACE_FOG
