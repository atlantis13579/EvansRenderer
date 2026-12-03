#ifndef EVANS_DX11_SURFACE_FOG
#define EVANS_DX11_SURFACE_FOG

// Composite the cumulative fog atlas at the receiver depth.
// Density integration belongs to VolumetricFog; surface coverage is unchanged.
cbuffer SurfaceFogConstants : register(b3)
{
    row_major float4x4 FogInverseViewProjection;
    float4 FogMedium;
    float4 FogSourceRadiance;
    float4 FogViewportGrid;
    uint4 FogOptions;
};
Texture2D<float4> FogAtlas : register(t14);
SamplerState FogLinearClamp : register(s3);
static const float FogMinimumRayLength = 1.0e-6f;
static const float FogMaximumHalfRadiance = 65504.0f;

float3 FogWorldPosition(float2 uv, float depth)
{
    float4 world = mul(FogInverseViewProjection, float4(uv * float2(2, -2) + float2(-1, 1), depth, 1));
    return world.xyz / world.w;
}
// Paired transport planes keep colored extinction separate from source radiance.
static const uint RgbTransportMode = 2;
float4 FogEndpointTransportTransmission(float2 uv, uint endpoint)
{
    if (endpoint == 0)
    {
        return float4(1, 1, 1, 1);
    }
    float2 halfCell = 0.5f / FogViewportGrid.zw;
    float2 atlasUV = clamp(uv, halfCell, 1 - halfCell);
    atlasUV.x = (atlasUV.x + endpoint - 1) / FogOptions.y;
    atlasUV.y = (atlasUV.y + 1.0) * 0.5;
    return FogAtlas.SampleLevel(FogLinearClamp, atlasUV, 0);
}
float4 FogEndpointTransport(float2 uv, uint endpoint)
{
    if (endpoint == 0)
    {
        return float4(0, 0, 0, 1);
    }
    float2 halfCell = 0.5f / FogViewportGrid.zw;
    float2 atlasUV = clamp(uv, halfCell, 1 - halfCell);
    atlasUV.x = (atlasUV.x + endpoint - 1) / FogOptions.y;
    if (FogOptions.w == RgbTransportMode)
    {
        atlasUV.y *= 0.5;
    }
    return FogAtlas.SampleLevel(FogLinearClamp, atlasUV, 0);
}
float3 ApplySurfaceFog(float3 radiance, float4 position)
{
    if (FogOptions.w == 0)
    {
        return radiance;
    }
    float2 uv = position.xy / FogViewportGrid.xy;
    float3 start = FogWorldPosition(uv, 0);
    float extent = min(length(FogWorldPosition(uv, 1) - start), FogMedium.w);
    float endpoint =
        saturate(length(FogWorldPosition(uv, position.z) - start) / max(extent, FogMinimumRayLength)) * FogOptions.y;
    uint lower = (uint)floor(endpoint);
    uint upper = min(lower + 1, FogOptions.y);
    float4 transport = lerp(FogEndpointTransport(uv, lower), FogEndpointTransport(uv, upper), frac(endpoint));
    float3 mediumTransmission = FogOptions.w == RgbTransportMode
                                    ? (lerp(FogEndpointTransportTransmission(uv, lower),
                                            FogEndpointTransportTransmission(uv, upper), frac(endpoint)))
                                          .rgb
                                    : transport.aaa;
    return clamp(radiance * mediumTransmission + transport.rgb, 0, FogMaximumHalfRadiance);
}

#endif // EVANS_DX11_SURFACE_FOG
