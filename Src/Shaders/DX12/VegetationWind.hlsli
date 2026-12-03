#ifndef EVANS_VEGETATION_WIND
#define EVANS_VEGETATION_WIND
float3 VegetationOffset(float3 world, float height, float4 wind, float4 gust, float referenceHeight, float time)
{
    float phase = dot(world.xz, wind.xy) * 6.2831853 / max(gust.x, 1.0) - time * 1.7;
    float wave = 0.55 + gust.y * (0.35 * sin(phase) + 0.22 * sin(phase * 0.47 + 1.3));
    float flutter = gust.z * sin(time * 7.1 + world.x * 1.83 + world.z * 2.17);
    float bend =
        clamp(wind.w * (wave + flutter) * height * height / max(referenceHeight, 0.1), -height * 0.6, height * 0.6);
    return float3(wind.x * bend, -abs(bend) * 0.22, wind.y * bend);
}

void DeformVegetationVertex(inout float4 position, inout float3 normal, float localY, float uvHeight,
                           float4 wind, float4 gust)
{
    if (gust.w < 0.5)
    {
        return;
    }
    float height = max(0.0, gust.w < 1.5 ? uvHeight : localY);
    float3 offset = VegetationOffset(position.xyz, height, wind, gust, gust.w < 1.5 ? 1.0 : 14.0, wind.z);
    position.xyz += offset;
    normal.y -= dot(normal.xz, offset.xz) * (2.0 / max(height, 0.01));
}
#endif
