#ifndef EVANS_METAL_MATERIAL_TANGENT
#define EVANS_METAL_MATERIAL_TANGENT

// Material tangent survives deferred reconstruction through octahedral encoding.
float3 LobeUnit(float3 value, float3 fallback)
{
    float square = dot(value, value);
    return square > 1.0e-20 ? value * rsqrt(square) : fallback;
}
float3 LobeTangent(float3 normal, float3 px, float3 py, float2 ux, float2 uy, float2 rotation)
{
    normal = LobeUnit(normal, float3(0, 1, 0));
    float3 helper = abs(normal.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 fallback = LobeUnit(cross(helper, normal), float3(1, 0, 0));
    float determinant = ux.x * uy.y - ux.y * uy.x;
    float3 tangent = abs(determinant) > 1.0e-12 ? (px * uy.y - py * ux.y) / determinant : fallback;
    tangent = LobeUnit(tangent - normal * dot(tangent, normal), fallback);
    return tangent * rotation.x + cross(normal, tangent) * rotation.y;
}
float2 LobeOctEncode(float3 direction)
{
    direction /= max(abs(direction.x) + abs(direction.y) + abs(direction.z), 1.0e-20);
    float2 signXY = float2(direction.x >= 0 ? 1 : -1, direction.y >= 0 ? 1 : -1);
    return direction.z >= 0 ? direction.xy : (1.0 - abs(direction.yx)) * signXY;
}
float3 LobeOctDecode(float2 encoded)
{
    float3 direction = float3(encoded, 1.0 - abs(encoded.x) - abs(encoded.y));
    float fold = max(-direction.z, 0.0);
    direction.x += direction.x >= 0 ? -fold : fold;
    direction.y += direction.y >= 0 ? -fold : fold;
    return LobeUnit(direction, float3(1, 0, 0));
}
float4 PackSurfaceAnisotropy(float3 normal, float3 px, float3 py, float2 ux, float2 uy, float4 shape)
{
    return float4(shape.x, LobeOctEncode(LobeTangent(normal, px, py, ux, uy, shape.yz)), shape.w);
}

#endif // EVANS_METAL_MATERIAL_TANGENT
