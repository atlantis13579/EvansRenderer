#ifndef EVANS_OPENGLES_MATERIAL_TANGENT
#define EVANS_OPENGLES_MATERIAL_TANGENT

// Material tangent survives deferred reconstruction through octahedral encoding.
vec3 LobeUnit(vec3 value, vec3 fallback)
{
    float square = dot(value, value);
    return square > 1.0e-20 ? value * inversesqrt(square) : fallback;
}
vec3 LobeTangent(vec3 normal, vec3 px, vec3 py, vec2 ux, vec2 uy, vec2 rotation)
{
    normal = LobeUnit(normal, vec3(0, 1, 0));
    vec3 helper = abs(normal.y) < 0.999 ? vec3(0, 1, 0) : vec3(1, 0, 0);
    vec3 fallback = LobeUnit(cross(helper, normal), vec3(1, 0, 0));
    float determinant = ux.x * uy.y - ux.y * uy.x;
    vec3 tangent = abs(determinant) > 1.0e-12 ? (px * uy.y - py * ux.y) / determinant : fallback;
    tangent = LobeUnit(tangent - normal * dot(tangent, normal), fallback);
    return tangent * rotation.x + cross(normal, tangent) * rotation.y;
}
vec2 LobeOctEncode(vec3 direction)
{
    direction /= max(abs(direction.x) + abs(direction.y) + abs(direction.z), 1.0e-20);
    vec2 signXY = vec2(direction.x >= 0.0 ? 1 : -1, direction.y >= 0.0 ? 1 : -1);
    return direction.z >= 0.0 ? direction.xy : (1.0 - abs(direction.yx)) * signXY;
}
vec3 LobeOctDecode(vec2 encoded)
{
    vec3 direction = vec3(encoded, 1.0 - abs(encoded.x) - abs(encoded.y));
    float fold = max(-direction.z, 0.0);
    direction.x += direction.x >= 0.0 ? -fold : fold;
    direction.y += direction.y >= 0.0 ? -fold : fold;
    return LobeUnit(direction, vec3(1, 0, 0));
}
vec4 PackSurfaceAnisotropy(vec3 normal, vec3 px, vec3 py, vec2 ux, vec2 uy, vec4 shape)
{
    return vec4(shape.x, LobeOctEncode(LobeTangent(normal, px, py, ux, uy, shape.yz)), shape.w);
}

#endif // EVANS_OPENGLES_MATERIAL_TANGENT
