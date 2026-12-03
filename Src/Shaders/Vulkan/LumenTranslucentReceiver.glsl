#ifndef EVANS_VULKAN_LUMEN_TRANSLUCENT_RECEIVER
#define EVANS_VULKAN_LUMEN_TRANSLUCENT_RECEIVER

// Low-frequency Lumen translucency. This native GLSL consumer reconstructs the
// nine real SH terms after clamped trilinear interpolation of the froxel grid.
layout(set = 3, binding = 4, std140, row_major) uniform LumenTranslucency
{
    mat4 LumenVolumeCamera, LumenVolumeInverse;
    uvec4 LumenVolumeCells;
    vec4 LumenVolumeDepth, LumenVolumeExtent;
};
layout(set = 3, binding = 5) uniform sampler2D LumenVolumeSH;
const float LumenDielectricReflectance = 0.04;
vec3 LumenTranslucentIrradiance(vec3 position, vec3 normal)
{
    if (LumenVolumeCells.w == 0u)
    {
        return vec3(0);
    }
    vec4 projected = LumenVolumeCamera * vec4(position, 1);
    if (projected.w <= LumenVolumeExtent.z)
    {
        return vec3(0);
    }
    vec3 clip = projected.xyz / projected.w;
    if (any(greaterThan(abs(clip.xy), vec2(1))) || clip.z < 0 || clip.z > 1)
    {
        return vec3(0);
    }
    vec4 startH = LumenVolumeInverse * vec4(clip.xy, 0, 1), stopH = LumenVolumeInverse * vec4(clip.xy, 1, 1);
    if (min(abs(startH.w), abs(stopH.w)) <= LumenVolumeExtent.z)
    {
        return vec3(0);
    }
    vec3 start = startH.xyz / startH.w;
    float span = min(length(stopH.xyz / stopH.w - start), LumenVolumeDepth.x),
          distanceToStart = length(position - start);
    if (span <= LumenVolumeExtent.z || distanceToStart > span)
    {
        return vec3(0);
    }
    vec2 uv = vec2(clip.x + 1, 1 - clip.y) * 0.5;
    vec3 grid = vec3(uv * vec2(LumenVolumeCells.xy),
                     pow(clamp(distanceToStart / span, 0, 1), 1 / LumenVolumeDepth.y) * float(LumenVolumeCells.z)) -
                0.5;
    grid = clamp(grid, vec3(0), vec3(LumenVolumeCells.xyz) - 1);
    float first = floor(grid.z), second = min(first + 1, float(LumenVolumeCells.z - 1u));
    vec3 n = normal * inversesqrt(max(dot(normal, normal), LumenVolumeExtent.w));
    const float ShPi = 3.14159265358979323846;
    const int Coefficients = 9;
    float basis[Coefficients] =
        float[](sqrt(1 / (4 * ShPi)), sqrt(3 / (4 * ShPi)) * n.y, sqrt(3 / (4 * ShPi)) * n.z,
                sqrt(3 / (4 * ShPi)) * n.x, sqrt(15 / (4 * ShPi)) * n.x * n.y, sqrt(15 / (4 * ShPi)) * n.y * n.z,
                sqrt(5 / (16 * ShPi)) * (3 * n.z * n.z - 1), sqrt(15 / (4 * ShPi)) * n.x * n.z,
                sqrt(15 / (16 * ShPi)) * (n.x * n.x - n.y * n.y));
    vec3 incoming = vec3(0);

    const uint VolumeVisibilityBit = 2u;
    if ((LumenVolumeCells.w & VolumeVisibilityBit) != 0u)
    {
        uvec3 base = uvec3(floor(grid));
        vec3 fraction = fract(grid);
        // Evaluate certificates before interpolating SH. Rejected corners keep
        // their original kernel mass at zero, preventing light across surfaces.
        for (uint corner = 0u; corner < 8u; ++corner)
        {
            uvec3 bit = uvec3(corner & 1u, (corner >> 1u) & 1u, corner >> 2u),
                  p = min(base + bit, LumenVolumeCells.xyz - 1u);
            vec3 weights = mix(1.0 - fraction, fraction, notEqual(bit, uvec3(0u)));
            float weight = weights.x * weights.y * weights.z;
            if (weight <= 0.0)
            {
                continue;
            }
            uint row = p.z * LumenVolumeCells.y + p.y;
            float support = texelFetch(LumenVolumeSH, ivec2(p.x, row), 0).a;
            if (support <= 0.0)
            {
                continue;
            }
            vec2 clipXY = vec2(2.0 * (float(p.x) + 0.5) / float(LumenVolumeCells.x) - 1.0,
                               1.0 - 2.0 * (float(p.y) + 0.5) / float(LumenVolumeCells.y));
            vec4 a = LumenVolumeInverse * vec4(clipXY, 0, 1), b = LumenVolumeInverse * vec4(clipXY, 1, 1);
            if (min(abs(a.w), abs(b.w)) <= LumenVolumeExtent.z)
            {
                continue;
            }
            vec3 begin = a.xyz / a.w, axis = b.xyz / b.w - begin;
            float span = length(axis);
            if (isnan(span) || isinf(span) || span <= LumenVolumeExtent.z)
            {
                continue;
            }
            float depth = pow((float(p.z) + 0.5) / float(LumenVolumeCells.z), LumenVolumeDepth.y);
            vec3 probe = begin + axis * (depth * min(span, LumenVolumeDepth.x) / span);
            float separation = length(position - probe);
            if (isnan(separation) || isinf(separation) || separation > support)
            {
                continue;
            }
            for (int coefficient = 0; coefficient < Coefficients; ++coefficient)
            {
                incoming += weight * basis[coefficient] *
                            texelFetch(LumenVolumeSH, ivec2(p.x + uint(coefficient) * LumenVolumeCells.x, row), 0).xyz;
            }
        }
        return max(incoming, vec3(0)) * LumenVolumeDepth.z / (ShPi * LumenVolumeDepth.w);
    }
    for (int coefficient = 0; coefficient < Coefficients; ++coefficient)
    {
        float x = float(coefficient * int(LumenVolumeCells.x)) + grid.x + 0.5;
        vec2 a = vec2(x, first * float(LumenVolumeCells.y) + grid.y + 0.5) / LumenVolumeExtent.xy;
        vec2 b = vec2(x, second * float(LumenVolumeCells.y) + grid.y + 0.5) / LumenVolumeExtent.xy;
        incoming += basis[coefficient] *
                    mix(textureLod(LumenVolumeSH, a, 0).xyz, textureLod(LumenVolumeSH, b, 0).xyz, fract(grid.z));
    }
    return max(incoming, vec3(0)) * LumenVolumeDepth.z / (ShPi * LumenVolumeDepth.w);
}

#endif // EVANS_VULKAN_LUMEN_TRANSLUCENT_RECEIVER
