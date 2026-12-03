#ifndef EVANS_OPENGLES_LUMEN_TRANSLUCENT_RECEIVER
#define EVANS_OPENGLES_LUMEN_TRANSLUCENT_RECEIVER

// GLES material shaders consume the GPU lighting volume as one filtered texture;
// storage buffers are needed only by the separate probe integration producer.
uniform highp mat4 LumenVolumeCamera, LumenVolumeInverse;
uniform highp uvec4 LumenVolumeCells;
uniform highp vec4 LumenVolumeDepth, LumenVolumeExtent;
uniform highp sampler2D LumenVolumeSH;
const highp float LumenDielectricReflectance = 0.04;
highp vec3 LumenTranslucentIrradiance(highp vec3 position, highp vec3 normal)
{
    if (LumenVolumeCells.w == 0u)
    {
        return vec3(0.0);
    }
    highp vec4 clip = LumenVolumeCamera * vec4(position, 1.0);
    if (clip.w <= LumenVolumeExtent.z)
    {
        return vec3(0.0);
    }
    highp vec3 ndc = clip.xyz / clip.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0)
    {
        return vec3(0.0);
    }
    highp vec4 nearH = LumenVolumeInverse * vec4(ndc.xy, 0.0, 1.0), farH = LumenVolumeInverse * vec4(ndc.xy, 1.0, 1.0);
    if (min(abs(nearH.w), abs(farH.w)) <= LumenVolumeExtent.z)
    {
        return vec3(0.0);
    }
    highp vec3 start = nearH.xyz / nearH.w;
    highp float extent = min(length(farH.xyz / farH.w - start), LumenVolumeDepth.x),
                distanceToStart = length(position - start);
    if (extent <= LumenVolumeExtent.z || distanceToStart > extent)
    {
        return vec3(0.0);
    }
    highp vec2 uv = vec2(ndc.x + 1.0, 1.0 - ndc.y) * 0.5;
    highp vec3 cell =
        vec3(uv * vec2(LumenVolumeCells.xy),
             pow(clamp(distanceToStart / extent, 0.0, 1.0), 1.0 / LumenVolumeDepth.y) * float(LumenVolumeCells.z)) -
        0.5;
    cell = clamp(cell, vec3(0.0), vec3(LumenVolumeCells.xyz) - 1.0);
    highp float z0 = floor(cell.z), z1 = min(z0 + 1.0, float(LumenVolumeCells.z - 1u));
    highp vec3 n = normal * inversesqrt(max(dot(normal, normal), LumenVolumeExtent.w));
    const highp float IrradiancePi = 3.14159265358979323846;
    const int TermCount = 9;
    highp float terms[TermCount] = float[](
        sqrt(1.0 / (4.0 * IrradiancePi)), sqrt(3.0 / (4.0 * IrradiancePi)) * n.y,
        sqrt(3.0 / (4.0 * IrradiancePi)) * n.z, sqrt(3.0 / (4.0 * IrradiancePi)) * n.x,
        sqrt(15.0 / (4.0 * IrradiancePi)) * n.x * n.y, sqrt(15.0 / (4.0 * IrradiancePi)) * n.y * n.z,
        sqrt(5.0 / (16.0 * IrradiancePi)) * (3.0 * n.z * n.z - 1.0), sqrt(15.0 / (4.0 * IrradiancePi)) * n.x * n.z,
        sqrt(15.0 / (16.0 * IrradiancePi)) * (n.x * n.x - n.y * n.y));
    highp vec3 sum = vec3(0.0);

    const uint VolumeVisibilityBit = 2u;
    if ((LumenVolumeCells.w & VolumeVisibilityBit) != 0u)
    {
        uvec3 base = uvec3(floor(cell));
        highp vec3 fraction = fract(cell);
        // Explicit corners retain each probe's visibility certificate. Missing
        // corners stay missing instead of renormalizing SH from another side.
        for (uint corner = 0u; corner < 8u; ++corner)
        {
            uvec3 bit = uvec3(corner & 1u, (corner >> 1u) & 1u, corner >> 2u),
                  p = min(base + bit, LumenVolumeCells.xyz - 1u);
            highp vec3 weights = mix(1.0 - fraction, fraction, notEqual(bit, uvec3(0u)));
            highp float weight = weights.x * weights.y * weights.z;
            if (weight <= 0.0)
            {
                continue;
            }
            uint row = p.z * LumenVolumeCells.y + p.y;
            highp float support = texelFetch(LumenVolumeSH, ivec2(p.x, row), 0).a;
            if (support <= 0.0)
            {
                continue;
            }
            highp vec2 clipXY = vec2(2.0 * (float(p.x) + 0.5) / float(LumenVolumeCells.x) - 1.0,
                                     1.0 - 2.0 * (float(p.y) + 0.5) / float(LumenVolumeCells.y));
            highp vec4 a = LumenVolumeInverse * vec4(clipXY, 0.0, 1.0), b = LumenVolumeInverse * vec4(clipXY, 1.0, 1.0);
            if (min(abs(a.w), abs(b.w)) <= LumenVolumeExtent.z)
            {
                continue;
            }
            highp vec3 begin = a.xyz / a.w, axis = b.xyz / b.w - begin;
            highp float span = length(axis);
            if (isnan(span) || isinf(span) || span <= LumenVolumeExtent.z)
            {
                continue;
            }
            highp float depth = pow((float(p.z) + 0.5) / float(LumenVolumeCells.z), LumenVolumeDepth.y);
            highp vec3 probe = begin + axis * (depth * min(span, LumenVolumeDepth.x) / span);
            highp float separation = length(position - probe);
            if (isnan(separation) || isinf(separation) || separation > support)
            {
                continue;
            }
            for (int band = 0; band < TermCount; ++band)
            {
                sum += weight * terms[band] *
                       texelFetch(LumenVolumeSH, ivec2(p.x + uint(band) * LumenVolumeCells.x, row), 0).rgb;
            }
        }
        return max(sum, vec3(0.0)) * LumenVolumeDepth.z / (IrradiancePi * LumenVolumeDepth.w);
    }
    for (int band = 0; band < TermCount; ++band)
    {
        highp float column = float(band) * float(LumenVolumeCells.x) + cell.x + 0.5;
        highp vec2 first = vec2(column, z0 * float(LumenVolumeCells.y) + cell.y + 0.5) / LumenVolumeExtent.xy;
        highp vec2 second = vec2(column, z1 * float(LumenVolumeCells.y) + cell.y + 0.5) / LumenVolumeExtent.xy;
        sum += terms[band] *
               mix(textureLod(LumenVolumeSH, first, 0.0).rgb, textureLod(LumenVolumeSH, second, 0.0).rgb, cell.z - z0);
    }
    return max(sum, vec3(0.0)) * LumenVolumeDepth.z / (IrradiancePi * LumenVolumeDepth.w);
}

#endif // EVANS_OPENGLES_LUMEN_TRANSLUCENT_RECEIVER
