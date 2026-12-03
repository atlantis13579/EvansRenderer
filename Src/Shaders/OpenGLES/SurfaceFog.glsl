#ifndef EVANS_OPENGLES_SURFACE_FOG
#define EVANS_OPENGLES_SURFACE_FOG

// Composite the cumulative fog atlas at the receiver depth.
// Density integration belongs to VolumetricFog; surface coverage is unchanged.
uniform mat4 FogInverseCamera;
uniform vec4 FogMedium;
uniform vec4 FogViewGrid;
uniform uvec4 FogControl;
uniform highp sampler2D FogTexture;
const float FogRayEpsilon = 1.0e-6;
const float FogHalfFloatMaximum = 65504.0;

vec3 FogCameraPoint(vec2 uv, float depth)
{
    vec4 h = FogInverseCamera * vec4(uv * 2.0 - 1.0, depth, 1.0);
    return h.xyz / h.w;
}
// Paired transport planes keep colored extinction separate from source radiance.
const uint RgbTransportMode = 2u;
vec4 FogPrefixTransmission(vec2 uv, uint boundary)
{
    if (boundary == 0u)
    {
        return vec4(1, 1, 1, 1);
    }
    vec2 halfCell = vec2(0.5) / FogViewGrid.zw;
    vec2 insideCell = clamp(uv, halfCell, vec2(1.0) - halfCell);
    insideCell.x = (insideCell.x + float(boundary - 1u)) / float(FogControl.y);
    insideCell.y = (insideCell.y + 1.0) * 0.5;
    return textureLod(FogTexture, insideCell, 0.0);
}
vec4 FogPrefix(vec2 uv, uint boundary)
{
    if (boundary == 0u)
    {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    vec2 halfCell = vec2(0.5) / FogViewGrid.zw;
    vec2 insideCell = clamp(uv, halfCell, vec2(1.0) - halfCell);
    insideCell.x = (insideCell.x + float(boundary - 1u)) / float(FogControl.y);
    if (FogControl.w == RgbTransportMode)
    {
        insideCell.y *= 0.5;
    }
    return textureLod(FogTexture, insideCell, 0.0);
}
vec3 ApplySurfaceFog(vec3 surfaceRadiance)
{
    if (FogControl.w == 0u)
    {
        return surfaceRadiance;
    }
    vec2 uv = gl_FragCoord.xy / FogViewGrid.xy;
    vec3 rayStart = FogCameraPoint(uv, 0.0);
    float farDistance = min(length(FogCameraPoint(uv, 1.0) - rayStart), FogMedium.w);
    float surfaceDistance = length(FogCameraPoint(uv, gl_FragCoord.z) - rayStart);
    float slice = clamp(surfaceDistance / max(farDistance, FogRayEpsilon), 0.0, 1.0) * float(FogControl.y);
    uint first = uint(slice);
    vec4 transport = mix(FogPrefix(uv, first), FogPrefix(uv, min(first + 1u, FogControl.y)), slice - float(first));
    vec3 mediumTransmission =
        FogControl.w == RgbTransportMode
            ? (mix(FogPrefixTransmission(uv, first), FogPrefixTransmission(uv, min(first + 1u, FogControl.y)),
                   slice - float(first)))
                  .rgb
            : transport.aaa;
    return clamp(surfaceRadiance * mediumTransmission + transport.rgb, 0.0, FogHalfFloatMaximum);
}

#endif // EVANS_OPENGLES_SURFACE_FOG
