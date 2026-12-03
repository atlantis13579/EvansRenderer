#ifndef EVANS_DX12_SHADOW_ATLAS_RECEIVER
#define EVANS_DX12_SHADOW_ATLAS_RECEIVER

// Guarded multi-light depth atlas. Face selection uses the dominant light-space axis.
struct AtlasView
{
    row_major float4x4 Matrix;
    float4 Rectangle;
    float4 Projection;
};
struct AtlasLight
{
    float4 PositionFirst;
    uint4 Metadata;
};
cbuffer ShadowAtlasBlock : register(b11)
{
    AtlasView AtlasViews[96];
    AtlasLight AtlasLights[16];
    uint4 AtlasControl;
    float4 AtlasTexel, AtlasSoftness, AtlasEmitter, AtlasMoments;
};
float AtlasDistance(float depth, float4 projection)
{
    return projection.x > 0.0
               ? projection.x * projection.y / max(projection.y - depth * (projection.y - projection.x), 1.0e-12)
               : depth * projection.y;
}
float2 AtlasDisk(uint sampleIndex, uint count)
{
    float angle = float(sampleIndex) * 2.399963229728653;
    return float2(cos(angle), sin(angle)) * sqrt((float(sampleIndex) + 0.5) / float(max(count, 1u)));
}
float2 AtlasWarp(float depth)
{
    const float Exponent = 5.0;
    return float2((exp(Exponent * depth) - 1.0) / (exp(Exponent) - 1.0),
                  (1.0 - exp(-Exponent * depth)) / (1.0 - exp(-Exponent)));
}
float2 AtlasWarpSlope(float depth)
{
    const float Exponent = 5.0;
    return float2(Exponent * exp(Exponent * depth) / (exp(Exponent) - 1.0),
                  Exponent * exp(-Exponent * depth) / (1.0 - exp(-Exponent)));
}
float AtlasChebyshev(float2 moments, float receiver, float minimumVariance)
{
    float difference = receiver - moments.x;
    if (difference <= 0.0)
    {
        return 1.0;
    }
    float variance = max(moments.y - moments.x * moments.x, minimumVariance);
    return variance / max(variance + difference * difference, 1.0e-20);
}
float AtlasMomentVisibility(float4 moments, float receiver, float varianceFloor, float bleeding, float method)
{
    float visibility = AtlasChebyshev(moments.xy, receiver, varianceFloor);
    if (method > 0.5 && method < 1.5)
    {
        float2 warp = AtlasWarp(clamp(receiver, 0.0, 1.0));
        float2 derivative = AtlasWarpSlope(clamp(receiver, 0.0, 1.0));
        visibility = min(AtlasChebyshev(moments.xy, warp.x, varianceFloor * derivative.x * derivative.x),
                         AtlasChebyshev(moments.zw, warp.y, varianceFloor * derivative.y * derivative.y));
    }
    else if (method > 1.5)
    {
        // A small uniform-depth mixture regularizes the positive moment matrix.
        float4 b = moments * 0.9999 + float4(0.5, 1.0 / 3.0, 0.25, 0.2) * 0.0001;
        float d22 = b.y - b.x * b.x;
        float l32d22 = b.z - b.x * b.y;
        float d33d22 = (b.w - b.y * b.y) * d22 - l32d22 * l32d22;
        if (d22 > 1.0e-8 && d33d22 > 1.0e-12)
        {
            // Solve the Hankel moment system through its LDL transpose factors.
            float l32 = l32d22 / d22;
            float3 polynomial = float3(1.0, receiver - b.x, receiver * receiver - b.y);
            polynomial.z = (polynomial.z - l32 * polynomial.y) * d22 / d33d22;
            polynomial.y = polynomial.y / d22 - l32 * polynomial.z;
            polynomial.x -= dot(polynomial.yz, b.xy);
            if (abs(polynomial.z) > 1.0e-8)
            {
                float p = polynomial.y / polynomial.z, q = polynomial.x / polynomial.z;
                float root = sqrt(max(p * p * 0.25 - q, 0.0));
                float z1 = -0.5 * p - root, z2 = -0.5 * p + root;
                float occlusion = 0.0;
                if (receiver > z1)
                {
                    float first = receiver > z2 ? z1 : receiver;
                    float second = receiver > z2 ? receiver : z1;
                    float denominator = (z2 - second) * (receiver - z1);
                    if (abs(denominator) > 1.0e-12)
                    {
                        float weight = (first * z2 - b.x * (first + z2) + b.y) / denominator;
                        occlusion = (receiver > z2 ? 1.0 : 0.0) + weight;
                        visibility = 1.0 - clamp(occlusion, 0.0, 1.0);
                    }
                }
                else
                {
                    visibility = 1.0;
                }
            }
        }
    }
    return clamp((visibility - bleeding) / max(1.0 - bleeding, 0.0001), 0.0, 1.0);
}

float4 AtlasFetch(Texture2D<float> image, int2 pixel, float4 rectangle)
{
    int2 extent = int2(1.0 / AtlasTexel.xy + 0.5);
    int2 first = int2(rectangle.zw * float2(extent) + 0.5),
         last = int2((rectangle.zw + rectangle.xy) * float2(extent) + 0.5) - 1;
    pixel = clamp(pixel, first, last);
    return image.Load(int3(pixel, 0)).xxxx;
}
float4 AtlasBilinear(Texture2D<float> image, float2 uv, float4 rectangle)
{
    float2 footprint = uv / AtlasTexel.xy - 0.5;
    int2 cell = int2(floor(footprint));
    float2 w = frac(footprint);
    return lerp(
        lerp(AtlasFetch(image, cell, rectangle), AtlasFetch(image, cell + int2(1, 0), rectangle), w.x),
        lerp(AtlasFetch(image, cell + int2(0, 1), rectangle), AtlasFetch(image, cell + int2(1, 1), rectangle), w.x),
        w.y);
}
float AtlasCompare(Texture2D<float> image, float2 uv, float receiver, float4 rectangle)
{
    float2 footprint = uv / AtlasTexel.xy - 0.5;
    int2 cell = int2(floor(footprint));
    float2 w = frac(footprint);
    float a = receiver <= AtlasFetch(image, cell, rectangle).x ? 1.0 : 0.0,
          b = receiver <= AtlasFetch(image, cell + int2(1, 0), rectangle).x ? 1.0 : 0.0;
    float c = receiver <= AtlasFetch(image, cell + int2(0, 1), rectangle).x ? 1.0 : 0.0,
          d = receiver <= AtlasFetch(image, cell + int2(1, 1), rectangle).x ? 1.0 : 0.0;
    return lerp(lerp(a, b, w.x), lerp(c, d, w.x), w.y);
}
float AtlasVisibility(Texture2D<float> image, float encodedLight, float3 world, float bias)
{
    if (encodedLight < 1.5)
    {
        return 1.0;
    }
    uint slot = uint(encodedLight + 0.5) - 2u;
    if (slot >= AtlasControl.x)
    {
        return 1.0;
    }
    AtlasLight light = AtlasLights[slot];
    uint face = 0u;
    if (light.Metadata.x == 6u)
    {
        float3 delta = world - light.PositionFirst.xyz, magnitude = abs(delta);
        if (magnitude.x >= magnitude.y && magnitude.x >= magnitude.z)
        {
            face = delta.x >= 0.0 ? 0u : 1u;
        }
        else if (magnitude.y >= magnitude.z)
        {
            face = delta.y >= 0.0 ? 2u : 3u;
        }
        else
        {
            face = delta.z >= 0.0 ? 4u : 5u;
        }
    }
    AtlasView view = AtlasViews[uint(light.PositionFirst.w) + face];
    float4 clip = mul(view.Matrix, float4(world, 1));
    if (clip.w <= 1.0e-8)
    {
        return 1.0;
    }
    float3 projected = clip.xyz / clip.w;
    float2 local = float2(projected.x + 1.0, 1.0 - projected.y) * 0.5;
    if (any(local < 0.0) || any(local > 1.0) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    float2 uv = local * view.Rectangle.xy + view.Rectangle.zw;
    float receiver = projected.z - bias;
    if (AtlasControl.z == 3u)
    {
        float distance = AtlasDistance(receiver, view.Projection);
        float linearDepth = (distance - view.Projection.x) / max(view.Projection.y - view.Projection.x, 1.0e-8);
        return AtlasMomentVisibility(AtlasBilinear(image, uv, view.Rectangle), clamp(linearDepth, 0.0, 1.0),
                                     AtlasMoments.x, AtlasMoments.y, float(AtlasControl.w));
    }
    if (AtlasControl.z == 0u)
    {
        return receiver <= AtlasFetch(image, int2(floor(uv / AtlasTexel.xy)), view.Rectangle).x ? 1.0 : 0.0;
    }
    if (AtlasControl.z == 1u)
    {
        int radius = int(AtlasTexel.w);
        float sum = 0.0;
        for (int y = -radius; y <= radius; ++y)
        {
            for (int x = -radius; x <= radius; ++x)
            {
                sum += AtlasCompare(image, uv + float2(x, y) * AtlasTexel.xy, receiver, view.Rectangle);
            }
        }
        return sum / float((radius * 2 + 1) * (radius * 2 + 1));
    }
    float distance = AtlasDistance(receiver, view.Projection);
    bool perspective = view.Projection.x > 0.0;
    float2 tilePixels = view.Rectangle.xy / AtlasTexel.xy;
    float2 search = perspective ? AtlasSoftness.z * max(distance - view.Projection.x, 0.0) / max(distance, 1.0e-6) /
                                      view.Projection.zw
                                : AtlasEmitter.x * distance / view.Projection.zw;
    float cap = min(AtlasSoftness.w, max(AtlasEmitter.z - 2.0, 0.0));
    search = min(search * tilePixels, float2(cap, cap));
    uint blockerSamples = max(uint(AtlasSoftness.x), 1u);
    float blockers = 0.0, blockerDistance = 0.0;
    for (uint sampleIndex = 0u; sampleIndex < blockerSamples; ++sampleIndex)
    {
        float2 location = uv + AtlasDisk(sampleIndex, blockerSamples) * search * AtlasTexel.xy;
        float depth = AtlasFetch(image, int2(floor(location / AtlasTexel.xy)), view.Rectangle).x;
        if (depth < receiver)
        {
            blockerDistance += AtlasDistance(depth, view.Projection);
            blockers += 1.0;
        }
    }
    if (blockers == 0.0)
    {
        return 1.0;
    }
    blockerDistance /= blockers;
    float penumbra = perspective ? AtlasSoftness.z * max(distance - blockerDistance, 0.0) / max(blockerDistance, 1.0e-6)
                                 : AtlasEmitter.x * max(distance - blockerDistance, 0.0);
    float2 radius =
        penumbra / view.Projection.zw * (perspective ? view.Projection.x / max(distance, 1.0e-6) : 1.0) * tilePixels;
    float filterCap = min(AtlasEmitter.y, max(AtlasEmitter.z - 2.0, 0.0));
    radius = min(radius, float2(filterCap, filterCap));
    uint filterSamples = max(uint(AtlasSoftness.y), 1u);
    float visible = 0.0;
    for (uint filterIndex = 0u; filterIndex < filterSamples; ++filterIndex)
    {
        visible += AtlasCompare(image, uv + AtlasDisk(filterIndex, filterSamples) * radius * AtlasTexel.xy, receiver,
                                view.Rectangle);
    }
    return visible / float(filterSamples);
}
float AtlasSurfaceVisibility(Texture2D<float> image, float encodedLight, float3 world, float3 normal,
                             float3 towardLight, bool enabled)
{
    if (!enabled)
    {
        return 1.0;
    }
    float cosine = clamp(dot(normal, towardLight) / max(length(normal) * length(towardLight), 1.0e-8), 0.0, 1.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, 0.1);
    float bias = min(AtlasTexel.z + slope * 0.0002, 0.005);
    return 1.0 - 0.55 * (1.0 - AtlasVisibility(image, encodedLight, world, bias));
}
float4 AtlasFetch(Texture2D<float4> image, int2 pixel, float4 rectangle)
{
    int2 extent = int2(1.0 / AtlasTexel.xy + 0.5);
    int2 first = int2(rectangle.zw * float2(extent) + 0.5),
         last = int2((rectangle.zw + rectangle.xy) * float2(extent) + 0.5) - 1;
    pixel = clamp(pixel, first, last);
    return image.Load(int3(pixel, 0));
}
float4 AtlasBilinear(Texture2D<float4> image, float2 uv, float4 rectangle)
{
    float2 footprint = uv / AtlasTexel.xy - 0.5;
    int2 cell = int2(floor(footprint));
    float2 w = frac(footprint);
    return lerp(
        lerp(AtlasFetch(image, cell, rectangle), AtlasFetch(image, cell + int2(1, 0), rectangle), w.x),
        lerp(AtlasFetch(image, cell + int2(0, 1), rectangle), AtlasFetch(image, cell + int2(1, 1), rectangle), w.x),
        w.y);
}
float AtlasCompare(Texture2D<float4> image, float2 uv, float receiver, float4 rectangle)
{
    float2 footprint = uv / AtlasTexel.xy - 0.5;
    int2 cell = int2(floor(footprint));
    float2 w = frac(footprint);
    float a = receiver <= AtlasFetch(image, cell, rectangle).x ? 1.0 : 0.0,
          b = receiver <= AtlasFetch(image, cell + int2(1, 0), rectangle).x ? 1.0 : 0.0;
    float c = receiver <= AtlasFetch(image, cell + int2(0, 1), rectangle).x ? 1.0 : 0.0,
          d = receiver <= AtlasFetch(image, cell + int2(1, 1), rectangle).x ? 1.0 : 0.0;
    return lerp(lerp(a, b, w.x), lerp(c, d, w.x), w.y);
}
float AtlasVisibility(Texture2D<float4> image, float encodedLight, float3 world, float bias)
{
    if (encodedLight < 1.5)
    {
        return 1.0;
    }
    uint slot = uint(encodedLight + 0.5) - 2u;
    if (slot >= AtlasControl.x)
    {
        return 1.0;
    }
    AtlasLight light = AtlasLights[slot];
    uint face = 0u;
    if (light.Metadata.x == 6u)
    {
        float3 delta = world - light.PositionFirst.xyz, magnitude = abs(delta);
        if (magnitude.x >= magnitude.y && magnitude.x >= magnitude.z)
        {
            face = delta.x >= 0.0 ? 0u : 1u;
        }
        else if (magnitude.y >= magnitude.z)
        {
            face = delta.y >= 0.0 ? 2u : 3u;
        }
        else
        {
            face = delta.z >= 0.0 ? 4u : 5u;
        }
    }
    AtlasView view = AtlasViews[uint(light.PositionFirst.w) + face];
    float4 clip = mul(view.Matrix, float4(world, 1));
    if (clip.w <= 1.0e-8)
    {
        return 1.0;
    }
    float3 projected = clip.xyz / clip.w;
    float2 local = float2(projected.x + 1.0, 1.0 - projected.y) * 0.5;
    if (any(local < 0.0) || any(local > 1.0) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    float2 uv = local * view.Rectangle.xy + view.Rectangle.zw;
    float receiver = projected.z - bias;
    if (AtlasControl.z == 3u)
    {
        float distance = AtlasDistance(receiver, view.Projection);
        float linearDepth = (distance - view.Projection.x) / max(view.Projection.y - view.Projection.x, 1.0e-8);
        return AtlasMomentVisibility(AtlasBilinear(image, uv, view.Rectangle), clamp(linearDepth, 0.0, 1.0),
                                     AtlasMoments.x, AtlasMoments.y, float(AtlasControl.w));
    }
    if (AtlasControl.z == 0u)
    {
        return receiver <= AtlasFetch(image, int2(floor(uv / AtlasTexel.xy)), view.Rectangle).x ? 1.0 : 0.0;
    }
    if (AtlasControl.z == 1u)
    {
        int radius = int(AtlasTexel.w);
        float sum = 0.0;
        for (int y = -radius; y <= radius; ++y)
        {
            for (int x = -radius; x <= radius; ++x)
            {
                sum += AtlasCompare(image, uv + float2(x, y) * AtlasTexel.xy, receiver, view.Rectangle);
            }
        }
        return sum / float((radius * 2 + 1) * (radius * 2 + 1));
    }
    float distance = AtlasDistance(receiver, view.Projection);
    bool perspective = view.Projection.x > 0.0;
    float2 tilePixels = view.Rectangle.xy / AtlasTexel.xy;
    float2 search = perspective ? AtlasSoftness.z * max(distance - view.Projection.x, 0.0) / max(distance, 1.0e-6) /
                                      view.Projection.zw
                                : AtlasEmitter.x * distance / view.Projection.zw;
    float cap = min(AtlasSoftness.w, max(AtlasEmitter.z - 2.0, 0.0));
    search = min(search * tilePixels, float2(cap, cap));
    uint blockerSamples = max(uint(AtlasSoftness.x), 1u);
    float blockers = 0.0, blockerDistance = 0.0;
    for (uint sampleIndex = 0u; sampleIndex < blockerSamples; ++sampleIndex)
    {
        float2 location = uv + AtlasDisk(sampleIndex, blockerSamples) * search * AtlasTexel.xy;
        float depth = AtlasFetch(image, int2(floor(location / AtlasTexel.xy)), view.Rectangle).x;
        if (depth < receiver)
        {
            blockerDistance += AtlasDistance(depth, view.Projection);
            blockers += 1.0;
        }
    }
    if (blockers == 0.0)
    {
        return 1.0;
    }
    blockerDistance /= blockers;
    float penumbra = perspective ? AtlasSoftness.z * max(distance - blockerDistance, 0.0) / max(blockerDistance, 1.0e-6)
                                 : AtlasEmitter.x * max(distance - blockerDistance, 0.0);
    float2 radius =
        penumbra / view.Projection.zw * (perspective ? view.Projection.x / max(distance, 1.0e-6) : 1.0) * tilePixels;
    float filterCap = min(AtlasEmitter.y, max(AtlasEmitter.z - 2.0, 0.0));
    radius = min(radius, float2(filterCap, filterCap));
    uint filterSamples = max(uint(AtlasSoftness.y), 1u);
    float visible = 0.0;
    for (uint filterIndex = 0u; filterIndex < filterSamples; ++filterIndex)
    {
        visible += AtlasCompare(image, uv + AtlasDisk(filterIndex, filterSamples) * radius * AtlasTexel.xy, receiver,
                                view.Rectangle);
    }
    return visible / float(filterSamples);
}
float AtlasSurfaceVisibility(Texture2D<float4> image, float encodedLight, float3 world, float3 normal,
                             float3 towardLight, bool enabled)
{
    if (!enabled)
    {
        return 1.0;
    }
    float cosine = clamp(dot(normal, towardLight) / max(length(normal) * length(towardLight), 1.0e-8), 0.0, 1.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, 0.1);
    float bias = min(AtlasTexel.z + slope * 0.0002, 0.005);
    return 1.0 - 0.55 * (1.0 - AtlasVisibility(image, encodedLight, world, bias));
}

// End of guarded shadow atlas.

#endif // EVANS_DX12_SHADOW_ATLAS_RECEIVER
