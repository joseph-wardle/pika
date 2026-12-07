// The surfels' light carried a step along one direction's lists, as EEVEE's irradiance bake
// carries it: each side of a surfel gathers from its neighbour that way, or the sharp sky past
// the last.

#include "square.slang"
#include "view.slang"

// src/surfel.rs mirrors it.
struct Push
{
    // Unit length.
    float3 direction;
    // From 1 at a bake's first step.
    uint sample;
    uint first;
    uint count;
    uint stride;
    uint unused;
    Dome *dome;
    Surfel *surfels;
    // Each surfel's neighbours before and after it along the direction.
    uint2 *links;
    // The step before's light, read, and this step's, written, so the order doesn't matter.
    Irradiance *from;
    Irradiance *into;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

// Along `toward`, past every surfel. The lifted sun waits for lamps to light surfels.
float3 sky(float3 toward)
{
    Dome dome = *push.dome;
    float2 uv = folded(mul(float3x3(dome.axes[0], dome.axes[1], dome.axes[2]), toward));
    // The sharp square is the first.
    return dome.radiance * reflection_square(dome.reflection, int(REFLECTION), uv);
}

// From the neighbour lying along `toward`.
float3 arriving(uint neighbour, float3 toward)
{
    if (neighbour == NONE)
        return sky(toward);
    return leaving(push.surfels[neighbour], push.from[neighbour], -toward);
}

// Samples weigh 1/k down to a floor of 1/8, so the light gathered before its sources were lit
// fades. A hypothesis to measure.
static const float FLOOR = 8;

[shader("compute")]
[numthreads(64, 1, 1)]
void propagate(uint3 thread : SV_DispatchThreadID)
{
    float3 d = push.direction;
    float weight = 1 / min(float(push.sample), FLOOR);
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint s = push.first + i;
        Surfel f = push.surfels[s];
        uint2 n = push.links[s];
        float3 ahead = arriving(n.y, d);
        float3 behind = arriving(n.x, -d);
        // The front gathers from whichever way it faces, the back from the other.
        float c = dot(f.normal, d);
        Irradiance e = push.from[s];
        float4 front = unpacked(e.front);
        float4 back = unpacked(e.back);
        front.w += weight * (abs(c) - front.w);
        float gain = front.w > 0 ? weight * abs(c) / front.w : 0;
        front.rgb += gain * ((c >= 0 ? ahead : behind) - front.rgb);
        back.rgb += gain * ((c >= 0 ? behind : ahead) - back.rgb);
        push.into[s] = { packed(front), packed(back) };
    }
}
