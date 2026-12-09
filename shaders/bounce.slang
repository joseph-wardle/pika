// The surfels' light carried a step along one direction's lists, as EEVEE's irradiance bake
// carries it: each side of a surfel gathers from its neighbour that way, or the sharp sky past
// the last.

#include "light.slang"
#include "square.slang"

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
    float spacing;
    Dome *dome;
    Surfel *surfels;
    // Each surfel's neighbours before and after it along the direction.
    uint2 *links;
    // The step before's light, read, and this step's, written, so the order doesn't matter.
    Irradiance *from;
    Irradiance *into;
    Unbounced *unbounced;
    Light *lamp;
    Shadow *shadows;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

// Along `toward`, past every surfel.
float3 sky(float3 toward)
{
    Dome dome = *push.dome;
    float2 uv = folded(mul(float3x3(dome.axes[0], dome.axes[1], dome.axes[2]), toward));
    // The sharp square is the first.
    return dome.radiance * reflection_square(dome.reflection, int(REFLECTION), uv);
}

// A list is wider than the spacing, so it holds the surfels beside one in its own plane, which a
// ray from it never reaches.
static const uint BESIDE = 32;

// From the first neighbour of `f` that lies along `toward`, its link `way`, out of f's plane.
float3 arriving(Surfel f, uint2 links, uint way, float3 toward)
{
    uint m = links[way];
    for (uint hop = 0; hop < BESIDE && m != NONE; hop++)
    {
        if (abs(dot(push.surfels[m].position - f.position, f.normal)) >= push.spacing / 4)
            break;
        m = push.links[m][way];
    }
    if (m == NONE)
        return sky(toward);
    return leaving(push.surfels[m], push.unbounced[m], push.from[m], -toward);
}

// Before a bake: nothing gathered, and each side's emission, which lamps add to.
[shader("compute")]
[numthreads(64, 1, 1)]
void unlit(uint3 thread : SV_DispatchThreadID)
{
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint s = push.first + i;
        uint2 e = push.surfels[s].emission;
        push.unbounced[s] = { e, e };
        push.into[s] = {};
    }
}

// The lamp's light, through one lookup from its centre, added to the side facing it. Light links
// wait for the surfels' meshes.
[shader("compute")]
[numthreads(64, 1, 1)]
void lit(uint3 thread : SV_DispatchThreadID)
{
    Light lamp = *push.lamp;
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint s = push.first + i;
        Surfel f = push.surfels[s];
        if (!lit_by(lamp, f.position, 0xffffffff))
            continue;
        Incident e = incident_light(lamp, f.position, f.normal);
        float c = dot(f.normal, e.direction);
        float seen = 1;
        if (lamp.shadow != NO_SHADOW)
        {
            Shadow *h = push.shadows + lamp.shadow;
            float3 n = c >= 0 ? f.normal : -f.normal;
            float3 nq = float3(dot(h->light_space[0].xyz, n), dot(h->light_space[1].xyz, n),
                               dot(h->light_space[2].xyz, n));
            seen = hard(h, to_light(h, f.position), nq, 1);
        }
        float3 added = unpacked(f.albedo).rgb * e.illuminance * abs(c) * seen / 3.1415927;
        Unbounced u = push.unbounced[s];
        if (c >= 0)
            u.front = packed(unpacked(u.front) + float4(added, 0));
        else
            u.back = packed(unpacked(u.back) + float4(added, 0));
        push.unbounced[s] = u;
    }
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
        float3 ahead = arriving(f, n, 1, d);
        float3 behind = arriving(f, n, 0, -d);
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
