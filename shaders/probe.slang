// The probes' sky visibility. A probe sees the sky along a direction, and against it, unless a
// surfel in its list lies that way.

#include "square.slang"

// src/grid.rs mirrors it.
struct Push
{
    Square square;
    uint first;
    uint count;
    uint stride;
    // Each sampled both ways.
    uint directions;
    Surfel *surfels;
    uint *starts;
    uint *members;
    float3 *points;
    // The samples that saw the sky, then their directions summed.
    float4 *sums;
    // L1 at half precision, as V(w) = c0 + dot(c1, w).
    uint2 *probes;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

[shader("compute")]
[numthreads(64, 1, 1)]
void sky(uint3 thread : SV_DispatchThreadID)
{
    Square s = push.square;
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint p = push.first + i;
        float3 x = push.points[p];
        uint l = list_of(s, x);
        float depth = dot(x, s.direction);
        // A surfel level with the probe blocks both ways.
        bool ahead = false;
        bool behind = false;
        for (uint k = push.starts[l]; k < push.starts[l + 1] && !(ahead && behind); k++)
        {
            float d = dot(push.surfels[push.members[k]].position, s.direction);
            ahead = ahead || d >= depth;
            behind = behind || d <= depth;
        }
        float4 seen = 0;
        if (!ahead)
            seen += float4(1, s.direction);
        if (!behind)
            seen += float4(1, -s.direction);
        push.sums[p] += seen;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void store(uint3 thread : SV_DispatchThreadID)
{
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint p = push.first + i;
        float4 mean = push.sums[p] / (2 * push.directions);
        // Directions over the sphere average to a third of the identity.
        float4 l1 = float4(mean.x, 3 * mean.yzw);
        push.probes[p] = uint2(packHalf2x16(l1.xy), packHalf2x16(l1.zw));
    }
}
