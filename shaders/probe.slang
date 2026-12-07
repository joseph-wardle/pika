// The probes' sky visibility. A probe sees the sky along a direction, and against it, unless a
// surfel in its list lies that way. Everything is two-sided, so a probe judges leaks by how near
// the surfels lie, not which way they face.

#include "square.slang"

// src/grid.rs DIRECTIONS, each sampled both ways.
static const uint DIRECTIONS = 64;
// src/grid.rs MOVE_STEPS, the steps a cell that pushes are counted in.
static const float MOVE_STEPS = 65536;

struct Sums
{
    // The samples that saw the sky, then their directions summed.
    float4 sky;
    // The pushes off nearby surfels summed, then their count. Integers, so a bake doesn't hang on
    // the surfels' order in a list, which follows atomic appends.
    int4 move;
    // The rays that cross a surfel within a quarter cell.
    uint close;
    uint3 unused;
};

// src/grid.rs mirrors it.
struct Push
{
    Square square;
    uint first;
    uint count;
    uint stride;
    float cell;
    Surfel *surfels;
    uint *starts;
    uint *members;
    // Each probe's position, moved out, and 1 if valid, 0 if not.
    float4 *points;
    Sums *sums;
    // L1 at half precision, as V(w) = c0 + dot(c1, w).
    uint2 *probes;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

// Surfels lie a quarter cell apart, as coarse as the cell fractions judged, so nearness goes by
// each surfel's plane, its normal taken either way.

// Each surfel within half a cell pushes the probe off its plane to half a cell, and the pushes
// average, so walls either side cancel.
[shader("compute")]
[numthreads(64, 1, 1)]
void offset(uint3 thread : SV_DispatchThreadID)
{
    Square s = push.square;
    float half = push.cell / 2;
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint p = push.first + i;
        float3 x = push.points[p].xyz;
        uint l = list_of(s, x);
        int4 sum = 0;
        for (uint k = push.starts[l]; k < push.starts[l + 1]; k++)
        {
            Surfel f = push.surfels[push.members[k]];
            float h = dot(x - f.position, f.normal);
            float3 away = (h < 0 ? -1 : 1) * (half - abs(h)) * f.normal;
            if (length(x - f.position) < half && any(f.normal != 0))
                sum += int4(int3(round(away / push.cell * MOVE_STEPS)), 1);
        }
        push.sums[p].move += sum;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void move(uint3 thread : SV_DispatchThreadID)
{
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint p = push.first + i;
        int4 sum = push.sums[p].move;
        push.points[p].xyz += float3(sum.xyz) / MOVE_STEPS * push.cell / max(sum.w, 1);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sky(uint3 thread : SV_DispatchThreadID)
{
    Square s = push.square;
    float quarter = push.cell / 4;
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint p = push.first + i;
        float3 x = push.points[p].xyz;
        uint l = list_of(s, x);
        float depth = dot(x, s.direction);
        bool2 blocked = false;
        bool2 close = false;
        for (uint k = push.starts[l]; k < push.starts[l + 1]; k++)
        {
            Surfel f = push.surfels[push.members[k]];
            // A surfel level with the probe blocks both ways.
            float d = dot(f.position, s.direction);
            blocked = blocked || bool2(d >= depth, d <= depth);
            // Where the ray crosses the surfel's plane, if near the surfel.
            float t = dot(f.position - x, f.normal) / dot(s.direction, f.normal);
            bool crosses = abs(t) < quarter && length(x + t * s.direction - f.position) < s.pixel;
            close = close || (crosses && bool2(t >= 0, t <= 0));
        }
        float4 seen = 0;
        if (!blocked.x)
            seen += float4(1, s.direction);
        if (!blocked.y)
            seen += float4(1, -s.direction);
        push.sums[p].sky += seen;
        push.sums[p].close += uint(close.x) + uint(close.y);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void store(uint3 thread : SV_DispatchThreadID)
{
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint p = push.first + i;
        float4 mean = push.sums[p].sky / (2 * DIRECTIONS);
        // Directions over the sphere average to a third of the identity.
        float4 l1 = float4(mean.x, 3 * mean.yzw);
        push.probes[p] = uint2(packHalf2x16(l1.xy), packHalf2x16(l1.zw));
        // Most rays enclosed within a quarter cell.
        push.points[p].w = push.sums[p].close > DIRECTIONS ? 0 : 1;
    }
}
