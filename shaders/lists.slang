// The surfel lists along one direction, as EEVEE's irradiance bake builds them: the surfels binned
// into a square of lists across the direction, each linked to its neighbours along it.

#include "square.slang"

// src/surfel.rs NONE.
static const uint NONE = 0xffffffff;

// src/surfel.rs mirrors it.
struct Push
{
    Square square;
    uint first;
    uint count;
    uint stride;
    uint unused;
    Surfel *surfels;
    Atomic<uint> *counts;
    // The counts scanned in place: each list's first member, with the total after the last list.
    uint *starts;
    // Each surfel's place within its list.
    uint *slots;
    uint *members;
    // Each surfel's neighbours before and after it.
    uint2 *links;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

uint list_of(uint s)
{
    return list_of(push.square, push.surfels[s].position);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void count(uint3 thread : SV_DispatchThreadID)
{
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint s = push.first + i;
        push.slots[s] = push.counts[list_of(s)].increment();
    }
}

groupshared uint sums[64];

// One group, each lane summing a run of lists, since a pass over every list is short.
[shader("compute")]
[numthreads(64, 1, 1)]
void scan(uint3 lane : SV_GroupThreadID)
{
    uint total = push.square.side * push.square.side + 1;
    uint run = (total + 63) / 64;
    uint first = lane.x * run;
    uint end = min(first + run, total);
    uint sum = 0;
    for (uint l = first; l < end; l++)
        sum += push.starts[l];
    sums[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    uint start = 0;
    for (uint t = 0; t < lane.x; t++)
        start += sums[t];
    for (uint l = first; l < end; l++)
    {
        uint counted = push.starts[l];
        push.starts[l] = start;
        start += counted;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fill(uint3 thread : SV_DispatchThreadID)
{
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint s = push.first + i;
        push.members[push.starts[list_of(s)] + push.slots[s]] = s;
    }
}

// The nearest members either side, which sorts and links each list at once.
[shader("compute")]
[numthreads(64, 1, 1)]
void link(uint3 thread : SV_DispatchThreadID)
{
    float3 d = push.square.direction;
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint s = push.first + i;
        float3 p = push.surfels[s].position;
        uint l = list_of(push.square, p);
        uint2 n = uint2(NONE);
        float3 a = 0;
        float3 b = 0;
        for (uint k = push.starts[l]; k < push.starts[l + 1]; k++)
        {
            uint m = push.members[k];
            if (m == s)
                continue;
            float3 q = push.surfels[m].position;
            if (before(q, m, p, s, d))
            {
                if (n.x == NONE || before(a, n.x, q, m, d))
                {
                    n.x = m;
                    a = q;
                }
            }
            else if (n.y == NONE || before(q, m, b, n.y, d))
            {
                n.y = m;
                b = q;
            }
        }
        push.links[s] = n;
    }
}
