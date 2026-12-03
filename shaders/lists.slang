// The surfel lists along one direction, as EEVEE's irradiance bake builds them: the surfels binned
// into a square of lists across the direction, each linked to its neighbours along it.

// src/surfel.rs BYTES.
struct Surfel
{
    float3 position;
    float3 normal;
};

// src/surfel.rs NONE.
static const uint NONE = 0xffffffff;

// src/surfel.rs mirrors it.
struct Push
{
    float3 direction;
    float pixel;
    float3 across;
    uint side;
    float3 up;
    uint first;
    // The square's corner, across then up.
    float2 low;
    uint count;
    uint stride;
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

// Clamped, so a surfel past the square joins an edge list.
uint list_of(uint s)
{
    float3 p = push.surfels[s].position;
    float2 q = (float2(dot(p, push.across), dot(p, push.up)) - push.low) / push.pixel;
    uint2 l = uint2(clamp(q, 0, float(push.side - 1)));
    return l.y * push.side + l.x;
}

// Ties fall to position, not index, so the links don't depend on the capture's order.
bool before(uint a, uint b)
{
    float3 p = push.surfels[a].position;
    float3 q = push.surfels[b].position;
    float s = dot(p, push.direction);
    float t = dot(q, push.direction);
    if (s != t)
        return s < t;
    if (p.x != q.x)
        return p.x < q.x;
    if (p.y != q.y)
        return p.y < q.y;
    if (p.z != q.z)
        return p.z < q.z;
    return a < b;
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
    uint total = push.side * push.side + 1;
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
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint s = push.first + i;
        uint l = list_of(s);
        uint2 n = uint2(NONE);
        for (uint k = push.starts[l]; k < push.starts[l + 1]; k++)
        {
            uint m = push.members[k];
            if (before(m, s) && (n.x == NONE || before(n.x, m)))
                n.x = m;
            else if (before(s, m) && (n.y == NONE || before(m, n.y)))
                n.y = m;
        }
        push.links[s] = n;
    }
}
