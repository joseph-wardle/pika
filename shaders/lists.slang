// The surfel lists along one direction, as EEVEE's irradiance bake builds them: the surfels binned
// into a square of lists across the direction, each linked to its neighbours along it.

#include "square.slang"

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
    // Each list then distance along the direction, by surfel and then sorted with the members.
    uint2 *keys;
    uint *members;
    // Each surfel's neighbours before and after it.
    uint2 *links;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

// Its distance along the direction as bits that order as the distances do, -0 as 0.
uint ordered(float t)
{
    uint u = asuint(t == 0 ? 0 : t);
    return u ^ ((u >> 31) != 0 ? 0xffffffff : 0x80000000);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void count(uint3 thread : SV_DispatchThreadID)
{
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint s = push.first + i;
        float3 p = push.surfels[s].position;
        uint l = list_of(push.square, p);
        push.counts[l].increment();
        push.keys[s] = uint2(ordered(dot(p, push.square.direction)), l);
        push.members[s] = s;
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

// Sorted place k before j: by key, then by position.
bool sorted_before(uint k, uint j)
{
    uint2 a = push.keys[k];
    uint2 b = push.keys[j];
    if (any(a != b))
        return a.y < b.y || (a.y == b.y && a.x < b.x);
    uint m = push.members[k];
    uint n = push.members[j];
    return tied_before(push.surfels[m].position, m, push.surfels[n].position, n);
}

// The nearest sorted place before k among [a, b), or NONE.
uint latest(uint k, uint a, uint b)
{
    uint best = NONE;
    for (uint j = a; j < b; j++)
        if (j != k && sorted_before(j, k) && (best == NONE || sorted_before(best, j)))
            best = j;
    return best;
}

// The nearest sorted place after k among [a, b), or NONE.
uint earliest(uint k, uint a, uint b)
{
    uint best = NONE;
    for (uint j = a; j < b; j++)
        if (j != k && sorted_before(k, j) && (best == NONE || sorted_before(j, best)))
            best = j;
    return best;
}

uint member(uint k)
{
    return k == NONE ? NONE : push.members[k];
}

// The start of the run of keys equal to place k's.
uint run_start(uint k)
{
    uint2 key = push.keys[k];
    while (k > 0 && all(push.keys[k - 1] == key))
        k--;
    return k;
}

// The end of the run of keys equal to place k's, among `end` places.
uint run_end(uint k, uint end)
{
    uint2 key = push.keys[k];
    while (k < end && all(push.keys[k] == key))
        k++;
    return k;
}

// Each sorted surfel's neighbours, its run of equal keys ordered by position. Past its run, the
// nearest of the run before or after in the same list.
[shader("compute")]
[numthreads(64, 1, 1)]
void link(uint3 thread : SV_DispatchThreadID)
{
    uint end = push.first + push.count;
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint k = push.first + i;
        uint list = push.keys[k].y;
        uint a = run_start(k);
        uint b = run_end(k, end);
        uint before = a > 0 && push.keys[a - 1].y == list ? run_start(a - 1) : a;
        uint after = b < end && push.keys[b].y == list ? run_end(b, end) : b;
        uint2 n = uint2(latest(k, before, b), earliest(k, a, after));
        push.links[push.members[k]] = uint2(member(n.x), member(n.y));
    }
}
