// A stable radix sort of 64-bit keys carrying 32-bit values, 8 bits a pass from the lowest: each
// tile counts its digits, each digit's counts are summed across the tiles, and each tile scatters
// its items in order. A group is a tile, not a grid-stride loop.

// src/sort.rs mirrors it.
static const uint TILE = 4096;
static const uint DIGITS = 256;
static const uint LANES = 64;

// src/sort.rs mirrors it.
struct Push
{
    uint count;
    uint tiles;
    uint shift;
    uint unused;
    // Low then high bits.
    uint2 *keys;
    uint *values;
    uint2 *sorted_keys;
    uint *sorted_values;
    // Each digit's count in each tile, by digit then tile, then each digit's total.
    uint *table;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

uint digit(uint2 key)
{
    uint half = push.shift < 32 ? key.x >> push.shift : key.y >> (push.shift - 32);
    return half & (DIGITS - 1);
}

groupshared uint counts[DIGITS];

[shader("compute")]
[numthreads(64, 1, 1)]
void histogram(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    for (uint d = lane.x; d < DIGITS; d += LANES)
        counts[d] = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint r = 0; r < TILE; r += LANES)
    {
        uint i = group.x * TILE + r + lane.x;
        if (i < push.count)
            InterlockedAdd(counts[digit(push.keys[i])], 1);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint d = lane.x; d < DIGITS; d += LANES)
        push.table[d * push.tiles + group.x] = counts[d];
}

groupshared uint sums[LANES];

// A group a digit: each tile's first place among the digit's items, and their total.
[shader("compute")]
[numthreads(64, 1, 1)]
void offsets(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.x * push.tiles;
    uint run = (push.tiles + LANES - 1) / LANES;
    uint first = lane.x * run;
    uint end = min(first + run, push.tiles);
    uint sum = 0;
    for (uint t = first; t < end; t++)
        sum += push.table[row + t];
    sums[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    uint start = 0;
    for (uint l = 0; l < lane.x; l++)
        start += sums[l];
    for (uint t = first; t < end; t++)
    {
        uint counted = push.table[row + t];
        push.table[row + t] = start;
        start += counted;
    }
    if (lane.x == LANES - 1)
        push.table[DIGITS * push.tiles + group.x] = start;
}

groupshared uint digits[LANES];

[shader("compute")]
[numthreads(64, 1, 1)]
void scatter(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    for (uint d = lane.x; d < DIGITS; d += LANES)
        counts[d] = push.table[DIGITS * push.tiles + d];
    GroupMemoryBarrierWithGroupSync();
    if (lane.x == 0)
    {
        uint start = 0;
        for (uint d = 0; d < DIGITS; d++)
        {
            uint total = counts[d];
            counts[d] = start;
            start += total;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint d = lane.x; d < DIGITS; d += LANES)
        counts[d] += push.table[d * push.tiles + group.x];
    GroupMemoryBarrierWithGroupSync();
    for (uint r = 0; r < TILE; r += LANES)
    {
        uint i = group.x * TILE + r + lane.x;
        bool live = i < push.count;
        uint2 key = live ? push.keys[i] : 0;
        uint mine = live ? digit(key) : DIGITS;
        digits[lane.x] = mine;
        GroupMemoryBarrierWithGroupSync();
        // Lanes before with the same digit go first, which keeps the sort stable.
        uint rank = 0;
        bool last = true;
        for (uint l = 0; l < LANES; l++)
        {
            rank += l < lane.x && digits[l] == mine ? 1 : 0;
            last = last && !(l > lane.x && digits[l] == mine);
        }
        if (live)
        {
            uint place = counts[mine] + rank;
            push.sorted_keys[place] = key;
            push.sorted_values[place] = push.values[i];
        }
        GroupMemoryBarrierWithGroupSync();
        if (live && last)
            counts[mine] += rank + 1;
        GroupMemoryBarrierWithGroupSync();
    }
}
