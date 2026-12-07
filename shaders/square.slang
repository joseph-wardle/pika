// The square of surfel lists across a direction, which the lists and the probes both bin into.

// src/surfel.rs BYTES.
struct Surfel
{
    float3 position;
    // World space, as authored, not facing any view. Zero for a degenerate normal.
    float3 normal;
    // Red and green, then blue and 0, at half precision.
    uint2 albedo;
    uint2 emission;
};

// src/surfel.rs mirrors it.
struct Square
{
    float3 direction;
    float pixel;
    float3 across;
    uint side;
    float3 up;
    uint unused;
    // The corner, across then up.
    float2 low;
};

// Clamped, so a point past the square joins an edge list.
uint list_of(Square s, float3 p)
{
    float2 q = (float2(dot(p, s.across), dot(p, s.up)) - s.low) / s.pixel;
    uint2 l = uint2(clamp(q, 0, float(s.side - 1)));
    return l.y * s.side + l.x;
}
