// The square of surfel lists across a direction, which the lists and the probes both bin into.

#pragma once

#include "view.slang"

// src/surfel.rs BYTES.
struct Surfel
{
    float3 position;
    // World space, as authored, not facing any view. Zero for a degenerate normal.
    float3 normal;
    // Red and green, then blue and 0, at half precision.
    uint2 albedo;
    uint2 emission;
    // Its place among the captured meshes, whose light links it takes.
    uint mesh;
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

// What each side of a surfel gathers: the cosine-weighted mean radiance arriving, irradiance over
// π, as red and green then blue and a fourth at half precision. The front's fourth is its
// samples' mean cosine, which the mean divides by, so the directions sampled lately don't tilt it.
struct Irradiance
{
    uint2 front;
    uint2 back;
};

// Each side's light before any bounce, its emission and the lamps', as `albedo` is packed.
struct Unbounced
{
    uint2 front;
    uint2 back;
};

// From the side facing `toward`, everything being two-sided.
float3 leaving(Surfel f, Unbounced u, Irradiance e, float3 toward)
{
    bool front = dot(f.normal, toward) >= 0;
    float3 own = unpacked(front ? u.front : u.back).rgb;
    return own + unpacked(f.albedo).rgb * unpacked(front ? e.front : e.back).rgb;
}

// Surfel i at p before j at q, level along the direction.
bool tied_before(float3 p, uint i, float3 q, uint j)
{
    if (p.x != q.x)
        return p.x < q.x;
    if (p.y != q.y)
        return p.y < q.y;
    if (p.z != q.z)
        return p.z < q.z;
    return i < j;
}

// Surfel i at p before j at q: along the direction, then by position, so ties don't follow the
// capture's order.
bool before(float3 p, uint i, float3 q, uint j, float3 direction)
{
    float s = dot(p, direction);
    float t = dot(q, direction);
    if (s != t)
        return s < t;
    return tied_before(p, i, q, j);
}

