// A light's illuminance at a point and its shadow's hard lookup, for shading and the surfels.

#pragma once

#include "view.slang"

struct Incident
{
    float3 direction;
    float3 illuminance;
};

// Lambert's formula over the light's outline as P sees it, up to 8 corners.
float3 illuminance_vector(Light light, float3 c)
{
    float3 corners[8];
    uint n = 8;
    if (light.shape == CYLINDER)
    {
        float3 axis = normalize(light.u);
        float3 out = dot(c, axis) * axis - c;
        float rho = length(out);
        if (rho <= light.radius)
            return 0;
        out /= rho;
        float3 side = cross(axis, out);
        // Four points per end arc, the middle two pushed out so chords touch it midway.
        float phi = acos(light.radius / rho);
        for (uint k = 0; k < 4; k++)
        {
            float t = phi * (1 - 2 * float(k) / 3);
            float r = k == 0 || k == 3 ? light.radius : light.radius / cos(phi / 3);
            float3 arc = r * (cos(t) * out + sin(t) * side);
            corners[k] = c + light.u + arc;
            corners[7 - k] = c - light.u + arc;
        }
    }
    else
    {
        if (dot(c, cross(light.u, light.v)) >= 0)
            return 0;
        float3 u = light.u;
        float3 v = light.v;
        if (light.shape == RECT)
        {
            n = 4;
            corners = { c + u + v, c - u + v, c - u - v, c + u - v, 0, 0, 0, 0 };
        }
        else
        {
            float3 a = (u + v) * sqrt(0.5);
            float3 b = (v - u) * sqrt(0.5);
            corners = { c + u, c + a, c + v, c + b, c - u, c - a, c - v, c - b };
        }
    }
    float3 sum = 0;
    for (uint i = 0; i < n; i++)
    {
        float3 a = corners[i];
        float3 b = corners[(i + 1) % n];
        float3 k = cross(a, b);
        float s = length(k);
        // atan2 keeps the small angles of a far light that acos loses.
        if (s > 0)
            sum += atan2(s, dot(a, b)) / s * k;
    }
    return 0.5 * (dot(sum, c) < 0 ? -sum : sum);
}

// Past `far`, a point of the light's projected area: 4 |u × v| for a rect, 2√2 |u × v| for the
// octagon, 2 radius × 2 |u| side on for a cylinder.
float3 far_illuminance_vector(Light light, float3 c)
{
    float d2 = dot(c, c);
    float3 toward = c * rsqrt(d2);
    float area;
    if (light.shape == CYLINDER)
        area = 4 * light.radius * length(cross(light.u, toward));
    else
    {
        float3 n = cross(light.u, light.v);
        float flat = light.shape == RECT ? 4 : 2 * sqrt(2.0);
        area = flat * max(-dot(toward, n), 0);
    }
    return toward * (area / d2);
}

Incident incident_light(Light light, float3 P, float3 N)
{
    Incident incident;
    if (light.shape == DISTANT)
    {
        incident.direction = light.position;
        incident.illuminance = light.illuminance;
        return incident;
    }
    if (light.shape == SPHERE)
    {
        float3 toward = light.position - P;
        float d2 = dot(toward, toward);
        incident.direction = toward * rsqrt(d2);
        float r = light.radius;
        incident.illuminance = light.illuminance * max(1 / max(d2, r * r) - light.fade, 0);
        return incident;
    }
    float3 c = light.position - P;
    float3 e = dot(c, c) >= light.far * light.far ? far_illuminance_vector(light, c)
                                                  : illuminance_vector(light, c);
    float magnitude = length(e);
    incident.direction = magnitude > 0 ? e / magnitude : N;
    incident.illuminance = light.illuminance * max(magnitude - light.fade, 0);
    return incident;
}

bool locate(Shadow *s, float3 q, uint i, out uint tile, out float2 across, out float depth)
{
    tile = 0;
    across = 0;
    depth = 0;
    if (distant(s))
    {
        int2 t = tile_at(s, q.xy, i);
        if (!inside(t))
            return false;
        float2 u = q.xy / tile_width(s, i);
        tile = tile_index(s, i, 0, t);
        across = u - floor(u);
        // Negative depth, nearer the light than any caster, would read as a huge integer.
        depth = max(q.z, 0.0);
        return true;
    }
    uint face = face_of(q);
    if (face >= s->faces)
        return false;
    float3 f = on_face(face, q);
    uint n = tiles_across(s, i);
    float2 u = face_tiles(f.xy / f.z, n);
    int2 t = clamp(int2(floor(u)), 0, int(n) - 1);
    tile = tile_index(s, i, face, t);
    across = saturate(u - float2(t));
    depth = f.z;
    return true;
}

static const uint EMPTY = 0xffffffff;

// Read a texel along nq toward the light, so a surface doesn't shadow itself.
bool read(Shadow *s, float3 q, float3 nq, uint i, float along, out uint caster, out float depth,
          out float texel)
{
    caster = EMPTY;
    texel = texel_width(s, i, along);
    uint tile;
    float2 across;
    if (!locate(s, q + nq * texel, i, tile, across, depth))
        return false;
    uint page = s->tiles[tile];
    if (page == NO_PAGE)
        return false;
    uint2 x = min(uint2(across * PAGE), PAGE - 1);
    caster = s->pool[(page * PAGE + x.y) * PAGE + x.x].load();
    return true;
}

// Past the pool a level may have no page, so coarser ones are tried, then the finer one a pixel
// on a level's edge may have marked instead.
bool lookup(Shadow *s, float3 q, float3 nq, float w, out uint caster, out float depth,
            out float texel)
{
    caster = EMPTY;
    depth = 0;
    texel = 0;
    float along = on_face(face_of(q), q).z;
    uint first = distant(s) ? level_at(s, q, w) : lod_at(s, along, w);
    for (uint i = first; i < s->levels; i++)
    {
        if (read(s, q, nq, i, along, caster, depth, texel))
            return true;
    }
    return first > 0 && read(s, q, nq, first - 1, along, caster, depth, texel);
}

float hard(Shadow *s, float3 q, float3 nq, float w)
{
    uint caster;
    float depth;
    float texel;
    if (!lookup(s, q, nq, w, caster, depth, texel))
        return 1.0;
    return caster < asuint(depth) ? 0.0 : 1.0;
}
