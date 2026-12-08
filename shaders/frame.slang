// What a generated pixel stage reads of the frame, written once in the view, not per material.

#pragma once

#include "vertex.slang"

// An orthographic eye is far along its direction, so the view vector is that everywhere.
float3 eye()
{
    return view->eye.w == 0.0 ? view->eye.xyz * 1e7 : view->eye.xyz;
}

#define u_viewPosition eye()

struct Incident
{
    float3 direction;
    float3 illuminance;
};

// Found from P rather than the pixel, which the loop is not given.
float2 pixel_at(float3 P)
{
    float4 clip = project(view, float4(P, 1));
    return (clip.xy / clip.w * 0.5 + 0.5) * float2(view->extent);
}

uint2 tile(float3 P)
{
    float2 pixel = pixel_at(P);
    uint2 grid = (view->extent + LIGHT_TILE - 1) / LIGHT_TILE;
    uint2 xy = min(uint2(max(pixel, 0) / LIGHT_TILE), grid - 1);
    return view->light_tiles[xy.y * grid.x + xy.x];
}

float3 dome_irradiance(float3 N)
{
    Dome dome = view->dome;
    float3 d = float3(dot(dome.axes[0], N), dot(dome.axes[1], N), dot(dome.axes[2], N));
    float2 at = latlong(d) * IRRADIANCE - 0.5;
    int2 t = int2(floor(at));
    float2 f = at - floor(at);
    float3 rows[2];
    for (int j = 0; j < 2; j++)
    {
        uint row = uint(clamp(t.y + j, 0, int(IRRADIANCE.y) - 1)) * IRRADIANCE.x;
        uint2 x = uint2(t.x + int2(0, 1) + int(IRRADIANCE.x)) % IRRADIANCE.x;
        float *a = dome.irradiance + 3 * (row + x.x);
        float *b = dome.irradiance + 3 * (row + x.y);
        rows[j] = lerp(float3(a[0], a[1], a[2]), float3(b[0], b[1], b[2]), f.x);
    }
    return dome.radiance * lerp(rows[0], rows[1], f.y);
}

float matte(float alpha)
{
    return saturate((sqrt(alpha) - REFLECTION_ROUGHEST) / (REFLECTION_MATTE - REFLECTION_ROUGHEST));
}

// Blends the two levels about the roughness, past the last the irradiance, as EEVEE fades.
float3 dome_radiance(float3 N, float3 L, float alpha)
{
    Dome dome = view->dome;
    float roughness = sqrt(alpha);
    float fade = matte(alpha);
    if (fade == 1)
        return dome_irradiance(N);
    float2 uv = folded(float3(dot(dome.axes[0], L), dot(dome.axes[1], L), dot(dome.axes[2], L)));
    float level = pow(saturate(roughness / REFLECTION_ROUGHEST), REFLECTION_SPACING) * (REFLECTION_LEVELS - 1);
    uint l = min(uint(level), REFLECTION_LEVELS - 2);
    float3 a = reflection_square(dome.reflection + 3 * reflection_level(l), int(reflection_side(l)), uv);
    float3 b = reflection_square(dome.reflection + 3 * reflection_level(l + 1), int(reflection_side(l + 1)), uv);
    float3 radiance = dome.radiance * lerp(a, b, level - l);
    return fade == 0 ? radiance : lerp(radiance, dome_irradiance(N), fade);
}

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

// Lights skipped here, outside P's tile or link mask, would give exactly 0.
struct Lights
{
    float3 P;
    uint link;
    uint next_slot;
    uint end_slot;

    [mutating]
    bool next(out uint light_index)
    {
        while (next_slot < end_slot)
        {
            light_index = view->tile_lights[next_slot++];
            if (lit_by(view->lights[light_index], P, link))
                return true;
        }
        light_index = 0;
        return false;
    }
}

// The plane depth describes. Its derivatives need uniform control flow.
float3 face_normal(float3 P)
{
    float3 g = cross(ddx(P), ddy(P));
    return dot(g, g) > 0 ? normalize(g) : float3(0);
}

// Set in lights_at() for its uniform control flow. Changing bake/generate.cpp's call re-bakes.
static float3 shadow_normal;

Lights lights_at(float3 P, int link)
{
    shadow_normal = face_normal(P);
    uint2 t = tile(P);
    Lights lights;
    lights.P = P;
    lights.link = asuint(link);
    lights.next_slot = t.x;
    lights.end_slot = t.x + t.y;
    return lights;
}

Incident incident_light(uint light_index, float3 P, float3 N)
{
    Light light = view->lights[light_index];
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

float2 from_light(Shadow *s, float3 q, float depth, float caster)
{
    if (distant(s))
        return float2(depth, caster) / length(s->light_space[2].xyz);
    float d = length(q);
    return float2(d, d * caster / max(depth, 1e-30));
}

// Fewer misses contact shadows, an error no history averages away.
static const uint STEPS = 6;

// The map is drawn from the light's centre, so a ray to another point may pass under a caster's
// edge. A step too long to tell counts as meeting it.
float soft(Shadow *s, float3 start, float3 end, float3 nq, float w, float jitter)
{
    float2 before = float2(-1e30, 0);
    for (uint k = 0; k <= STEPS; k++)
    {
        // Steps close in toward P, where a near caster's penumbra is narrow.
        float a = 1 - (k + jitter) / STEPS;
        float3 q = lerp(start, end, k == STEPS ? 0.0 : a * a);
        uint caster;
        float depth;
        float texel;
        if (!lookup(s, q, nq, w, caster, depth, texel) || caster == EMPTY)
            continue;
        float2 d = from_light(s, q, depth, asfloat(caster));
        bool crossed = before.x <= d.y + texel ||
                       (before.x <= before.y && before.y - d.y <= d.x - before.x + texel);
        if (d.x > d.y && crossed)
            return 0.0;
        before = d;
    }
    return 1.0;
}

// A distant light's disk stays within a tile of P's level, so its ray stays over marked pages.
float3 across_light(Light light, Shadow *s, float3 P, float3 q, float w, float2 u)
{
    float2 disk = sqrt(u.x) * float2(cos(6.2831853 * u.y), sin(6.2831853 * u.y));
    float2 side = 2 * u - 1;
    float3 c = light.position;
    switch (light.shape)
    {
    case DISTANT:
    {
        float span = rcp(length(s->light_space[2].xyz));
        float wide = tile_width(s, level_at(s, q, w)) / max(q.z * span, 1e-30);
        float r = min(light.radius, wide);
        return P + light.position + r * (disk.x * s->light_space[0].xyz + disk.y * s->light_space[1].xyz);
    }
    case SPHERE:
    {
        float3 z = normalize(c - P);
        float3 x = normalize(cross(z, abs(z.x) < 0.9 ? float3(1, 0, 0) : float3(0, 1, 0)));
        return c + light.radius * (disk.x * x + disk.y * cross(z, x));
    }
    case RECT:
        return c + side.x * light.u + side.y * light.v;
    case DISK:
        // src/light.rs widens the disk's axes to its octagon's.
        return c + (disk.x * light.u + disk.y * light.v) / 1.0539074;
    default:
    {
        float3 out = cross(light.u, P - c);
        float l = length(out);
        return c + side.x * light.u + (l > 0 ? side.y * light.radius / l * out : 0);
    }
    }
}

float visibility(uint light_index, float3 P)
{
    Light light = view->lights[light_index];
    if (light.shadow == NO_SHADOW)
        return 1.0;
    Shadow *s = view->shadows + light.shadow;
    float3 toward = light.shape == DISTANT ? light.position : light.position - P;
    float3 n = dot(shadow_normal, toward) < 0 ? -shadow_normal : shadow_normal;
    float w = dot(view->view_projection[3], float4(P, 1));
    float3 q = to_light(s, P);
    float3 nq = float3(dot(s->light_space[0].xyz, n), dot(s->light_space[1].xyz, n),
                       dot(s->light_space[2].xyz, n));
    if (light.radius == 0 && light.shape != RECT && light.shape != DISK)
        return hard(s, q, nq, w);
    float3 u = pattern(view, pixel_at(P));
    float3 e = across_light(light, s, P, q, w, u.xy);
    // A point below P's horizon would have P shadow itself. The light's own evaluation drops it.
    float3 v = e - P;
    float below = dot(v, n);
    if (below < 0.01 * length(v))
        e += n * (0.01 * length(v) - below);
    float3 end;
    if (light.shape == DISTANT)
    {
        float3 r = to_light(s, e) - q;
        end = q + r * (q.z / max(-r.z, 1e-30));
    }
    else
    {
        // To its near, inside which nothing is drawn.
        float l = length(e - P);
        end = to_light(s, P + (e - P) * max(l - s->near, 0) / l);
    }
    return soft(s, q, end, nq, w, u.z);
}

// Set in load_surface(), which bake/generate.cpp calls before the light loop.
static float3 surface;
static float3 slice_view;
static Slice slices[SLICES];

void load_surface(float3 P)
{
    surface = P;
    uint2 x = min(uint2(pixel_at(P)), view->extent - 1);
    Occlusion o = view->occlusion[x.y * view->extent.x + x.x];
    slice_view = o.view;
    slices = o.slices;
}

// An antiderivative of sin θ cos(θ - n).
float2 lobe_integral(float n, float2 t)
{
    return t * sin(n) / 2 - cos(2 * t - n) / 4;
}

// ∫ |sin θ| cos(θ - n) dθ from x to y, within π / 2 of n. θ is the angle from V, and |sin θ| is
// the share of directions a slice holds at θ.
float lobe(float n, float x, float y)
{
    if (x >= y)
        return 0;
    float2 h = lobe_integral(n, float2(x, y));
    return h.x + h.y - 2 * lobe_integral(n, float2(clamp(0.0, x, y))).x;
}

// The share of a cosine lobe about the angle n, from x to y, in the sectors `bits` leave occluded.
float hidden(Slice s, uint bits, float n, float x, float y)
{
    float occluded = 0;
    while (bits != 0)
    {
        uint first = firstbitlow(bits);
        uint last = min(first + firstbitlow(~(bits >> first)), SECTORS);
        bits &= last == SECTORS ? 0 : ~0u << last;
        float horizon = s.normal - 3.1415927 / 2;
        float a = horizon + first * 3.1415927 / SECTORS;
        float b = horizon + last * 3.1415927 / SECTORS;
        occluded += lobe(n, max(a, x), min(b, y));
    }
    return occluded;
}

// The share of N's cosine-weighted dome light that the occlusion pass left open. A direction past
// the face's horizon counts as open, so a thin translucent surface's back stays lit.
float unoccluded(float3 N)
{
    float occluded = 0;
    float whole = 0;
    for (uint i = 0; i < SLICES; i++)
    {
        Slice s = slices[i];
        float2 in_plane = float2(dot(N, slice_view), dot(N, s.axis));
        float l = length(in_plane);
        float n = atan2(in_plane.y, in_plane.x);
        float m = min(abs(n), 3.1415927 - abs(n));
        whole += l * (cos(m) + m * sin(m));
        occluded += l * hidden(s, s.occluded, n, n - 3.1415927 / 2, n + 3.1415927 / 2);
    }
    return whole > 0 ? 1 - occluded / whole : 1;
}

// L1 at the surface, as `Probe` holds it.
struct Probed
{
    float4 visibility;
    float4 bounce[3];
};

// The probes' L1 at the surface, from the 8 around it, each by its trilinear weight and DDGI's
// wrap toward N, skipping invalid ones. All sky and no bounce before a bake or with none valid
// near.
Probed probed(float3 N)
{
    Probed unseen = { float4(1, 0, 0, 0), { float4(0), float4(0), float4(0) } };
    Probes g = view->probes;
    if (g.cells.x == 0)
        return unseen;
    // Half a cell off the face toward the eye, as EEVEE's normal bias, so probes behind drop out.
    float3 n = dot(shadow_normal, slice_view) < 0 ? -shadow_normal : shadow_normal;
    float3 x = surface + g.cell / 2 * n;
    float3 c = (x - g.origin) / g.cell - 0.5;
    // Clamped, so a surface past the grid takes its edge.
    int3 low = clamp(int3(floor(c)), 0, int3(g.cells) - 2);
    float3 f = saturate(c - low);
    Probed sum = { float4(0), { float4(0), float4(0), float4(0) } };
    float total = 0;
    for (uint i = 0; i < 8; i++)
    {
        uint3 o = uint3(i, i >> 1, i >> 2) & 1;
        uint3 q = uint3(low) + o;
        uint p = (q.z * g.cells.y + q.y) * g.cells.x + q.x;
        float4 point = g.points[p];
        float3 t = select(o == 1, f, 1 - f);
        float3 to = point.xyz - x;
        float facing = length(to) > 0 ? (dot(normalize(to), N) + 1) / 2 : 1;
        float w = t.x * t.y * t.z * point.w * (facing * facing);
        Probe probe = g.probes[p];
        sum.visibility += w * unpacked(probe.visibility);
        for (uint c = 0; c < 3; c++)
            sum.bounce[c] += w * unpacked(probe.bounce[c]);
        total += w;
    }
    if (total == 0)
        return unseen;
    sum.visibility /= total;
    for (uint c = 0; c < 3; c++)
        sum.bounce[c] /= total;
    return sum;
}

// Over the cosine lobe about N, for L1 2/3 of the linear term.
float lobe(float4 l1, float3 N)
{
    return l1.x + 2.0 / 3 * dot(l1.yzw, N);
}

float lobe_visibility(float4 v, float3 N)
{
    return saturate(lobe(v, N));
}

// Irradiance over π, as the dome's. Occlusion keeps the near contacts the probes are too coarse
// for, from the bounce as from the sky. No multi-bounce fit, which the bounce would count twice.
float3 mx_environment_irradiance(float3 N)
{
    Probed p = probed(N);
    float open = unoccluded(N);
    float3 bounce = max(float3(lobe(p.bounce[0], N), lobe(p.bounce[1], N), lobe(p.bounce[2], N)), 0);
    return dome_irradiance(N) * min(open, lobe_visibility(p.visibility, N)) + bounce * open;
}

// The open share of a reflection along L: a cosine lobe w either side in each slice, w fitted to
// a GGX ray cast, counted only within the sectors, as a slice across a floor's reflection holds
// it past the floor's horizon. It skips the sector beside each horizon: along a faceted ball's
// edges the depth normal is a few degrees off. Faded as dome_radiance fades, then capped by the
// probes' mean visibility, as EEVEE scales its world reflection by the local mean light.
float reflection_unoccluded(float3 N, float3 L, float alpha)
{
    float w = min(4 * atan(alpha), 3.1415927 / 2);
    float edge = 3.1415927 / 2 - 3.1415927 / SECTORS;
    float occluded = 0;
    float whole = 0;
    for (uint i = 0; i < SLICES; i++)
    {
        Slice s = slices[i];
        float2 in_plane = float2(dot(L, slice_view), dot(L, s.axis));
        float l = length(in_plane);
        float n = atan2(in_plane.y, in_plane.x);
        n -= 6.2831853 * round((n - s.normal) / 6.2831853);
        float x = max(n - w, s.normal - edge);
        float y = min(n + w, s.normal + edge);
        whole += l * lobe(n, x, y);
        occluded += l * hidden(s, s.occluded & ~(1u | 1u << (SECTORS - 1)), n, x, y);
    }
    float open = whole > 0 ? 1 - occluded / whole : 1;
    float4 v = probed(N).visibility;
    float seen = lerp(saturate(v.x), lobe_visibility(v, N), matte(alpha));
    return min(lerp(open, unoccluded(N), matte(alpha)), seen);
}

// A refracted ray passes into the room behind, which only the probes' mean visibility knows of.
float refraction_unoccluded(float3 N)
{
    return saturate(probed(N).visibility.x);
}
