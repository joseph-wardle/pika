// What a generated pixel stage reads in the capture, in place of frame.slang: a furnace. With no
// lights and no reflection, under a sky of `sky` seen along the normal, a surface shows its diffuse
// albedo times `sky`, plus its emission, as the view's diffuse light would light it.

#pragma once

#include "square.slang"

// src/surfel.rs mirrors it.
struct Capture
{
    Geometry geometry;
    float3 low;
    float spacing;
    float3 high;
    // The view looks along it.
    uint axis;
    uint2 extent;
    uint reserve;
    uint unused;
    Surfel *surfels;
    Atomic<uint> *count;
    // Each drawn instance's mesh, as `Surfel::mesh` keeps it.
    uint *meshes;
};

[[vk::push_constant]]
Capture *capture;

// The irradiance a surface receives, which the capture's entry sets before each evaluation.
static float sky;

// Along the normal, so the albedo doesn't depend on the capture's axis.
#define u_viewPosition (vd.positionWorld + vd.normalWorld)

struct Incident
{
    float3 direction;
    float3 illuminance;
};

struct Lights
{
    [mutating]
    bool next(out Light light)
    {
        light = {};
        return false;
    }
}

Lights lights_at(float3 P, int link)
{
    return Lights();
}

Incident incident_light(Light light, float3 P, float3 N)
{
    return Incident();
}

float visibility(Light light, float3 P)
{
    return 0;
}

void load_surface(float3 P) {}

float3 mx_environment_irradiance(float3 N)
{
    return sky;
}

float3 dome_radiance(float3 N, float3 L, float alpha)
{
    return 0;
}

float reflection_unoccluded(float3 N, float3 L, float alpha)
{
    return 0;
}

float refraction_unoccluded(float3 N)
{
    return 0;
}

// Across the image, up it, then along the view.
float3 turned(float3 p)
{
    return capture->axis == 0 ? p.yzx : capture->axis == 1 ? p.zxy : p;
}

// Pixels are `spacing` wide from the low corner, and depth spans the box, so the box clips. The
// Vulkan instance ID includes the draw's first instance.
Vertex captured(uint vertex, uint instance)
{
    Vertex o = pull(capture->geometry, vertex, instance);
    float3 q = turned(o.world - capture->low);
    float2 image = q.xy / (float2(capture->extent) * capture->spacing) * 2 - 1;
    o.position = float4(image, q.z / turned(capture->high - capture->low).z, 1);
    return o;
}

// Counted past the reserve, so the host can coarsen the spacing to fit.
void append(float3 position, uint mesh, float3 albedo, float3 emission)
{
    // The face's, not the shading normal, which a smoothed flat wall tilts off its plane.
    float3 normal = cross(ddx(position), ddy(position));
    uint i = capture->count->increment();
    if (i >= capture->reserve)
        return;
    Surfel s;
    s.position = position;
    s.normal = dot(normal, normal) > 0 ? normalize(normal) : float3(0);
    s.albedo = packed(float4(albedo, 0));
    s.emission = packed(float4(emission, 0));
    s.mesh = mesh;
    capture->surfels[i] = s;
}
