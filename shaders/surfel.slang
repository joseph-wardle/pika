// The capture: the static meshes drawn along one axis over the grid's box, with no attachments or
// depth test, each fragment appending a surfel. Three draws, one per axis, see every surface.

#include "view.slang"

// src/surfel.rs BYTES.
struct Surfel
{
    float3 position;
    // World space, as authored, not facing any view. Zero for a degenerate normal.
    float3 normal;
};

// src/surfel.rs mirrors it.
struct Push
{
    float3 low;
    float spacing;
    float3 high;
    // The view looks along it.
    uint axis;
    uint2 extent;
    uint reserve;
    uint unused;
    float *points;
    float *normals;
    float *smooth;
    uint2 *vertices;
    float4 *instances;
    Surfel *surfels;
    Atomic<uint> *count;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

float3 load3(float *values, uint i)
{
    return float3(values[3 * i], values[3 * i + 1], values[3 * i + 2]);
}

// Across the image, up it, then along the view.
float3 turned(float3 p)
{
    return push.axis == 0 ? p.yzx : push.axis == 1 ? p.zxy : p;
}

struct Varyings
{
    float4 position : SV_Position;
    float3 world : WORLD;
    float3 normal : NORMAL;
};

// The Vulkan IDs include the draw's vertex offset and first instance.
[shader("vertex")]
Varyings vs(uint vertex : SV_VulkanVertexID, uint instance : SV_VulkanInstanceID)
{
    uint2 v = push.vertices[vertex];
    float4 *m = push.instances + 7 * instance;
    float4 p = float4(load3(push.points, v.x), 1);
    float3 world = float3(dot(m[0], p), dot(m[1], p), dot(m[2], p));
    float3 n = v.y == SMOOTH ? load3(push.smooth, v.x) : load3(push.normals, v.y);
    // Pixels are `spacing` wide from the low corner, and depth spans the box, so the box clips.
    float3 q = turned(world - push.low);
    float2 image = q.xy / (float2(push.extent) * push.spacing) * 2 - 1;
    Varyings o;
    o.position = float4(image, q.z / turned(push.high - push.low).z, 1);
    o.world = world;
    o.normal = float3(dot(m[3].xyz, n), dot(m[4].xyz, n), dot(m[5].xyz, n));
    return o;
}

[shader("fragment")]
void fs(Varyings v)
{
    // Counted past the reserve, so the host can coarsen the spacing to fit.
    uint i = push.count->increment();
    if (i >= push.reserve)
        return;
    Surfel s;
    s.position = v.world;
    s.normal = dot(v.normal, v.normal) > 0 ? normalize(v.normal) : float3(0);
    push.surfels[i] = s;
}
