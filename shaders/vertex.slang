
#pragma once

#include "view.slang"

[[vk::push_constant]]
View *view;

struct Vertex
{
    float4 position;
    float3 world;
    // World space, not normalized. Zero for a degenerate normal.
    float3 normal;
    float2 texcoord;
    float3 tangent;
    float3 bitangent;
    uint flip;
    uint link;
};

float3 load3(float *values, uint i)
{
    return float3(values[3 * i], values[3 * i + 1], values[3 * i + 2]);
}

// Without its position on screen, which each vertex stage projects.
Vertex pull(Geometry g, uint vertex, uint instance)
{
    uint2 v = g.vertices[vertex];
    float4 *m = g.instances + 7 * instance;
    float4 p = float4(load3(g.points, v.x), 1);
    float4 world = float4(dot(m[0], p), dot(m[1], p), dot(m[2], p), 1);
    float3 n = v.y == SMOOTH ? load3(g.smooth, v.x) : load3(g.normals, v.y);
    uint t = g.vertex_texcoord[vertex];
    float4 tangent = unpack_tangent(g.tangents[vertex]);
    float3 bitangent = tangent.w * cross(n, tangent.xyz);

    Vertex o;
    o.world = world.xyz;
    o.normal = float3(dot(m[3].xyz, n), dot(m[4].xyz, n), dot(m[5].xyz, n));
    o.texcoord = t == NONE ? float2(0) : float2(g.texcoord[2 * t], g.texcoord[2 * t + 1]);
    // Surface directions move with the mesh, not its normals' inverse transpose.
    o.tangent = float3(dot(m[0].xyz, tangent.xyz), dot(m[1].xyz, tangent.xyz), dot(m[2].xyz, tangent.xyz));
    o.bitangent = float3(dot(m[0].xyz, bitangent), dot(m[1].xyz, bitangent), dot(m[2].xyz, bitangent));
    o.flip = asuint(m[6].x) & 1;
    o.link = asuint(m[6].y);
    return o;
}

// The Vulkan IDs include the draw's vertex offset and first instance. The prepass and the material
// pass both call this, so their depths match for EQUAL.
Vertex drawn(uint vertex, uint slot)
{
    Vertex o = pull(view->geometry, vertex, view->visible[slot]);
    o.position = project(view, float4(o.world, 1));
    return o;
}
