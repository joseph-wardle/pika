// The meshes as every vertex stage reads them.

#pragma once

static const uint SMOOTH = 0xffffffff;
// No index, as src/surfel.rs NONE is no neighbour.
static const uint NONE = 0xffffffff;

// A2B10G10R10_SNORM, handedness in the top two bits.
uint pack_tangent(float4 t)
{
    uint3 xyz = uint3(int3(round(clamp(t.xyz, -1, 1) * 511))) & 0x3ff;
    uint w = t.w < 0 ? 3 : 1;
    return xyz.x | xyz.y << 10 | xyz.z << 20 | w << 30;
}

float4 unpack_tangent(uint packed)
{
    int3 xyz = (int3(packed) << int3(22, 12, 2)) >> 22;
    return float4(float3(xyz) / 511, float(int(packed) >> 30));
}

// src/geometry.rs Constants mirrors it.
struct Geometry
{
    float *points;
    float *normals;
    float *smooth;
    uint2 *vertices;
    float *texcoord;
    uint *vertex_texcoord;
    uint *tangents;
    float4 *instances;
};

struct Vertex
{
    // Left to the vertex stage.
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
