// The horizon scan over the depth copy, one pixel per thread between the prepass and shading. Not
// ray queries: a structure over deforming, subdivided meshes takes gigabytes, and lone rays are
// noisy without a denoiser.

#include "view.slang"

struct Push
{
    View *view;
    uint first;
    uint count;
    uint stride;
    uint unused;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

static const uint STEPS = 16;

float slice_angle(float3 V, float3 axis, float3 d)
{
    return atan2(dot(d, axis), dot(d, V));
}

// From the face's horizon in the slice toward its normal, wrapped at the normal's antipode, which
// is below the surface. `up` is the face normal over its length in the slice, so a point on the
// face reads 0 although snapping to a pixel moves it off the slice.
float past_horizon(float3 up, float3 horizon, float3 d)
{
    return 3.1415927 / 2 - atan2(dot(d, horizon), dot(d, up));
}

// The sectors whose centres lie between the surface's front, as P sees it, and its back.
uint sectors(float3 up, float3 horizon, float3 front, float3 back)
{
    float a = past_horizon(up, horizon, front);
    float d = past_horizon(up, horizon, back) - a;
    d -= 6.2831853 * round(d / 6.2831853);
    float2 span = saturate(float2(min(a, a + d), max(a, a + d)) / 3.1415927) * SECTORS;
    uint first = uint(round(span.x));
    uint width = uint(round(span.y)) - first;
    return width == SECTORS ? ~0u : ((1u << width) - 1) << first;
}

// From P to the nearer drawn neighbour along `step`, or zero if neither side was drawn. The
// nearer side keeps a silhouette's or a crease's face normal on the face.
float3 nearer(View *view, int2 x, int2 step, float3 P)
{
    float3 best = float3(0);
    for (int side = -1; side <= 1; side += 2)
    {
        int2 q = x + side * step;
        if (any(q < 0) || any(q >= int2(view->extent)))
            continue;
        uint k = q.y * view->extent.x + q.x;
        if (view->depth[k] >= 1)
            continue;
        float3 d = (unproject(view, k) - P) * side;
        if (all(best == 0) || dot(d, d) < dot(best, best))
            best = d;
    }
    return best;
}

Occlusion scan(View *view, uint2 x)
{
    uint k = x.y * view->extent.x + x.x;
    Occlusion o;
    float3 P = unproject(view, k);
    float3 V = view->eye.w == 0 ? view->eye.xyz : normalize(view->eye.xyz - P);
    o.view = V;
    // Not the interpolated normal, which darkened a faceted ball's silhouette and facet edges.
    float3 n = cross(nearer(view, int2(x), int2(1, 0), P), nearer(view, int2(x), int2(0, 1), P));
    n = dot(n, n) > 0 ? normalize(n) : V;
    n = dot(n, V) < 0 ? -n : n;
    float2 pixel = float2(x) + 0.5;
    float2 ndc = pixel / float2(view->extent) * 2 - 1;
    float3 u = pattern(view, pixel);
    float distance = view->occlusion_distance;
    for (uint i = 0; i < SLICES; i++)
    {
        float phi = (i + u.x) * 3.1415927 / SLICES;
        float2 line = float2(cos(phi), sin(phi));
        float4 h = transform(view->unproject,
                             float4(ndc + line * 2 / float2(view->extent), 1 - view->depth[k], 1));
        float3 across = h.xyz / h.w - P;
        Slice s;
        s.axis = normalize(across - dot(across, V) * V);
        s.normal = slice_angle(V, s.axis, n);
        s.occluded = 0;
        float3 horizon = sin(s.normal) * V - cos(s.normal) * s.axis;
        float3 up = n / max(length(float2(dot(n, V), dot(n, s.axis))), 1e-4);
        float reach = distance / length(across);
        for (int side = -1; side <= 1 && reach >= 1; side += 2)
        {
            for (uint j = 0; j < STEPS; j++)
            {
                float t = (j + u.z) / STEPS;
                float2 q = pixel + float(side) * line * (t * t * reach);
                if (any(q < 0) || any(q >= float2(view->extent)))
                    break;
                uint2 y = uint2(q);
                uint m = y.y * view->extent.x + y.x;
                if (all(y == x) || view->depth[m] >= 1)
                    continue;
                float3 S = unproject(view, m);
                float3 front = S - P;
                if (dot(front, front) > distance * distance)
                    continue;
                float3 away = view->eye.w == 0 ? -view->eye.xyz : normalize(S - view->eye.xyz);
                // Half the reach thick, so a thin post halos the wall behind it. A sixteenth
                // fixes the post but opens the gaps between a crease's steps.
                s.occluded |= sectors(up, horizon, front, front + away * (distance / 2));
            }
        }
        o.slices[i] = s;
    }
    return o;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs(uint3 thread : SV_DispatchThreadID)
{
    View *view = push.view;
    for (uint i = thread.x; i < push.count; i += push.stride)
    {
        uint k = push.first + i;
        // The background is never shaded, so its slices are never read.
        if (view->depth[k] < 1)
            view->occlusion[k] = scan(view, uint2(k % view->extent.x, k / view->extent.x));
    }
}
