
#pragma once

#include "view.slang"

[[vk::push_constant]]
View *view;

// The Vulkan IDs include the draw's vertex offset and first instance. The prepass and the material
// pass both call this, so their depths match for EQUAL.
Vertex drawn(uint vertex, uint slot)
{
    Vertex o = pull(view->geometry, vertex, view->visible[slot]);
    o.position = project(view, float4(o.world, 1));
    return o;
}
