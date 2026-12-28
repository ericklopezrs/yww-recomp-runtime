// A rect list of four vertices, for renderers that have no rect primitive.
#pragma once
#include <cstdint>

namespace gx2 {

// The console builds the rect from the first three vertices. Without that primitive the fourth vertex
// is drawn too, so the triangulation has to follow the order the title gives the corners in:
// - quad order (perimeter): a quad. TP HD's copy shaders.
// - with window-space positions (special state 0, PA_CL_VTE_CNTL without X/Y viewport scale) the
//   corners come row by row, top left, top right, bottom left, bottom right: a triangle strip.
//   A quad there leaves a triangle of a quarter of the rect undrawn.
inline uint32_t four_vertex_rect_primitive(uint32_t paClVteCntl) {
    const bool windowSpace = !(paClVteCntl & 0x5);  // VPORT_X_SCALE_ENA, VPORT_Y_SCALE_ENA
    return windowSpace ? 0x06 /* triangle strip */ : 0x13 /* quads */;
}

}  // namespace gx2
