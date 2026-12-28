// The depth range of the viewport transform.
#pragma once
#include <cstdint>

namespace gx2 {

struct DepthRange { float minimum, maximum; };

// Without viewport Z scale and offset (PA_CL_VTE_CNTL, special state 0) the depth a vertex shader
// exports reaches the depth buffer as it is, whatever the viewport registers hold.
inline DepthRange viewport_depth_range(uint32_t paClVteCntl, bool dxClipSpace, float zOffset, float zScale) {
    if (!(paClVteCntl & 0x30)) return {0.0f, 1.0f};  // VPORT_Z_SCALE_ENA, VPORT_Z_OFFSET_ENA
    return {dxClipSpace ? zOffset : zOffset - zScale, zOffset + zScale};
}

}  // namespace gx2
