// GX2SetSpecialState(0, on) switches to window-space positions, and off restores the normal
// transform. Links gx2_state.cpp alone and calls the registered HLE functions: no game, no GPU.
#include "gx2/depth_range.h"
#include "gx2/gx2.h"
#include "gx2/gx2_cmd.h"
#include "gx2/gx2_regs.h"
#include "gx2/rect_list.h"
#include "runtime.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <map>
#include <string>

using namespace Latte;

static std::map<uint32_t, uint32_t> g_regs;
static std::map<std::string, PpcFunc>& functions() {
    static std::map<std::string, PpcFunc> m;
    return m;
}

HleReg::HleReg(const char*, const char* name, PpcFunc fn) { functions()[name] = fn; }
void log_msg(const char*, ...) {}
namespace gx2 {
void set_reg(uint32_t reg, uint32_t value) { g_regs[reg] = value; }
void set_stream_out_enable(bool, uint32_t) {}
bool stream_out_trace_enabled() { return false; }
}

static void call(const char* name, uint32_t a, uint32_t b) {
    Cpu c{};
    c.r[3] = a;
    c.r[4] = b;
    functions().at(name)(&c);
}

// how many of the two triangles of a primitive cover each sample of the unit square
static void assert_covers_once(uint32_t prim, const std::array<std::array<int, 2>, 4>& v) {
    using Tri = std::array<int, 3>;
    const std::array<Tri, 2> tris = prim == 6 ? std::array<Tri, 2>{Tri{0, 1, 2}, Tri{2, 1, 3}}
                                              : std::array<Tri, 2>{Tri{0, 1, 2}, Tri{0, 2, 3}};
    // coordinates x1000; the offsets keep samples off every edge and diagonal
    for (int y = 13; y < 1000; y += 50)
        for (int x = 29; x < 1000; x += 50) {
            int hits = 0;
            for (const Tri& t : tris) {
                int side[3];
                for (int e = 0; e < 3; ++e) {
                    const auto &a = v[t[e]], &b = v[t[(e + 1) % 3]];
                    side[e] = (b[0] - a[0]) * 1000 * (y - a[1] * 1000) - (b[1] - a[1]) * 1000 * (x - a[0] * 1000) > 0;
                }
                hits += side[0] == side[1] && side[1] == side[2];
            }
            assert(hits == 1);
        }
}

int main() {
    call("GX2SetSpecialState", 0, 1);
    const uint32_t vte = g_regs.at(REGADDR::PA_CL_VTE_CNTL), clip = g_regs.at(REGADDR::PA_CL_CLIP_CNTL);
    assert((vte & 0x3F) == 0);   // no viewport scale or offset
    assert((vte & 0x700) == 0x300);  // XY and Z used as given
    assert(clip & (1u << 16));   // no clipping
    assert(clip & (1u << 19));   // Z in [0, 1]
    assert(!(clip & (1u << 22)));  // the renderers skip draws with rasterization killed

    // no viewport Z transform either: what the shader exports is what the depth buffer gets
    const auto raw = gx2::viewport_depth_range(vte, true, 0.5f, 0.5f);
    assert(raw.minimum == 0.0f && raw.maximum == 1.0f);

    // the game's fill rect in this state: GX2DrawEx(RECTS, 4) with the corners row by row
    assert(gx2::four_vertex_rect_primitive(vte) == 6);
    assert_covers_once(gx2::four_vertex_rect_primitive(vte), {{{0, 0}, {1, 0}, {0, 1}, {1, 1}}});

    call("GX2SetSpecialState", 0, 0);
    // with the viewport transform, corners in quad order stay a quad
    const uint32_t normal = g_regs.at(REGADDR::PA_CL_VTE_CNTL);
    assert(gx2::four_vertex_rect_primitive(normal) == 0x13);
    const auto viewport = gx2::viewport_depth_range(normal, false, 0.5f, 0.5f);
    assert(viewport.minimum == 0.0f && viewport.maximum == 1.0f);
    assert(gx2::viewport_depth_range(normal, true, 0.5f, 0.5f).minimum == 0.5f);
    assert_covers_once(gx2::four_vertex_rect_primitive(normal), {{{0, 0}, {1, 0}, {1, 1}, {0, 1}}});
    assert(g_regs.at(REGADDR::PA_CL_VTE_CNTL) == 0x43F);
    const uint32_t restored = g_regs.at(REGADDR::PA_CL_CLIP_CNTL);
    g_regs.clear();
    call("GX2SetRasterizerClipControl", 1, 1);
    assert(g_regs.at(REGADDR::PA_CL_CLIP_CNTL) == restored);

    // other states leave the registers alone
    g_regs.clear();
    for (uint32_t state : {2u, 5u, 8u}) call("GX2SetSpecialState", state, 1);
    assert(g_regs.empty());
    // the television queries: an HD 16:9 set
    auto query = [](const char* name) {
        Cpu c{};
        c.r[3] = 0xDEADBEEF;
        functions().at(name)(&c);
        return c.r[3];
    };
    assert(query("GX2GetSystemTVScanMode") == 4);    // 720p
    assert(query("GX2GetSystemTVAspectRatio") == 1);  // 16:9

    puts("special state test passed");
}
