// GX2SetSpecialState(0, on) switches to window-space positions, and off restores the normal
// transform. Links gx2_state.cpp alone and calls the registered HLE functions: no game, no GPU.
#include "gx2/gx2.h"
#include "gx2/gx2_cmd.h"
#include "gx2/gx2_regs.h"
#include "runtime.h"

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

int main() {
    call("GX2SetSpecialState", 0, 1);
    const uint32_t vte = g_regs.at(REGADDR::PA_CL_VTE_CNTL), clip = g_regs.at(REGADDR::PA_CL_CLIP_CNTL);
    assert((vte & 0x3F) == 0);   // no viewport scale or offset
    assert((vte & 0x700) == 0x300);  // XY and Z used as given
    assert(clip & (1u << 16));   // no clipping
    assert(clip & (1u << 19));   // Z in [0, 1]
    assert(!(clip & (1u << 22)));  // the renderers skip draws with rasterization killed

    call("GX2SetSpecialState", 0, 0);
    assert(g_regs.at(REGADDR::PA_CL_VTE_CNTL) == 0x43F);
    const uint32_t restored = g_regs.at(REGADDR::PA_CL_CLIP_CNTL);
    g_regs.clear();
    call("GX2SetRasterizerClipControl", 1, 1);
    assert(g_regs.at(REGADDR::PA_CL_CLIP_CNTL) == restored);

    // other states leave the registers alone
    g_regs.clear();
    for (uint32_t state : {2u, 5u, 8u}) call("GX2SetSpecialState", state, 1);
    assert(g_regs.empty());
    puts("special state test passed");
}
