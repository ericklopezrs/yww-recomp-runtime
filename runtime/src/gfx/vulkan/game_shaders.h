// What can be read from the game's own files to build shaders before they are needed: programs and
// register lists (.bfsha, .gsh, stream-out), materials (.bfres inside .gfa), their translation to the
// renderer's GLSL, and the list of pipelines to prepare from them. Used by the preparation
// (prepare.cpp) and by runtime/tools/shader_coverage.cpp. No renderer or Vulkan types here. Everything
// read or made from it is derived from the game: it stays on the player's machine.
#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "pipeline_record.h"

namespace gfxvk::prep {

namespace precord = gfxvk::precord;
using Bytes = std::vector<uint8_t>;
using Regs = std::map<uint32_t, uint32_t>;  // context register offset (from 0xA000) -> value

// the runtime's program hash (shaders.cpp)
uint64_t hash_bytes(const void* bytes, size_t size);
uint32_t le(const uint8_t* p);  // as stored in GFAC headers

struct Stage {
    uint64_t program = 0;
    Regs regs;
    std::map<int, int> dims;  // texture unit -> Latte dimension, when it is not 2D
    bool listed = false;      // some file stores exactly this register list (nothing was added to it)
};
// The stages of a program with a geometry shader (shaders.h, translate_geometry)
struct Geometry {
    const Stage* vs = nullptr;
    const Stage* ps = nullptr;  // null: none
    Stage gs;                   // registers of the geometry and the copy program
    uint64_t copy = 0;          // the copy program
};
struct Content {
    std::mutex lock;
    std::deque<Stage> widened;  // plan.cpp: stages with added semantics
    std::map<uint64_t, Bytes> programs[2];  // [vertex]
    std::map<std::string, Stage> stages[2];  // by content (regs, dims), so repeats are one
    std::set<std::pair<const Stage*, const Stage*>> pairs;  // vertex, pixel (null: stream-out or none)
    std::map<std::string, Geometry> geometry;     // by content; not in `pairs`
    std::map<uint64_t, Bytes> geometryPrograms;   // geometry and copy programs

    const Stage* add(bool vertex, const uint8_t* code, size_t size, const Regs& regs, const std::map<int, int>& dims,
                     bool listed = true) {
        Stage stage{hash_bytes(code, size), regs, dims};
        std::string id(reinterpret_cast<const char*>(&stage.program), 8);
        for (const auto& [r, v] : regs) id += std::to_string(r) + ':' + std::to_string(v) + ' ';
        for (const auto& [u, d] : dims) id += 't' + std::to_string(u) + ':' + std::to_string(d);
        std::lock_guard<std::mutex> guard(lock);
        programs[vertex].try_emplace(stage.program, code, code + size);
        Stage& kept = stages[vertex].try_emplace(std::move(id), std::move(stage)).first->second;
        kept.listed |= listed;
        return &kept;
    }
    void pair(const Stage* vs, const Stage* ps) {
        std::lock_guard<std::mutex> guard(lock);
        pairs.insert({vs, ps});
    }
};

struct Input {
    std::array<uint32_t, precord::kContextWords> context{};
    std::array<uint32_t, precord::kTexWords> textures{};
    uint32_t primitive = 4;
};

struct Prepared {
    std::set<uint64_t> shaders[2];
    std::set<std::pair<uint64_t, uint64_t>> pairs;  // GLSL hashes; 0 for no pixel shader
    std::map<std::pair<uint64_t, uint64_t>, uint32_t> outputs;  // pair -> CB_SHADER_MASK
    std::set<std::pair<uint64_t, uint64_t>> listed;  // pairs reachable without adding a semantic
    std::set<std::pair<uint64_t, uint64_t>> programPairs;
    std::map<uint64_t, std::vector<Input>> inputs[2];  // by program, to explain misses
    size_t failed = 0;
};

// CB_BLENDn_CONTROL as what it asks of the driver: source, destination and operation, color then alpha
// (VkBlendFactor and VkBlendOp, 5 bits each, as the pipeline record stores them)
uint32_t blend_factors(uint32_t control);
// the control used where nothing says which: source alpha over, alpha replaced
constexpr uint32_t kBlendOver = 0x20010504u;
// What the driver compiles a pipeline against, beyond the two shaders (measured on NVIDIA by creating
// pipelines that differ in one field): depth test, logic operation, and per color attachment whether it
// exists, its format, its write mask, whether it blends and with which factors. Vertex formats and
// strides, culling, depth format and function, stencil and topology cost nothing. Formats are not here:
// the preparation assumes the game's usual ones (RGBA8, R8 as the second target).
struct DriverState {
    uint32_t depthTest = 0, logic = 0, count = 0, defined = 0, mask = 0, blend = 0;
    uint32_t control = 0;  // CB_BLENDn_CONTROL of the targets that blend
    auto tie() const {
        return std::make_tuple(depthTest, logic, count, defined, mask, blend, blend ? blend_factors(control) : 0u);
    }
    bool operator<(const DriverState& o) const { return tie() < o.tie(); }
    bool operator==(const DriverState& o) const { return tie() == o.tie(); }
    std::string text() const {
        char s[144];
        snprintf(s, sizeof s, "depth %u, targets %u (present %x, write %08x, blend %02x %x)%s", depthTest, count,
                 defined, mask, blend, blend ? blend_factors(control) : 0, logic ? ", logic op" : "");
        return s;
    }
};

uint64_t text_hash(const std::string& s);
Bytes read_file(const std::string& path);
// plain or compressed GFAC: false if it is neither
bool gfac_inflate(const Bytes& file, Bytes& out);
int latte_dim(uint32_t type);
Regs pm4(const uint8_t* p, size_t size);
void scan(const Bytes& data, Content& content);
size_t load_content(const std::string& folder, Content& content);
// GLSL as the runtime would make it, with generic fetch; empty when it fails. Not thread-safe.
// With a geometry shader in the registers, the vertex stage is the one before it; ringParameters then
// takes what it passes on, which translate_geometry needs.
std::string translate(bool vertex, const Bytes& program, uint64_t programHash, const Input& in,
                      uint32_t* ringParameters = nullptr);
std::string translate_geometry(const Bytes& program, uint64_t programHash, const Bytes& copy, const Input& in,
                               uint32_t ringParameters);
Input prepared_input(const Stage& own, const Stage* pixel, bool vertex, uint32_t alpha);
Input geometry_input(const Geometry& geometry);  // for its vertex and geometry stages
Prepared prepare(const Content& content);
DriverState driver_state(const precord::PipelineRecord& r);
std::vector<DriverState> guesses(uint32_t shaderMask, int level);

// ------------------------------------------------------------ the plan (plan.cpp)

// One pipeline to prepare. The stages belong to the Plan's contents.
struct PlanItem {
    const Stage* vs = nullptr;
    const Stage* ps = nullptr;  // null: stream-out or depth only
    uint32_t alpha = 0;
    DriverState state;
    uint64_t vh = 0, ph = 0;  // GLSL hashes (text_hash); ph is 0 without a pixel shader
    const Geometry* geometry = nullptr;
    uint64_t gh = 0;          // and its geometry shader's GLSL hash
    uint32_t uses = 0;        // game files whose materials ask for it; ~0 for the fixed set
};

struct Plan {
    // materials' programs, all of content/, and what is not in the material shader archives
    Content materials, all, fixed;
    std::vector<PlanItem> items;  // no two alike; the most widely used first
    size_t fixedItems = 0, geometryItems = 0, jobs = 0, failedTranslations = 0;
    // by programs' hash: the microcode, whichever content holds it
    const Bytes& program(bool vertex, uint64_t hash) const;
};

// materials' combinations of static options + the programs no material can name (.gsh, stream-out,
// the yarn shaders). `progress` is told what is being done; `cancelled` is polled.
bool build_plan(const std::string& content, Plan& plan, void (*progress)(const char*), bool (*cancelled)());

}  // namespace gfxvk::prep
