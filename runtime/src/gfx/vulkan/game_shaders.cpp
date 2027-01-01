// See game_shaders.h.
#include "game_shaders.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>

#include "Cafe/HW/Latte/Core/FetchShader.h"
#include "Cafe/HW/Latte/Core/LatteShader.h"
#include "Cafe/HW/Latte/ISA/RegDefines.h"
#include "Cafe/HW/Latte/LegacyShaderDecompiler/LatteDecompiler.h"
#include "gfx/area_sample.h"
#include "util/helpers/StringBuf.h"

namespace gfxvk::prep {

namespace fs = std::filesystem;

uint32_t be(const uint8_t* p) { return uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]; }
uint32_t le(const uint8_t* p) { return uint32_t(p[3]) << 24 | p[2] << 16 | p[1] << 8 | p[0]; }

// the runtime's program hash (gfx/vulkan/shaders.cpp hash_bytes)
uint64_t hash_bytes(const void* bytes, size_t size) {
    uint64_t hash = 0x9E3779B97F4A7C15ull;
    const auto* p = static_cast<const uint8_t*>(bytes);
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t word;
        std::memcpy(&word, p + i, 8);
        hash = (hash ^ word) * 0xFF51AFD7ED558CCDull;
        hash ^= hash >> 32;
    }
    for (; i < size; ++i) hash = (hash ^ p[i]) * 0x100000001B3ull;
    return hash ^ (hash >> 29);
}

// ------------------------------------------------------------ content/

// The byte pair encoding of the game's GFAC archives (GFCP type 1)
Bytes unpack(const uint8_t* in, size_t n, size_t expected) {
    Bytes out;
    out.reserve(expected);
    size_t p = 0;
    uint8_t left[256], right[256], stack[512];
    while (p < n && out.size() < expected) {
        for (int i = 0; i < 256; i++) left[i] = uint8_t(i);
        int c = 0, count = in[p++];
        while (c < 256 && p < n) {
            if (count > 127) {
                c += count - 127;
                count = 0;
            }
            if (c >= 256) break;
            for (int i = 0; i <= count && c < 256 && p < n; i++, c++) {
                left[c] = in[p++];
                if (c != left[c] && p < n) right[c] = in[p++];
            }
            if (c < 256 && p < n) count = in[p++];
        }
        if (p + 2 > n) break;
        int size = in[p] << 8 | in[p + 1];
        p += 2;
        int depth = 0;
        for (;;) {
            int b;
            if (depth) b = stack[--depth];
            else {
                if (!size-- || p >= n) break;
                b = in[p++];
            }
            if (b == left[b]) out.push_back(uint8_t(b));
            else {
                if (depth > 500) return out;
                stack[depth++] = right[b];
                stack[depth++] = left[b];
            }
        }
    }
    return out;
}

// GX2 sampler variable type -> Latte texture dimension
int latte_dim(uint32_t type) { return type == 0 ? 0 : type == 2 ? 5 : type == 3 ? 2 : type == 4 ? 3 : 1; }

// register writes of a PM4 list (IT_SET_CONTEXT_REG)
Regs pm4(const uint8_t* p, size_t size) {
    Regs regs;
    for (size_t i = 0; i + 8 <= size;) {
        const uint32_t header = be(p + i), count = ((header >> 16) & 0x3FFF) + 1;
        if (header >> 30 != 3 || i + 4 + 4 * size_t(count) > size) break;
        if (((header >> 8) & 0xFF) == 0x69)
            for (uint32_t k = 0, first = be(p + i + 4); k + 1 < count; k++) regs[first + k] = be(p + i + 8 + 4 * k);
        i += 4 + 4 * count;
    }
    return regs;
}

// registers of a raw GX2VertexShader / GX2PixelShader structure, as GX2SetVertexShader writes them
Regs gx2_regs(const uint8_t* p, bool vertex) {
    Regs r;
    auto w = [&](int i) { return be(p + 4 * i); };
    if (vertex) {
        r[mmSPI_VS_OUT_CONFIG - 0xA000] = w(2);
        r[mmPA_CL_VS_OUT_CNTL - 0xA000] = w(14);
        for (uint32_t i = 0; i < w(3) && i < 10; i++) r[mmSPI_VS_OUT_ID_0 - 0xA000 + i] = w(4 + i);
        for (uint32_t i = 0; i < w(16) && i < 32; i++) r[mmSQ_VTX_SEMANTIC_0 - 0xA000 + i] = w(17 + i);
    } else {
        r[mmSPI_PS_IN_CONTROL_0 - 0xA000] = w(2);
        r[mmSPI_PS_IN_CONTROL_1 - 0xA000] = w(3);
        for (uint32_t i = 0; i < w(4) && i < 32; i++) r[mmSPI_PS_INPUT_CNTL_0 - 0xA000 + i] = w(5 + i);
        r[mmCB_SHADER_MASK - 0xA000] = w(37);
        r[mmCB_SHADER_CONTROL - 0xA000] = w(38);
        r[mmDB_SHADER_CONTROL - 0xA000] = w(39);
        r[mmSPI_INPUT_Z - 0xA000] = w(40);
    }
    return r;
}

// Programs with a geometry shader: an FSHA entry (below) with its record at +0x38 and the copy program's at
// +0x3C (stage 3), all marked 2 where the others have 1. Their vertex stage gets no added semantics: the
// shapes drawn with them have the listed ones.
bool parse_geometry(const uint8_t* d, size_t n, size_t x, Content& content) {
    auto word = [&](size_t i) { return i + 4 <= n ? be(d + i) : 0u; };
    auto target = [&](size_t i) { return int64_t(i) + int32_t(word(i)); };
    struct Record { const uint8_t* code; size_t size; const uint8_t* list; size_t listSize; };
    auto record = [&](size_t from, uint32_t stage, Record& out) {
        const int64_t at = target(from);
        if (!word(from) || at < 0 || at + 24 > int64_t(n) || word(at) != (stage << 24 | 0x020000)) return false;
        const uint32_t size = word(at + 8), listSize = word(at + 12);
        const int64_t code = target(at + 16), list = target(at + 20);
        if (size < 16 || size > 0x80000 || size % 8 || listSize < 8 || listSize > 0x400 || code < 0 || list < 0 ||
            code + size > int64_t(n) || list + listSize > int64_t(n))
            return false;
        out = {d + code, size, d + list, listSize};
        return true;
    };
    Record v, g, c, p;
    if (!record(x, 2, v) || !record(x + 4, 4, g) || !record(x + 8, 3, c)) return false;
    const bool hasPixel = record(x + 12, 5, p);
    const int64_t model = target(x + 0x14);
    if (model < 0 || model + 0x50 > int64_t(n)) return false;
    Geometry out;
    std::map<int, int> dims[3];
    const uint32_t samplers = d[model + 9];
    const int64_t types = target(model + 0x44), units = target(x - 0x34 + 0x2C);
    if (types >= 0 && units >= 0 && types + 8 * int64_t(samplers) <= int64_t(n) &&
        units + 4 * int64_t(samplers) <= int64_t(n))
        for (uint32_t s = 0; s < samplers; s++) {
            const int dim = latte_dim(d[types + 8 * s + 1]);
            for (int stage = 0; stage < 3; stage++)  // vertex, geometry, pixel
                if (dim != 1 && d[units + 4 * s + stage] < 18) dims[stage][d[units + 4 * s + stage]] = dim;
        }
    out.gs.program = hash_bytes(g.code, g.size);
    out.gs.regs = pm4(g.list, g.listSize);
    for (const auto& [r, value] : pm4(c.list, c.listSize)) out.gs.regs[r] = value;
    out.gs.dims = dims[1];
    out.copy = hash_bytes(c.code, c.size);
    out.vs = content.add(true, v.code, v.size, pm4(v.list, v.listSize), dims[0]);
    if (hasPixel) out.ps = content.add(false, p.code, p.size, pm4(p.list, p.listSize), dims[2]);
    std::string id;
    auto stage = [&](const Stage* s) {
        id += s ? std::to_string(s->program) : "-";
        if (s) for (const auto& [r, value] : s->regs) id += ' ' + std::to_string(r) + ':' + std::to_string(value);
        if (s) for (const auto& [u, dim] : s->dims) id += " t" + std::to_string(u) + ':' + std::to_string(dim);
        id += '|';
    };
    stage(out.vs), stage(&out.gs), stage(out.ps);
    id += std::to_string(out.copy);
    std::lock_guard<std::mutex> guard(content.lock);
    content.geometryPrograms.try_emplace(out.gs.program, g.code, g.code + g.size);
    content.geometryPrograms.try_emplace(out.copy, c.code, c.code + c.size);
    content.geometry.try_emplace(std::move(id), std::move(out));
    return true;
}

// One FSHA (NintendoWare shader archive, Wii U). A program table entry points at its vertex record
// (+0x34) and pixel record (+0x40) and back at its shading model (+0x48). A record is
// {stage, 0, size, list size, program, register list}. The shading model names the vertex attributes
// and sampler types; the entry gives each sampler's texture unit.
//
// At run time some vertex shaders list semantics after the ones their register list holds: attribute
// locations of the shading model, which ones depends on what is drawn. Guessed: none, any one, any
// two, or all the locations the list lacks, in ascending order.
void parse_fsha(const uint8_t* d, size_t n, Content& content) {
    auto word = [&](size_t i) { return i + 4 <= n ? be(d + i) : 0u; };
    auto target = [&](size_t i) { return int64_t(i) + int32_t(word(i)); };
    struct Record { const uint8_t* code; size_t size; const uint8_t* list; size_t listSize; };
    auto record = [&](int64_t at, uint32_t stage, Record& out) {
        if (at < 0 || at + 24 > int64_t(n) || word(at) != (stage << 24 | 0x010000) || word(at + 4)) return false;
        const uint32_t size = word(at + 8), listSize = word(at + 12);
        const int64_t code = target(at + 16), list = target(at + 20);
        if (size < 16 || size > 0x80000 || size % 8 || listSize < 32 || listSize > 0x400 || code < 0 ||
            list < 0 || code + size > int64_t(n) || list + listSize > int64_t(n))
            return false;
        out = {d + code, size, d + list, listSize};
        return true;
    };
    for (size_t x = 0x34; x + 0x18 <= n; x += 4) {
        Record v, p;
        if (!word(x)) continue;
        if (parse_geometry(d, n, x, content)) continue;
        if (!record(target(x), 2, v)) continue;
        const bool hasPixel = word(x + 12) && record(target(x + 12), 5, p);
        const int64_t model = target(x + 0x14);
        if (model < 0 || model + 0x50 > int64_t(n)) continue;
        const size_t entry = x - 0x34;
        Regs vr = pm4(v.list, v.listSize), pr = hasPixel ? pm4(p.list, p.listSize) : Regs{};
        std::map<int, int> vdims, pdims;
        const uint32_t attributes = d[model + 8];
        const int64_t table = target(model + 0x3C);
        const uint32_t semantic0 = mmSQ_VTX_SEMANTIC_0 - 0xA000;
        uint32_t slots = 0;
        while (slots < 32 && vr.count(semantic0 + slots)) slots++;
        std::set<uint32_t> absent;
        if (attributes <= 32 && table >= 0 && table + 4 * int64_t(attributes) <= int64_t(n))
            for (uint32_t a = 0; a < attributes; a++) absent.insert(d[table + 4 * a + 3]);
        for (uint32_t i = 0; i < slots; i++) absent.erase(vr[semantic0 + i]);
        const std::vector<uint32_t> more(absent.begin(), absent.end());
        std::vector<std::vector<uint32_t>> additions{{}};
        for (size_t i = 0; i < more.size(); i++) {
            additions.push_back({more[i]});
            for (size_t j = i + 1; j < more.size(); j++) additions.push_back({more[i], more[j]});
        }
        if (more.size() > 2) additions.push_back(more);
        const uint32_t samplers = d[model + 9];
        const int64_t types = target(model + 0x44), units = target(entry + 0x2C);
        if (types >= 0 && units >= 0 && types + 8 * int64_t(samplers) <= int64_t(n) &&
            units + 4 * int64_t(samplers) <= int64_t(n))
            for (uint32_t s = 0; s < samplers; s++) {
                const int dim = latte_dim(d[types + 8 * s + 1]);
                if (dim == 1) continue;
                if (d[units + 4 * s] < 18) vdims[d[units + 4 * s]] = dim;
                if (d[units + 4 * s + 2] < 18) pdims[d[units + 4 * s + 2]] = dim;
            }
        const Stage* ps = hasPixel ? content.add(false, p.code, p.size, pr, pdims) : nullptr;
        for (const auto& extra : additions) {
            if (slots + extra.size() > 32) continue;
            Regs regs = vr;
            for (size_t i = 0; i < extra.size(); i++) regs[semantic0 + slots + i] = extra[i];
            content.pair(content.add(true, v.code, v.size, regs, vdims, extra.empty()), ps);
        }
    }
}

// stream-out vertex shaders are stored as raw GX2VertexShader structures, outside the program tables
void parse_streamout(const uint8_t* d, size_t n, Content& content) {
    for (size_t i = 208; i + 80 <= n; i += 4) {
        const uint32_t size = be(d + i);
        if (size < 16 || size > 0x80000 || size % 8) continue;
        const int64_t code = int64_t(i) + 4 + int32_t(be(d + i + 4));
        if (code < 0 || code % 256 || code + size > int64_t(n)) continue;
        const uint8_t* s = d + i - 208;
        if (be(s + 12) > 10 || !be(s + 64) || be(s + 64) > 32 || be(s + 4) > 1 || be(s + 272) != 1) continue;
        bool semantics = true;
        for (int q = 0; q < 32; q++)
            semantics &= be(s + 68 + 4 * q) <= 0xFF || be(s + 68 + 4 * q) == 0xFFFFFFFFu;
        if (!semantics) continue;
        Regs regs = gx2_regs(s, true);
        regs[mmVGT_STRMOUT_EN - 0xA000] = 1;
        for (int b = 0; b < 4; b++) regs[mmVGT_STRMOUT_VTX_STRIDE_0 - 0xA000 + 4 * b] = be(s + 276 + 4 * b) >> 2;
        content.pair(content.add(true, d + code, size, regs, {}), nullptr);
    }
}

// .gsh (GFD): header and program blocks; the n-th vertex shader goes with the n-th pixel shader
void parse_gfd(const uint8_t* d, size_t n, Content& content) {
    if (n < 32) return;
    size_t at = be(d + 4);
    std::vector<const Stage*> stages[2];
    const uint8_t* header[2] = {};
    size_t headerSize[2] = {};
    while (at + 32 <= n && !std::memcmp(d + at, "BLK{", 4)) {
        const uint32_t hs = be(d + at + 4), type = be(d + at + 16), size = be(d + at + 20);
        if (hs < 32 || at + hs + size > n) break;
        const uint8_t* data = d + at + hs;
        if (type == 3 && size >= 208) header[1] = data, headerSize[1] = size;
        if (type == 6 && size >= 164) header[0] = data, headerSize[0] = size;
        if ((type == 5 || type == 7) && header[type == 5]) {
            const bool vertex = type == 5;
            const uint8_t* h = header[vertex];
            const size_t hn = headerSize[vertex], samplers = vertex ? 252 : 208;
            std::map<int, int> dims;
            if (samplers + 8 <= hn) {
                const uint32_t count = be(h + samplers), table = be(h + samplers + 4) & 0xFFFFF;
                for (uint32_t s = 0; s < count && s < 18 && table + 12 * (s + 1) <= hn; s++) {
                    const uint32_t unit = be(h + table + 12 * s + 8);
                    const int dim = latte_dim(be(h + table + 12 * s + 4));
                    if (dim != 1 && unit < 18) dims[unit] = dim;
                }
            }
            stages[vertex].push_back(content.add(vertex, data, size, gx2_regs(h, vertex), dims));
        }
        at += hs + size;
        if (type == 1) break;
    }
    for (size_t i = 0; i < stages[1].size(); i++)
        content.pair(stages[1][i], i < stages[0].size() ? stages[0][i] : nullptr);
}

void scan(const Bytes& data, Content& content) {
    const uint8_t* p = data.data();
    const size_t n = data.size();
    auto find = [&](size_t from, const char* magic) {
        return size_t(std::search(p + from, p + n, magic, magic + 4) - p);
    };
    for (size_t at = find(0, "FSHA"); at < n; at = find(at + 4, "FSHA")) {
        const size_t end = find(at + 4, "FSHA");
        parse_fsha(p + at, end - at, content);
        parse_streamout(p + at, end - at, content);
    }
    for (size_t at = find(0, "Gfx2"); at < n; at = find(at + 4, "Gfx2")) parse_gfd(p + at, n - at, content);
}

Bytes read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return Bytes((std::istreambuf_iterator<char>(f)), {});
}

bool gfac_inflate(const Bytes& d, Bytes& out) {
    if (d.size() <= 20 || std::memcmp(d.data(), "GFAC", 4)) return false;
    const char* magic = "GFCP";
    const size_t at = std::search(d.begin(), d.end(), magic, magic + 4) - d.begin();
    if (at + 20 > d.size()) return false;  // stored uncompressed (shader/keito)
    const uint32_t size = le(&d[at + 8 + 4]), packed = le(&d[at + 16]);
    out = unpack(&d[at + 20], std::min<size_t>(packed, d.size() - at - 20), size);
    return true;
}

size_t load_content(const std::string& folder, Content& content) {
    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(folder))
        if (e.is_regular_file() && e.path().extension() != ".bfstm" && e.path().extension() != ".bfsar")
            files.push_back(e.path());
    std::atomic<size_t> next{0};
    std::vector<std::thread> threads;
    for (unsigned k = 0; k < std::max(1u, std::thread::hardware_concurrency()); k++)
        threads.emplace_back([&] {
            for (size_t i; (i = next++) < files.size();) {
                const Bytes d = read_file(files[i].string());
                Bytes inner;
                scan(gfac_inflate(d, inner) ? inner : d, content);
            }
        });
    for (auto& t : threads) t.join();
    return files.size();
}

// The runtime's decompile() (gfx/vulkan/shaders.cpp) without graphics packs, vertex shaders with
// generic fetch: the GLSL then does not depend on the fetch shader's formats.
std::string translate(bool vertex, const Bytes& program, uint64_t programHash, const Input& in,
                      uint32_t* ringParameters) {
    static std::vector<uint32_t> regs(0x10000);
    std::fill(regs.begin(), regs.end(), 0);
    std::copy(in.context.begin(), in.context.end(), regs.begin() + precord::kContextBase);
    const uint32_t textures = vertex ? Latte::REGADDR::SQ_TEX_RESOURCE_WORD0_N_VS : Latte::REGADDR::SQ_TEX_RESOURCE_WORD0_N_PS;
    std::copy(in.textures.begin(), in.textures.end(), regs.begin() + textures);
    regs[Latte::REGADDR::VGT_PRIMITIVE_TYPE] = in.primitive;
    std::vector<LatteParsedFetchShaderAttribute> attributes;
    LatteFetchShader fetch;
    for (uint32_t i = 0; vertex && i < 32; i++) {
        const uint32_t semantic = regs[mmSQ_VTX_SEMANTIC_0 + i];
        if (semantic >= 0xFF) continue;
        LatteParsedFetchShaderAttribute a{};
        a.semanticId = semantic;
        a.format = Latte::E_HWFMT(0x23);  // four floats; any supported format gives the same GLSL
        a.nfa = 2;
        a.offset = uint32_t(attributes.size() * 16);
        a.fetchType = LatteConst::VertexFetchType2::VERTEX_DATA;
        for (int k = 0; k < 4; k++) a.ds[k] = uint8_t(k);
        attributes.push_back(a);
    }
    if (!attributes.empty()) {
        LatteParsedFetchShaderBufferGroup group{};
        group.attribCount = sint8(attributes.size());
        group.attrib = attributes.data();
        fetch.bufferGroups.push_back(group);
    }
    LatteShader_UpdatePSInputs(regs.data());
    LatteDecompilerOptions options;
    options.strictMul = true;
    options.genericFetch = vertex;
    options.useTFViaSSBO = vertex && regs[mmVGT_STRMOUT_EN];
    options.usesGeometryShader = vertex && regs[Latte::REGADDR::VGT_GS_MODE] & 3;
    uint8_t* code = const_cast<uint8_t*>(program.data());
    const uint32_t size = uint32_t(program.size());
    if (!vertex) options.areaSampledTextures = gfx::area_sample::units_for_pixel_shader(code, size);
    const uint64_t base = programHash ^ (vertex ? 0x1111 : 0x2222);
    LatteDecompilerOutput_t output{};
    if (vertex) LatteDecompiler_DecompileVertexShader(base, regs.data(), code, size, &fetch, options, &output);
    else LatteDecompiler_DecompilePixelShader(base, regs.data(), code, size, options, &output);
    if (!output.shader || output.shader->hasError || !output.shader->strBuf_shaderSource) return {};
    std::string glsl = output.shader->strBuf_shaderSource->c_str();
    if (ringParameters) *ringParameters = output.shader->ringParameterCount;
    delete output.shader->strBuf_shaderSource;
    delete output.shader;
    if (options.areaSampledTextures) gfx::area_sample::rewrite(glsl, options.areaSampledTextures, false);
    if (vertex && !options.usesGeometryShader) {
        const size_t main = glsl.find("void main(");
        if (main != std::string::npos) glsl.insert(main, "invariant gl_Position;\n");
    }
    return glsl;
}

// as translate_geometry() of gfx/vulkan/shaders.cpp
std::string translate_geometry(const Bytes& program, uint64_t programHash, const Bytes& copy, const Input& in,
                               uint32_t ringParameters) {
    std::vector<uint32_t> regs(0x10000);
    std::copy(in.context.begin(), in.context.end(), regs.begin() + precord::kContextBase);
    std::copy(in.textures.begin(), in.textures.end(), regs.begin() + Latte::REGADDR::SQ_TEX_RESOURCE_WORD0_N_GS);
    regs[Latte::REGADDR::VGT_PRIMITIVE_TYPE] = in.primitive;
    LatteShader_UpdatePSInputs(regs.data());
    LatteDecompilerOptions options;
    options.usesGeometryShader = true;
    options.strictMul = true;
    LatteDecompilerOutput_t output{};
    LatteDecompiler_DecompileGeometryShader(programHash ^ 0x3333, regs.data(), const_cast<uint8_t*>(program.data()),
        uint32_t(program.size()), const_cast<uint8_t*>(copy.data()), uint32_t(copy.size()), ringParameters, options, &output);
    std::string glsl;
    if (output.shader && !output.shader->hasError && output.shader->strBuf_shaderSource)
        glsl = output.shader->strBuf_shaderSource->c_str();
    if (output.shader) delete output.shader->strBuf_shaderSource;
    delete output.shader;
    if (const size_t main = glsl.find("void main("); main != std::string::npos)
        glsl.insert(main, "invariant gl_Position;\n");
    return glsl;
}

// The guesses: triangles, full viewport transform, GL clip space, no point sprites, 2D where no
// sampler type says otherwise, and for pixel shaders the three alpha tests seen so far.
constexpr uint32_t kAlphaTests[] = {0, 8 | 4, 8 | 6};

Input prepared_input(const Stage& own, const Stage* pixel, bool vertex, uint32_t alpha) {
    Input in;
    for (uint32_t i = 0; i < 32; i++) in.context[mmSQ_VTX_SEMANTIC_0 - 0xA000 + i] = 0xFF;
    for (uint32_t i = 0; i < 10; i++) in.context[mmSPI_VS_OUT_ID_0 - 0xA000 + i] = 0xFFFFFFFFu;
    auto put = [&](const Regs& regs) {
        for (const auto& [r, v] : regs)
            if (r < precord::kContextWords) in.context[r] = v;
    };
    if (vertex && pixel) put(pixel->regs);
    put(own.regs);
    in.context[Latte::REGADDR::PA_CL_VTE_CNTL - 0xA000] = 0x43F;
    in.context[Latte::REGADDR::SX_ALPHA_TEST_CONTROL - 0xA000] = alpha;
    for (uint32_t u = 0; u < 18; u++) {
        const auto d = own.dims.find(u);
        in.textures[u * 7] = d == own.dims.end() ? 1 : d->second;
    }
    return in;
}

// Triangles, as every shape of the game with one of these programs
Input geometry_input(const Geometry& geometry) {
    Stage all;
    for (const Stage* stage : {geometry.ps, geometry.vs, &geometry.gs})
        if (stage)
            for (const auto& [r, v] : stage->regs) all.regs[r] = v;
    all.regs.try_emplace(Latte::REGADDR::VGT_GS_MODE - 0xA000, 3);
    Input in = prepared_input(all, nullptr, true, 0);
    return in;
}

uint64_t text_hash(const std::string& s) { return hash_bytes(s.data(), s.size()); }

Prepared prepare(const Content& content) {
    Prepared out;
    std::map<std::pair<const Stage*, std::string>, uint64_t> vertexDone;
    std::map<const Stage*, std::vector<uint64_t>> pixelDone;
    auto run = [&](const Stage& stage, bool vertex, const Input& in) -> uint64_t {
        const std::string glsl = translate(vertex, content.programs[vertex].at(stage.program), stage.program, in);
        if (glsl.empty()) {
            out.failed++;
            return 0;
        }
        auto& candidates = out.inputs[vertex][stage.program];
        if (candidates.size() < 64) candidates.push_back(in);
        out.shaders[vertex].insert(text_hash(glsl));
        return text_hash(glsl);
    };
    for (const auto& [vs, ps] : content.pairs) {
        out.programPairs.insert({vs->program, ps ? ps->program : 0});
        // what of the pixel shader a vertex translation reads
        std::string linkage;
        if (ps)
            for (const auto& [r, v] : ps->regs) linkage += std::to_string(r) + ':' + std::to_string(v) + ' ';
        auto [v, newVertex] = vertexDone.try_emplace({vs, linkage}, 0);
        if (newVertex) v->second = run(*vs, true, prepared_input(*vs, ps, true, 0));
        if (!v->second) continue;
        if (!ps) {
            out.pairs.insert({v->second, 0});
            if (vs->listed) out.listed.insert({v->second, 0});
            continue;
        }
        auto [p, newPixel] = pixelDone.try_emplace(ps);
        if (newPixel)
            for (uint32_t alpha : kAlphaTests)
                if (uint64_t h = run(*ps, false, prepared_input(*ps, nullptr, false, alpha))) p->second.push_back(h);
        const auto mask = ps->regs.find(mmCB_SHADER_MASK - 0xA000);
        for (uint64_t h : p->second) {
            out.pairs.insert({v->second, h});
            if (vs->listed) out.listed.insert({v->second, h});
            out.outputs[{v->second, h}] = mask == ps->regs.end() ? 0 : mask->second;
        }
    }
    return out;
}

// Latte blend factor -> VkBlendFactor and combine function -> VkBlendOp, as draw.cpp blend()/blendop()
constexpr uint32_t kVkFactor[] = {0, 1, 2, 3, 6, 7, 8, 9, 4, 5, 14, 6, 7, 10, 11, 15, 16, 17, 18, 12, 13};
constexpr uint32_t kVkOp[] = {0, 1, 3, 4, 2};

uint32_t blend_factors(uint32_t control) {
    auto factor = [](uint32_t v) { return v < std::size(kVkFactor) ? kVkFactor[v] : 0; };
    auto op = [](uint32_t v) { return v < std::size(kVkOp) ? kVkOp[v] : 0; };
    const uint32_t color = factor(control & 31) | factor(control >> 8 & 31) << 5 | op(control >> 5 & 7) << 10;
    const uint32_t alpha = control & (1u << 29)
        ? factor(control >> 16 & 31) | factor(control >> 24 & 31) << 5 | op(control >> 21 & 7) << 10
        : color;
    return color | alpha << 15;
}

namespace {
// a control that asks for these factors
uint32_t control_for(uint32_t factors) {
    auto factor = [](uint32_t v) {
        return uint32_t(std::find(std::begin(kVkFactor), std::end(kVkFactor), v) - std::begin(kVkFactor));
    };
    auto op = [](uint32_t v) { return uint32_t(std::find(std::begin(kVkOp), std::end(kVkOp), v) - std::begin(kVkOp)); };
    auto part = [&](uint32_t f) { return factor(f & 31) | op(f >> 10 & 31) << 5 | factor(f >> 5 & 31) << 8; };
    const uint32_t color = factors & 0x7FFF, alpha = factors >> 15;
    return color == alpha ? part(color) : part(color) | part(alpha) << 16 | 1u << 29;
}
}  // namespace

DriverState driver_state(const precord::PipelineRecord& r) {
    DriverState s;
    s.depthTest = r.depthTest;
    s.logic = r.logicOpEnable ? r.logicOp + 1 : 0;
    s.count = r.colorCount;
    for (uint32_t i = 0; i < r.colorCount; i++)
        if (r.format[i]) {
            s.defined |= 1u << i;
            s.mask |= r.writeMask[i] << (4 * i);
            s.blend |= r.blendEnable[i] << i;
            if (r.blendEnable[i] && !s.control) s.control = control_for(r.blendFactors[i]);
        }
    return s;
}

// guessed from the pixel shader's outputs
std::vector<DriverState> guesses(uint32_t shaderMask, int level) {
    DriverState color;
    color.depthTest = 1;
    for (uint32_t i = 0; i < 8; i++)
        if (shaderMask >> (4 * i) & 15) {
            color.count = i + 1;
            color.defined |= 1u << i;
            color.mask |= 15u << (4 * i);
        }
    DriverState none;
    none.depthTest = 1;
    std::vector<DriverState> out{color};
    if (level > 0)
        for (uint32_t blend : {0u, 1u})
            for (uint32_t depth : {0u, 1u}) {
                DriverState s = color;
                s.blend = blend ? color.defined : 0;
                s.control = blend ? kBlendOver : 0;
                s.depthTest = depth;
                if (!(s == color)) out.push_back(s);
            }
    if (level > 1 && color.count) out.push_back(none);
    return out;
}

} // namespace gfxvk::prep
