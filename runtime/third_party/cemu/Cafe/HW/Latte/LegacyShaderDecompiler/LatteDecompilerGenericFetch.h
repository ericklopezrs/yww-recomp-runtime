// WWHD: vertex fetch that does not depend on the fetch shader's formats (WWHD_VK_GENERIC_FETCH).
// The vertex shader declares every attribute its semantic table can import and reads how to decode
// each one from a push constant word, so fetch shaders that differ only in formats, selectors or in
// which attributes they provide give the same GLSL and the driver compiles it once.
#pragma once
#include <cstdint>

struct LatteDecompilerShaderContext;
struct LatteParsedFetchShaderAttribute;
struct LatteFetchShader;
class StringBuf;

namespace ww_fetch {

constexpr uint32_t kMaxSlots = 32;  // SQ_VTX_SEMANTIC_0..31; 128 bytes of push constants
constexpr uint32_t kAbsent = 0;     // the fetch shader does not provide the attribute: register stays 0
constexpr uint32_t kZero = 18;      // attribute of an invalid buffer: decodes as 0

// Decode mode of an attribute (1..17), or 0 if the generic decoder does not cover its format.
uint32_t mode(const LatteParsedFetchShaderAttribute& attribute);
bool supported(const LatteFetchShader& fetch);
// Push constant word of the attribute with this semantic id: mode | selector << (8 + 4 * channel).
// Selectors: 0..3 component, 4 zero, 5 float one, 6 integer one.
uint32_t word(const LatteFetchShader& fetch, uint8_t semantic);

// GLSL, called by the emitter when options->genericFetch is set.
void emit_declarations(LatteDecompilerShaderContext* context);  // before main()
void emit_imports(LatteDecompilerShaderContext* context);       // inside main()

}  // namespace ww_fetch
