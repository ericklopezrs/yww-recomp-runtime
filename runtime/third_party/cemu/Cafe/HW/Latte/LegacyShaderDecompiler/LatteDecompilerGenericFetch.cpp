#include "Cafe/HW/Latte/Core/LatteConst.h"
#include "Cafe/HW/Latte/Core/Latte.h"
#include "Cafe/HW/Latte/Core/FetchShader.h"
#include "Cafe/HW/Latte/LegacyShaderDecompiler/LatteDecompiler.h"
#include "Cafe/HW/Latte/LegacyShaderDecompiler/LatteDecompilerInternal.h"
#include "Cafe/HW/Latte/LegacyShaderDecompiler/LatteDecompilerGenericFetch.h"
#include "util/helpers/StringBuf.h"
#include <string>

void LatteDecompiler_emitAttributeDecodeGLSL(LatteDecompilerShader* shaderContext, StringBuf* src, LatteParsedFetchShaderAttribute* attrib);

#define _CRLF "\r\n"

namespace ww_fetch {
namespace {

using F = Latte::E_HWFMT;
using E = LatteConst::VertexFetchEndianMode;

// One entry per mode. The GLSL of a mode is what LatteDecompiler_emitAttributeDecodeGLSL() writes
// for this attribute, so the generic and the specialized decoder run the same statements.
struct Mode {
	E endian;
	F format;
	uint8 nfa, isSigned;
};
constexpr Mode kModes[] = {
	{E::SWAP_U32, F::HWFMT_32_32_32_FLOAT, 2, 0},        // 1
	{E::SWAP_U32, F::HWFMT_2_10_10_10, 0, 1},            // 2
	{E::SWAP_U16, F::HWFMT_16_16, 0, 0},                 // 3
	{E::SWAP_NONE, F::HWFMT_8_8_8_8, 0, 0},              // 4
	{E::SWAP_NONE, F::HWFMT_8_8_8_8, 0, 1},              // 5
	{E::SWAP_U16, F::HWFMT_16_16_16_16_FLOAT, 2, 0},     // 6
	{E::SWAP_U16, F::HWFMT_16_16_FLOAT, 2, 0},           // 7
	{E::SWAP_U32, F::HWFMT_32_32_32_32_FLOAT, 2, 0},     // 8
	{E::SWAP_NONE, F::HWFMT_8_8, 0, 0},                  // 9
	{E::SWAP_NONE, F::HWFMT_32_32_32_FLOAT, 2, 0},       // 10
	{E::SWAP_U16, F::HWFMT_16_16, 0, 1},                 // 11
	{E::SWAP_U32, F::HWFMT_32_32_FLOAT, 2, 0},           // 12
	{E::SWAP_NONE, F::HWFMT_8, 1, 0},                    // 13
	{E::SWAP_NONE, F::HWFMT_8_8_8_8, 1, 0},              // 14
	{E::SWAP_NONE, F::HWFMT_8_8, 1, 0},                  // 15
	{E::SWAP_NONE, F::HWFMT_32_32_32_32_FLOAT, 2, 0},    // 16
	{E::SWAP_NONE, F::HWFMT_8_8, 0, 1},                  // 17
};
constexpr uint32_t kModeCount = sizeof(kModes) / sizeof(kModes[0]);
static_assert(kZero == kModeCount + 1);

// The attribute that the specialized emitter would import last for this semantic id.
const LatteParsedFetchShaderAttribute* find(const LatteFetchShader& fetch, uint8_t semantic)
{
	const LatteParsedFetchShaderAttribute* found = nullptr;
	for (const auto* groups : {&fetch.bufferGroups, &fetch.bufferGroupsInvalid})
		for (const auto& group : *groups)
			for (sint32 i = 0; i < group.attribCount; i++)
				if (group.attrib[i].semanticId == semantic)
					found = group.attrib + i;
	return found;
}

std::string decode_text(const Mode& m)
{
	LatteParsedFetchShaderAttribute attribute{};
	attribute.endianSwap = m.endian;
	attribute.format = m.format;
	attribute.nfa = m.nfa;
	attribute.isSigned = m.isSigned;
	StringBuf buffer(8192);
	LatteDecompiler_emitAttributeDecodeGLSL(nullptr, &buffer, &attribute);
	std::string text = buffer.c_str();
	const std::string input = "attrDataSem0";
	for (size_t at; (at = text.find(input)) != std::string::npos;)
		text.replace(at, input.size(), "wwAttr");
	return text;
}

}  // namespace

uint32_t mode(const LatteParsedFetchShaderAttribute& a)
{
	if (a.attributeBufferIndex >= Latte::GPU_LIMITS::NUM_VERTEX_BUFFERS)
		return kZero;
	const F f = a.format;
	for (uint32_t i = 0; i < kModeCount; i++)
	{
		const Mode& m = kModes[i];
		if (m.endian != a.endianSwap)
			continue;
		// formats that the emitter decodes with the same statements
		if (m.nfa == 2)
		{
			// float data (nfa 2): the sign bit does not matter
			if (f == m.format && a.nfa == 2)
				return i + 1;
			// big-endian 32-bit unsigned integers read the same words
			if (m.endian == E::SWAP_U32 && a.nfa == 1 && !a.isSigned &&
				((m.format == F::HWFMT_32_32_32_FLOAT && f == F::HWFMT_32_32_32) ||
				 (m.format == F::HWFMT_32_32_32_32_FLOAT && f == F::HWFMT_32_32_32_32) ||
				 (m.format == F::HWFMT_32_32_FLOAT && f == F::HWFMT_32_32)))
				return i + 1;
		}
		else if (f == m.format && a.nfa == m.nfa && a.isSigned == m.isSigned)
			return i + 1;
	}
	return 0;
}

bool supported(const LatteFetchShader& fetch)
{
	for (const auto* groups : {&fetch.bufferGroups, &fetch.bufferGroupsInvalid})
		for (const auto& group : *groups)
			for (sint32 i = 0; i < group.attribCount; i++)
				if (group.attrib[i].semanticId != 0xFF && !mode(group.attrib[i]))
					return false;
	return true;
}

uint32_t word(const LatteFetchShader& fetch, uint8_t semantic)
{
	const auto* a = find(fetch, semantic);
	if (!a)
		return kAbsent;
	uint32_t result = mode(*a);
	for (uint32_t channel = 0; channel < 4; channel++)
	{
		uint32_t selector = a->ds[channel];
		if (selector >= 6)
			selector = 4;
		else if (selector == 5 && a->nfa == 1)
			selector = 6;
		result |= selector << (8 + 4 * channel);
	}
	return result;
}

void emit_declarations(LatteDecompilerShaderContext* context)
{
	const auto& mapping = context->output->resourceMappingVK;
	if (!mapping.genericFetchCount)
		return;
	StringBuf* src = context->shaderSource;
	src->addFmt("layout(push_constant) uniform wwFetchBlock {{ uint wwFetch[{}]; }};" _CRLF, (uint32)mapping.genericFetchCount);
	src->add("uvec4 wwFetchDecode(uvec4 wwAttr, uint wwMode)" _CRLF "{" _CRLF "uvec4 attrDecoder = uvec4(0u);" _CRLF "switch (wwMode) {" _CRLF);
	for (uint32_t i = 0; i < kModeCount; i++)
	{
		src->addFmt("case {}u: {{" _CRLF, i + 1);
		const std::string text = decode_text(kModes[i]);
		src->add(text.c_str());
		src->add("break; }" _CRLF);
	}
	src->add("}" _CRLF "return attrDecoder;" _CRLF "}" _CRLF);
	src->add("int wwFetchSelect(uvec4 v, uint s)" _CRLF "{" _CRLF
		"if (s < 4u) return int(v[s]);" _CRLF
		"if (s == 4u) return 0;" _CRLF
		"return s == 5u ? 0x3f800000 : 1;" _CRLF "}" _CRLF);
}

void emit_imports(LatteDecompilerShaderContext* context)
{
	const auto& mapping = context->output->resourceMappingVK;
	const uint32_t count = mapping.genericFetchCount;
	if (!count)
		return;
	StringBuf* src = context->shaderSource;
	src->addFmt("uvec4 wwRaw[{}];" _CRLF "uvec4 wwDec[{}];" _CRLF, count, count);
	for (uint32_t k = 0; k < count; k++)
		src->addFmt("wwRaw[{}] = attrDataSem{};" _CRLF, k, (uint32)mapping.genericFetchSemantic[k]);
	// a loop, so the decoder is compiled once and not once per attribute
	src->addFmt("[[dont_unroll]] for (int wwI = 0; wwI < {}; wwI++) wwDec[wwI] = wwFetchDecode(wwRaw[wwI], wwFetch[wwI] & 255u);" _CRLF, count);
}

}  // namespace ww_fetch
