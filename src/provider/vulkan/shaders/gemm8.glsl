// What gemm8_quick.comp and gemm8_fix.comp share. G rows are summed after their activation; RES residuals are added to
// wide results (RES < 0: activated bytes). BR neighbouring rows at one position are a batch.
#include "common.glsl"
#define ACTIVE (RES < 0)
#if G == 4
const int BR = 16;
#else
const int BR = 8;
#endif
const int R = 16;            // rows of a block: they share an output scale and a texel column of weights
const int ENTRY = 1 + BR / 4;

layout(push_constant) uniform Push {
    int slot;        // of this layer in the headers
    int places;
    int steps;       // inputs / 4
    int per;         // blocks of rows in a window of weights
    int x_first, x_count;    // channels / 4 of the memory a tensor lies in: its first one, and all
    int y_first, y_count;
    int a_first, a_count;    // residuals
    int b_first, b_count;
    int ratios_b;    // where the second residual's ratios start
    int capacity;    // of the list
    int zero;        // 0, which a compiler cannot know
    uint slope;
} push;

layout(std430, set = 0, binding = 0) buffer Report { uint report; };
layout(std430, set = 0, binding = 1) readonly buffer A { uvec4 a_upper[]; };
layout(std430, set = 0, binding = 2) readonly buffer AL { uvec4 a_lower[]; };
layout(std430, set = 0, binding = 3) readonly buffer B { uvec4 b_upper[]; };
layout(std430, set = 0, binding = 4) readonly buffer BL { uvec4 b_lower[]; };
struct Header { uint groups, one1, one2, count; };  // starts with what an indirect dispatch reads
layout(std430, set = 0, binding = 7) buffer Headers { Header headers[]; };
// Of each batch with a result that is too close to a border: its first row, place, position and a bit per result, then its sums.
layout(std430, set = 0, binding = 8) buffer List { ivec4 list[]; };
layout(std140, set = 1, binding = 2) uniform Starts { ivec4 starts[1024]; };
