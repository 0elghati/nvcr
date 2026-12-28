// Bindings and tensor access of the shaders that are not tuned for one form of tensor. x: places, in groups of 64; y: what
// the shader makes at once of the channels.
#include "common.glsl"
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 0) buffer Report { uint report; };
layout(std430, set = 0, binding = 1) readonly buffer A { uint a[]; };
layout(std430, set = 0, binding = 2) readonly buffer AL { uint a_lower[]; };
layout(std430, set = 0, binding = 3) readonly buffer B { uint b[]; };
layout(std430, set = 0, binding = 4) readonly buffer BL { uint b_lower[]; };
layout(std430, set = 0, binding = 5) buffer Y { uint y[]; };
layout(std430, set = 0, binding = 6) buffer YL { uint y_lower[]; };
layout(std430, set = 0, binding = 7) readonly buffer C { uint c[]; };
layout(std430, set = 0, binding = 8) readonly buffer CL { uint c_lower[]; };
layout(std430, set = 0, binding = 10) readonly buffer Table { uint table[]; };
layout(std430, set = 0, binding = 11) readonly buffer Weights { uvec4 weights[]; };

// Where a channel of a tensor lies: the tensor is `view.y` channels of memory from channel `view.x` on.
int word_of(int form, ivec2 view, int channel, int place, int i) {
    return form == NUMBERS ? texel(place, view.x + channel, view.y) * 4 + i : texel(place, (view.x + channel) >> 2, view.y >> 2) * 4 + i;
}
int lower_of(ivec2 view, int channel, int place, int i) { return texel(place, (view.x + channel) >> 3, view.y >> 3) * 4 + i; }
int byte_in(uint word, int channel) { return bitfieldExtract(int(word), (channel & 3) * 8, 8); }
int nibble_in(uint word, int channel) { return int(bitfieldExtract(word, (channel & 7) * 4, 4)); }
int value_of(int form, uint word, uint lower, int channel) {
    return form == NUMBERS ? int(word) : form == BYTES ? byte_in(word, channel) : byte_in(word, channel) * 16 + nibble_in(lower, channel);
}
int read_a(int form, ivec2 view, int channel, int place, int i) {
    return value_of(form, a[word_of(form, view, channel, place, i)], form == WIDE ? a_lower[lower_of(view, channel, place, i)] : 0u, channel);
}
// How many channels a thread makes, so that no other one writes into the same word.
int channels_at_once(int form) { return form == NUMBERS ? 1 : form == BYTES ? 4 : 8; }
bool fits(int form, int v) { return form == NUMBERS || (form == BYTES ? v >= -128 && v <= 127 : v >= -2032 && v <= 2047); }

// The results of a thread, 4 positions of up to 8 channels.
uint made[2][4], made_lower[4];
void clear() { made = uint[2][4](uint[4](0u, 0u, 0u, 0u), uint[4](0u, 0u, 0u, 0u)); made_lower = uint[4](0u, 0u, 0u, 0u); }
void make(int form, int channel, int i, int v) {  // channel: of the thread's
    if (form == NUMBERS) { made[0][i] = uint(v); return; }
    made[channel >> 2][i] |= (uint(form == WIDE ? v >> 4 : v) & 255u) << (channel & 3) * 8;
    if (form == WIDE) made_lower[i] |= (uint(v) & 15u) << channel * 4;
}
void write(int form, ivec2 view, int first, int channels, int place) {  // whole words, but none without a channel of the tensor
    const int at_once = channels_at_once(form);
    for (int i = 0; i < 4; ++i) {
        y[word_of(form, view, first, place, i)] = made[0][i];
        if (form != WIDE) continue;
        if (first + 4 < channels) y[word_of(form, view, first + 4, place, i)] = made[1][i];
        y_lower[lower_of(view, first, place, i)] = made_lower[i];
    }
}
