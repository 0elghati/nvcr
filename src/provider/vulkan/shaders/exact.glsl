// The binary32 steps of nvcr.fx.v2 (docs/spec/numerics-fx-v2.md, Section 3) in integers, on the bits of the numbers.
// Vulkan leaves the rounding of a GPU's own arithmetic open, and drivers fuse and reorder it.
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

const uint SIGN = 0x80000000u, ONE = 0x3F800000u;
const uint WHOLE = 0x4B400000u;  // 1.5 2^23, around which binary32 counts in ones

uint64_t shift_jam(uint64_t v, int n) {  // keeps whether anything was cut off
    if (n <= 0) return v;
    if (n > 63) return v != 0ul ? 1ul : 0ul;
    return v >> n | ((v & ((1ul << n) - 1ul)) != 0ul ? 1ul : 0ul);
}
// m 2^e, rounded once to nearest, ties to even. Subnormal results are kept; none of the profile's is too large.
uint rounded(uint sign, uint64_t m, int e) {
    if (m == 0ul) return 0u;
    const uint high = uint(m >> 32);
    const int first = high != 0u ? findMSB(high) + 32 : findMSB(uint(m));
    const int biased = e + first + 127, cut = biased > 0 ? first - 23 : -149 - e;
    uint kept;
    if (cut <= 0) kept = uint(m << -cut);
    else if (cut > 63) kept = 0u;
    else {
        const uint64_t rest = m & ((1ul << cut) - 1ul), tie = 1ul << (cut - 1);
        kept = uint(m >> cut);
        if (rest > tie || (rest == tie && (kept & 1u) != 0u)) ++kept;
    }
    return sign | ((biased > 0 ? uint(biased - 1) << 23 : 0u) + kept);
}
uint significand(uint v) { return (v & 0x7FFFFFu) | ((v & 0x7F800000u) != 0u ? 0x800000u : 0u); }
int exponent(uint v) { return max(int(v >> 23 & 255u), 1); }
// a b + c
uint fuse(uint a, uint b, uint c) {
    uint high, low;
    umulExtended(significand(a), significand(b), high, low);
    uint64_t p = (uint64_t(high) << 32 | uint64_t(low)) << 14, q = uint64_t(significand(c)) << 38;
    if (p == 0ul) return c;
    const int ep = exponent(a) + exponent(b) - 314, eq = exponent(c) - 188, e = q == 0ul ? ep : max(ep, eq);
    p = shift_jam(p, e - ep);
    q = q == 0ul ? 0ul : shift_jam(q, e - eq);
    const uint sign = (a ^ b) & SIGN;
    if (((sign ^ c) & SIGN) == 0u) return rounded(sign, p + q, e);
    return p >= q ? rounded(sign, p - q, e) : rounded(sign ^ SIGN, q - p, e);
}
uint number(int v) { return WHOLE + uint(v); }
uint to_float(int v) { return rounded(v < 0 ? SIGN : 0u, uint64_t(v < 0 ? 0u - uint(v) : uint(v)), 0); }
uint unit(uint v) { return (v & SIGN) != 0u ? 0u : min(v, ONE); }
int to_byte(uint v) { return int(fuse(unit(v), 0x437F0000u, WHOLE - 128u) - WHOLE); }                 // 255
int to_wide(uint v) { return int(fuse(unit(v), 0x477EFF00u, WHOLE - 32512u) - WHOLE) >> 4; }          // 65279
int to_int(uint v) {  // the nearest integer within 2^30, ties to even
    const uint size = min(v & ~SIGN, 0x4E800000u);
    const int cut = 150 - exponent(size);
    uint m = significand(size);
    if (cut <= 0) m <<= -cut;
    else if (cut > 25) m = 0u;
    else {
        const uint rest = m & ((1u << cut) - 1u), tie = 1u << (cut - 1);
        m >>= cut;
        if (rest > tie || (rest == tie && (m & 1u) != 0u)) ++m;
    }
    return (v & SIGN) != 0u ? -int(m) : int(m);
}
// The activation of a row's result.
uint activated(uint v, uint slope) {
    const uint a = v & ~SIGN;
    uint t = unit(fuse(a, slope, ONE));
    t = fuse(t, t, 0u);
    return fuse(a, fuse(t ^ SIGN, t, ONE), v);
}
