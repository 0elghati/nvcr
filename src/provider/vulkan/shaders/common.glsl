// How tensors lie in memory. Rows of a picture are filled up to a multiple of 4 positions; 4 neighbours are a place, and a
// texel holds a place of 4 neighbouring channels of bytes (a word per position), of 8 channels of the lower bits of wide
// numbers, or of one channel of int32 numbers. 64 places lie side by side, then come their next channels: the threads of a
// group then read whole cache lines.
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_spirv_intrinsics : require

int texel(int place, int c, int count) { return ((place >> 6) * count + c) * 64 + (place & 63); }

const int NUMBERS = 0, WIDE = 1, BYTES = 2;  // the forms of a tensor
// What a run reports to the host.
const uint OUT_OF_RANGE = 1u, CHECK_FAILED = 2u, LIST_FULL = 4u;

// OpSDotAccSat of packed bytes. The sums of a layer are far from the ends of 32 bits.
spirv_instruction(extensions = ["SPV_KHR_integer_dot_product"], capabilities = [6019, 6018], id = 4453)
int dot_bytes(uint a, uint b, int sum, spirv_literal int packed_4x8);
#define DOT4(a, b, sum) dot_bytes(a, b, sum, 0)
