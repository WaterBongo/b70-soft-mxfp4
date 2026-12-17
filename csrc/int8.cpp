#include <sycl/sycl.hpp>
#include <cstdint>

namespace {
using coord = int __attribute__((ext_vector_type(2)));
using short8 = short __attribute__((ext_vector_type(8)));
using ushort8 = unsigned short __attribute__((ext_vector_type(8)));
using words4 = unsigned __attribute__((ext_vector_type(4)));
using bytes4 = unsigned char __attribute__((ext_vector_type(4)));
using int8v = int __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
}

// The same Xe2 subgroup interfaces used by sycl-tla's legacy MMA and copy atoms.
SYCL_EXTERNAL int8v intel_sub_group_i8_i8_matrix_mad_k32(short8, int8v, int8v);
SYCL_EXTERNAL extern "C" ushort8 __builtin_IB_subgroup_block_read_flat_u8_m8k32v1(
    intptr_t, int, int, int, coord);

namespace {
inline int8v expand(words4 raw) {
    // Compute four doubled E2M1 values at once in independent byte fields.
    // No arithmetic operation carries into the adjacent byte. For magnitude
    // codes 4..7 add 0,1,2,3 and an additional 2 for code 7.
    int8v b;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned word = raw[i / 2] >> (8 * (i % 2));
        unsigned x = (word & 0x000f000fu) | ((word << 4) & 0x0f000f00u);
        unsigned mag = x & 0x07070707u;
        unsigned hi = (mag >> 2) & 0x01010101u;
        unsigned seven = (mag + 0x01010101u) & 0x08080808u;
        unsigned twice = mag + ((hi * 3u) & mag) + (seven >> 2);
        // The 7-bit xor followed by +1 and a sign flip maps -0 to 0.
        unsigned sign = (x >> 3) & 0x01010101u;
        unsigned y = ((twice ^ (sign * 127u)) + sign) ^ (sign << 7);
        auto z = sycl::bit_cast<bytes4>(y);
        b[i] = sycl::bit_cast<int>(__builtin_shufflevector(z, z, 0, 2, 1, 3));
    }
    return b;
}

inline float half_scale(unsigned e) {
    // Fold 0.5 into the exponent. Codes 0 and 1 produce FP32 subnormals.
    unsigned bits = (e - 1u) << 23;
    if (e < 2) bits = 0x00200000u << e;
    if (e == 255) bits = 0x7fc00000u;
    return sycl::bit_cast<float>(bits);
}
}

template<int rows>
void launch(sycl::queue& q, const void* a, const uint8_t* w, const uint8_t* s,
          void* out, int m, int n, int k, int) {
    const int groups = k / 32, cols = n / 16;
    const size_t tiles = size_t((m + rows - 1) / rows) * cols;
    auto weights = reinterpret_cast<const words4*>(w);
    auto dst = static_cast<float*>(out);
    q.parallel_for(sycl::nd_range<1>(tiles * 16, 16),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        int tile = it.get_group_linear_id();
        int lane = it.get_local_linear_id();
        // Adjacent subgroups reuse a weight panel while its cache lines are hot.
        int height = (m + rows - 1) / rows;
        int band = (tile / (cols * 8)) * 8;
        int h = sycl::min(8, height - band);
        int within = tile - band * cols;
        int r = (band + within % h) * rows, c = within / h;
        float8 acc[rows / 8] = {};
        for (int t = 0; t < groups; ++t) {
            int idx = (c * groups + t) * 16 + lane;
            int8v b = expand(weights[idx]);
            float factor = half_scale(s[idx]);
#pragma unroll
            for (int i = 0; i < rows / 8; ++i) {
                auto block = __builtin_IB_subgroup_block_read_flat_u8_m8k32v1(
                    reinterpret_cast<intptr_t>(a), k - 1, m - 1, k - 1,
                    coord{t * 32, r + 8 * i});
                auto dot = intel_sub_group_i8_i8_matrix_mad_k32(
                    sycl::bit_cast<short8>(block), b, int8v{});
                acc[i] += __builtin_convertvector(dot, float8) * factor;
            }
        }
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            if (r + i < m) dst[(r + i) * n + c * 16 + lane] = acc[i / 8][i % 8];
        }
    });
}

void int8(sycl::queue& q, const void* a, const uint8_t* w, const uint8_t* s,
          void* out, int m, int n, int k, int dtype) {
    if (m <= 64) launch<16>(q, a, w, s, out, m, n, k, dtype);
    else launch<64>(q, a, w, s, out, m, n, k, dtype);
}
