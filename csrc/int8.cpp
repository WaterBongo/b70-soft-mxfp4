#include <sycl/sycl.hpp>
#include <cstdint>

namespace {
using coord = int __attribute__((ext_vector_type(2)));
using short8 = short __attribute__((ext_vector_type(8)));
using ushort8 = unsigned short __attribute__((ext_vector_type(8)));
using words4 = unsigned __attribute__((ext_vector_type(4)));
using bytes32 = signed char __attribute__((ext_vector_type(32)));
using int8v = int __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
}

// The same Xe2 subgroup interfaces used by sycl-tla's legacy MMA and copy atoms.
SYCL_EXTERNAL int8v intel_sub_group_i8_i8_matrix_mad_k32(short8, int8v, int8v);
SYCL_EXTERNAL extern "C" ushort8 __builtin_IB_subgroup_block_read_flat_u8_m8k32v1(
    intptr_t, int, int, int, coord);

namespace {
inline int8v expand(words4 raw) {
    bytes32 bytes;
    // Eight magnitudes packed as nibbles, indexed by the unsigned E2M1 code.
    // The largest possible signed partial is 32 * 12 * 128 = 49152.
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const unsigned code = raw[i / 8] >> ((i % 8) / 2 * 4 + (i % 2) * 16);
        const int magnitude = (0xc8643210u >> (4 * (code & 7u))) & 15u;
        bytes[i] = (code & 8u) ? -magnitude : magnitude;
    }
    return sycl::bit_cast<int8v>(bytes);
}

inline float half_scale(unsigned e) {
    // Fold 0.5 into the exponent. Codes 0 and 1 produce FP32 subnormals.
    unsigned bits = (e - 1u) << 23;
    if (e < 2) bits = 0x00200000u << e;
    if (e == 255) bits = 0x7fc00000u;
    return sycl::bit_cast<float>(bits);
}
}

void int8(sycl::queue& q, const void* a, const uint8_t* w, const uint8_t* s,
          void* out, int m, int n, int k, int) {
    constexpr int rows = 32;
    const int groups = k / 32, cols = n / 16;
    const size_t tiles = size_t((m + rows - 1) / rows) * cols;
    auto weights = reinterpret_cast<const words4*>(w);
    auto dst = static_cast<float*>(out);
    q.parallel_for(sycl::nd_range<1>(tiles * 16, 16),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        int tile = it.get_group_linear_id();
        int lane = it.get_local_linear_id();
        int r = (tile / cols) * rows, c = tile % cols;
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
