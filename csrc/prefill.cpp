#include <sycl/sycl.hpp>
#include <cstdint>

namespace {
using coord = int __attribute__((ext_vector_type(2)));
using i16x8 = short __attribute__((ext_vector_type(8)));
using i32x8 = int __attribute__((ext_vector_type(8)));
using u16x16 = unsigned short __attribute__((ext_vector_type(16)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using f32x8 = float __attribute__((ext_vector_type(8)));
using bf16 = sycl::ext::oneapi::bfloat16;
}  // namespace

// Same subgroup-16 interfaces as SYCL-TLA's legacy/mma_xe_builtin.hpp
// and legacy/copy_xe_builtin.hpp.
SYCL_EXTERNAL f32x8 intel_sub_group_bf16_bf16_matrix_mad_k16(i16x8, i32x8, f32x8);
SYCL_EXTERNAL f32x8 intel_sub_group_f16_f16_matrix_mad_k16(i16x8, i32x8, f32x8);
SYCL_EXTERNAL extern "C" u16x16 __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
    intptr_t, int, int, int, coord);

namespace {
// Per 32-bit word the nibbles are [k0,k2,k4,k6,k1,k3,k5,k7].
// Expand two consecutive K entries in parallel to one DPAS VNNI pair.
// In units of half a mantissa the unsigned float encoding for magnitude x
// is x + (2*bias-3) * (x>=1) + (x>=2). The second term skips zero,
// and the third compensates E2M1's sole positive subnormal (0.5).
template <bool BF>
inline i32x8 expand(u32x4 words, int half) {
  constexpr unsigned bias2 = BF ? 251 : 27;
  constexpr unsigned shift = BF ? 3 : 6;
  constexpr unsigned sign = 0x00080008u;
  i32x8 b;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    unsigned pair = words[half * 2 + j / 4] >> (4 * (j % 4));
    unsigned x = pair & 0x00070007u;
    unsigned nz = (x + 0x00070007u) & sign;
    unsigned normal = (x + 0x00060006u) & sign;
    unsigned mag = ((x << 3) + nz * bias2 + normal) << shift;
    b[j] = mag | ((pair & sign) << 12);
  }
  return b;
}

inline float block_scale(unsigned scale) {
  // E8M0 includes a finite 2^-127 at 0, and a NaN at 255.
  return sycl::bit_cast<float>(scale == 0 ? 0x00400000u :
                               scale == 255 ? 0x7fc00000u : scale << 23);
}

template <bool BF, int Rows = 32>
void run(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
         void *out, int m, int n, int k) {
  using T = std::conditional_t<BF, bf16, sycl::half>;
  auto dst = static_cast<T *>(out);
  auto weights = reinterpret_cast<const u32x4 *>(w);
  int nt = n / 16;
  int groups = k / 32;
  int mt = (m + Rows - 1) / Rows;
  // Group 4x4 subgroups for A and B cache reuse across a 128x64 tile.
  const sycl::range<2> grid((mt + 3) / 4 * 4, (nt + 3) / 4 * 64);
  q.parallel_for(sycl::nd_range<2>(grid, sycl::range<2>(4, 64)),
                 [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
    // Each subgroup owns Rows x 16. The 2D engine zero-fills the last
    // partial A tile. Scale only the FP32 sum of the two K=16 steps,
    // preserving all E8M0 exponents independently of the DPAS type.
    int row = it.get_global_id(0) * Rows;
    int col = it.get_global_id(1) / 16;
    int lane = it.get_local_id(1) % 16;
    if (row >= m || col >= nt) return;
    f32x8 acc[Rows / 8] = {};
    for (int t = 0; t < groups; ++t) {
      int index = (col * groups + t) * 16 + lane;
      u32x4 words = weights[index];
      float scale = block_scale(s[index]);
      i32x8 b0 = expand<BF>(words, 0);
      i32x8 b1 = expand<BF>(words, 1);
#pragma unroll
      for (int i = 0; i < Rows / 8; ++i) {
        const coord xy = {t * 32, row + i * 8};
        u16x16 block = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
            reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1, xy);
        i16x8 a0 = sycl::bit_cast<i16x8>(block.lo);
        i16x8 a1 = sycl::bit_cast<i16x8>(block.hi);
        f32x8 tmp = {};
        if constexpr (BF) {
          tmp = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, tmp);
          tmp = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, tmp);
        } else {
          tmp = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, tmp);
          tmp = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, tmp);
        }
        acc[i] += tmp * scale;
      }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      if (row + i < m) dst[(row + i) * n + col * 16 + lane] = T(acc[i / 8][i % 8]);
    }
  });
}
}  // namespace

void prefill(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
             void *out, int m, int n, int k, int dtype) {
  if (dtype == 0) run<true>(q, a, w, s, out, m, n, k);
  else run<false>(q, a, w, s, out, m, n, k);
}
