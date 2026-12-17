#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdlib>

namespace {
using coord = int __attribute__((ext_vector_type(2)));
using i16x8 = short __attribute__((ext_vector_type(8)));
using i32x4 = int __attribute__((ext_vector_type(4)));
using i32x8 = int __attribute__((ext_vector_type(8)));
using u16x16 = unsigned short __attribute__((ext_vector_type(16)));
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
inline i32x4 expand(uint32_t word) {
  constexpr unsigned bias2 = BF ? 251 : 27;
  constexpr unsigned shift = BF ? 3 : 6;
  constexpr unsigned sign = 0x00080008u;
  i32x4 b;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned pair = word >> (4 * j);
    unsigned x = pair & 0x00070007u;
    unsigned nz = (x + 0x00070007u) & sign;
    unsigned normal = (x + 0x00060006u) & sign;
    unsigned mag = ((x << 3) + nz * bias2 + normal) << shift;
    b[j] = mag | ((pair & sign) << 12);
  }
  return b;
}

inline i32x8 join(i32x4 lo, i32x4 hi) {
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
}

inline float block_scale(unsigned scale) {
  // E8M0 includes a finite 2^-127 at 0, and a NaN at 255.
  return sycl::bit_cast<float>(scale == 0 ? 0x00400000u :
                               scale == 255 ? 0x7fc00000u : scale << 23);
}

template <bool BF>
inline void block_mad(const void *a, int m, int k, int t, int row, const i32x8 &b0,
                      const i32x8 &b1, float scale, f32x8 &acc) {
#ifdef __SYCL_DEVICE_ONLY__
  const coord xy = {t * 32, row};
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
  acc += tmp * scale;
#else
  // These subgroup operations exist exclusively on the Xe device.
  std::abort();
#endif
}

template <bool BF, int Rows = 32>
void run(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
         void *out, int m, int n, int k) {
  using T = std::conditional_t<BF, bf16, sycl::half>;
  auto dst = static_cast<T *>(out);
  auto weights = reinterpret_cast<const uint32_t *>(w);
  int nt = n / 16;
  int groups = k / 32;
  int mt = (m + Rows - 1) / Rows;
  // Four row subgroups cooperatively expand one K=32 weight tile for
  // each column subgroup. Each page has 4*4*16 VNNI vectors (4096 B).
  // Narrow N tails use fewer column subgroups to avoid out-of-bounds reads.
  int cols = nt % 4 == 0 ? 4 : nt % 2 == 0 ? 2 : 1;
  const sycl::range<2> grid((mt + 3) / 4 * 4, n);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<i32x4> pages(2 * 4 * 4 * 16, h);
    h.parallel_for(sycl::nd_range<2>(grid, sycl::range<2>(4, cols * 16)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
      int row = it.get_global_id(0) * Rows;
      int col = it.get_global_id(1) / 16;
      int lane = it.get_local_id(1) % 16;
      int slice = it.get_local_id(0);
      int base = (it.get_local_id(1) / 16) * 64 + lane;
      int index = (col * groups) * 16 + lane;
      auto stage = [&](int t) {
        uint32_t word = weights[(index + t * 16) * 4 + slice];
        pages[(t & 1) * 256 + base + slice * 16] = expand<BF>(word);
      };
      stage(0);
      f32x8 acc[Rows / 8] = {};
      for (int t = 0; t < groups; ++t) {
        // Publish the current page and release the previous page for reuse.
        // All M subgroups participate, even those whose A tile is zero-filled.
        sycl::group_barrier(it.get_group());
        float scale = block_scale(s[index + t * 16]);
        int p = (t & 1) * 256 + base;
        i32x8 b0 = join(pages[p], pages[p + 16]);
        i32x8 b1 = join(pages[p + 32], pages[p + 48]);
        if (t + 1 < groups) stage(t + 1);
#pragma unroll
        for (int i = 0; i < Rows / 8; ++i) {
          block_mad<BF>(a, m, k, t, row + i * 8, b0, b1, scale, acc[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < Rows; ++i) {
        if (row + i < m) dst[(row + i) * n + col * 16 + lane] = T(acc[i / 8][i % 8]);
      }
    });
  });
}
}  // namespace

void prefill(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
             void *out, int m, int n, int k, int dtype) {
  if (dtype == 0) run<true>(q, a, w, s, out, m, n, k);
  else run<false>(q, a, w, s, out, m, n, k);
}
