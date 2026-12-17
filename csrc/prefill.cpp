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

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using u16x32 = unsigned short __attribute__((ext_vector_type(32)));

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" u16x32 __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
    intptr_t, int, int, int, coord);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u16_m8k16v2(
    intptr_t, int, int, int, coord, int);
#endif

namespace {
// Per 32-bit word the nibbles are [k0,k2,k4,k6,k1,k3,k5,k7].
// Expand two consecutive K entries in parallel to one DPAS VNNI pair.
// In units of half a mantissa the unsigned float encoding for magnitude x
// is x + (2*bias-3) * (x>=1) + (x>=2). The second term skips zero,
// and the third compensates E2M1's sole positive subnormal (0.5).
template <bool BF>
inline i32x4 expand(uint32_t word, uint16_t bias2) {
  constexpr int shift = BF ? 6 : 9;
  // The largest single-nibble sum is 14. Neither addition carries into
  // the adjacent nibble, so we normalize all eight magnitudes together.
  unsigned x = word & 0x77777777u;
  unsigned nz = x + 0x77777777u;
  unsigned mag = x + (((x + 0x66666666u) >> 3) & 0x11111111u);
  i32x4 b;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned pair = (mag >> (4*j)) & 0x000f000fu;
    unsigned nonzero = (nz >> (4*j)) & 0x00080008u;
    unsigned sign = (word << (12 - 4*j)) & 0x80008000u;
    b[j] = sign | ((pair << shift) + ((nonzero * bias2) << (shift - 3)));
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

// A is row-major, B is already VNNI packed. One 16x32 panel read yields
// two rows of DPAS tiles for each of the two K=16 steps.
template <bool BF>
inline void mad(f32x8 &acc, i16x8 a, const i32x8 &b) {
#ifdef __SYCL_DEVICE_ONLY__
  if constexpr (BF) {
    asm("{\n.decl AV v_type=G type=UD num_elts=64 alias=<%2,0>\n"
        "dpas.bf.bf.8.8 (M1, 16) %0.0 %0.0 %1.0 AV(0,0)\n}\n"
        : "+rw"(acc) : "rw"(b), "rw"(a));
  } else {
    asm("{\n.decl AV v_type=G type=UD num_elts=64 alias=<%2,0>\n"
        "dpas.hf.hf.8.8 (M1, 16) %0.0 %0.0 %1.0 AV(0,0)\n}\n"
        : "+rw"(acc) : "rw"(b), "rw"(a));
  }
#endif
}

template <bool BF, int Rows>
inline void block_mad(const void *a, int m, int k, int t, int row,
                      const i32x8 &b0, const i32x8 &b1, f32x8 (&acc)[Rows / 8]) {
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
  for (int i = 0; i < Rows / 16; ++i) {
    auto block = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
        reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1,
        coord{t * 32, row + i * 16});
    mad<BF>(acc[2*i], sycl::bit_cast<i16x8>(block.lo.lo), b0);
    mad<BF>(acc[2*i+1], sycl::bit_cast<i16x8>(block.lo.hi), b0);
    mad<BF>(acc[2*i], sycl::bit_cast<i16x8>(block.hi.lo), b1);
    mad<BF>(acc[2*i+1], sycl::bit_cast<i16x8>(block.hi.hi), b1);
  }
#else
  std::abort();
#endif
}

inline void prefetch_a(const void *a, int m, int k, int t, int row) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_block_read_prefetch_u16_m8k16v2(
      reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1, coord{t * 32, row}, 4);
#endif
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
  int cols = nt % 4 == 0 ? 4 : nt % 2 == 0 ? 2 : 1;
  // Give underfilled launches extra parallelism. Split only within the
  // workgroup, reducing in shared memory once after the entire K loop.
  int split = m <= 32 ? 4 : m <= 64 ? 2 : 1;
  int htiles = (mt * split + 3) / 4;
  int wtiles = nt / cols;
  int mask = (htiles | wtiles) % 4 == 0 ? 3 : (htiles | wtiles) % 2 == 0 ? 1 : 0;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> partial(split > 1 ? 4 * 64 * Rows : 1, h);
    h.parallel_for(sycl::nd_range<2>({size_t(htiles * 4), size_t(n)},
                                     {4, size_t(cols * 16)}),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
      // Traverse in small square groups so adjacent WGs can reuse A and B.
      int gy = it.get_group(0), gx = it.get_group(1);
      int by = (gy & ~mask) | (gx & mask);
      int bx = (gx & ~mask) | (gy & mask);
      int ly = it.get_local_id(0), lx = it.get_local_id(1);
      int row = (by * 4 + ly) / split * Rows;
      int col = bx * cols + lx / 16;
      int lane = lx % 16;
      int part = ly % split;
      int base = col * groups * 16 + lane;
      f32x8 acc[Rows / 8] = {};
      for (int t = part; t < groups; t += split) {
        u32x4 word = weights[base + t * 16];
        unsigned e = s[base + t * 16];
        // Each column subgroup prefetches a different 8-row panel of A.
        prefetch_a(a, m, k, t + 3 * split, row + (lx / 16) * 8);
        // For finite normal DPAS inputs the E8M0 exponent can be folded
        // into each packed VNNI pair directly, with no scalar BF16 maths.
        bool fits = BF ? (2 <= e && e <= 252) : (114 <= e && e <= 140);
        uint16_t exp = (fits ? e : 127) - (BF ? 0 : 112);
        uint16_t bias2 = 2 * exp - 3;
        i32x8 b0 = join(expand<BF>(word[0], bias2), expand<BF>(word[1], bias2));
        i32x8 b1 = join(expand<BF>(word[2], bias2), expand<BF>(word[3], bias2));
        if (sycl::all_of_group(it.get_sub_group(), fits)) {
          block_mad<BF, Rows>(a, m, k, t, row, b0, b1, acc);
        } else {
          // Only exceptional columns have unscaled weights. Keep them
          // unmodified until their dot product can be scaled in FP32.
          float scale = fits ? 1.0f : block_scale(e);
          f32x8 tmp[Rows / 8] = {};
          block_mad<BF, Rows>(a, m, k, t, row, b0, b1, tmp);
#pragma unroll
          for (int i = 0; i < Rows / 8; ++i) acc[i] += tmp[i] * scale;
        }
      }
      if (split > 1) {
        if (part > 0) {
#pragma unroll
          for (int i = 0; i < Rows; ++i)
            partial[(ly * Rows + i) * 64 + lx] = acc[i / 8][i % 8];
        }
        sycl::group_barrier(it.get_group());
        if (part != 0) return;
        for (int p = 1; p < split; ++p) {
#pragma unroll
          for (int i = 0; i < Rows; ++i)
            acc[i / 8][i % 8] += partial[((ly + p) * Rows + i) * 64 + lx];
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
