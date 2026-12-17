#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdlib>

namespace {
using coord = int __attribute__((ext_vector_type(2)));
using i16x8 = short __attribute__((ext_vector_type(8)));
using i32x4 = int __attribute__((ext_vector_type(4)));
using i32x8 = int __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));
using bf16 = sycl::ext::oneapi::bfloat16;
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using u16x32 = unsigned short __attribute__((ext_vector_type(32)));
}  // namespace

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" u16x32 __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
    intptr_t, int, int, int, coord);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u16_m8k16v2(
    intptr_t, int, int, int, coord, int);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u16_m16k16v2(
    intptr_t, int, int, int, coord, int);
#endif

namespace {
// Per 32-bit word the nibbles are [k0,k2,k4,k6,k1,k3,k5,k7].
// Expand two consecutive K entries in parallel to one DPAS VNNI pair.
// Both conversions use only integer operations in the unpack loop.
template <bool BF>
inline i32x4 expand(uint32_t word, unsigned e) {
  i32x4 b;
  if constexpr (BF) {
    // For E8M0 <= 246 make DPAS weights 1/256 of nominal: even
    // 32 * 6 * max_bf16 / 256 fits FP32. Undo this in block_scale.
    // Larger exponents cannot be biased up by 8 in FP32. Preserve
    // the original bias there. Drop bit zero only for magnitude 0.5.
    unsigned nonzero_bias = (e <= 246 ? 0x3b00u : 0x3f00u) >> 3;
    unsigned x = word & 0x77777777u;
    unsigned nz = x + 0x77777777u;  // nibble sums fit in four bits
    unsigned mag = x & (0x66666666u | (x >> 1) | (x >> 2));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned bias = ((nz >> (4*j)) & 0x00080008u) * nonzero_bias;
      unsigned low = ((mag >> (4*j)) & 0x00070007u) << 6;
      b[j] = ((word << (12 - 4*j)) & 0x80008000u) | (bias + low);
    }
  } else {
    // At 2^-14 scale E2M1 fields directly encode binary16. Xe2 FP16
    // DPAS preserves the 0.5 code as a subnormal.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned low = ((word >> (4*j)) & 0x00070007u) << 9;
      b[j] = ((word << (12 - 4*j)) & 0x80008000u) | low;
    }
  }
  return b;
}

inline i32x8 join(i32x4 lo, i32x4 hi) {
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
}

template <bool BF>
inline float block_scale(unsigned scale) {
  // E8M0 0 is finite: 2^-127 becomes 2^-119 after compensation.
  // Code 255 retains its NaN semantics.
  if constexpr (BF) scale += (scale <= 246 ? 8 : 0);
  return sycl::bit_cast<float>(scale == 0 ? 0x00400000u :
                               scale == 255 ? 0x7fc00000u : scale << 23);
}

// A is row-major, B is already VNNI packed. One 16x32 panel read yields
// two rows of DPAS tiles for each of the two K=16 steps.
template <bool BF>
inline void mul(f32x8 &acc, i16x8 a, const i32x8 &b) {
#ifdef __SYCL_DEVICE_ONLY__
  if constexpr (BF) {
    asm("{\n.decl AV v_type=G type=UD num_elts=64 alias=<%2,0>\n"
        "dpas.bf.bf.8.8 (M1, 16) %0.0 %%null.0 %1.0 AV(0,0)\n}\n"
        : "=rw"(acc) : "rw"(b), "rw"(a));
  } else {
    asm("{\n.decl AV v_type=G type=UD num_elts=64 alias=<%2,0>\n"
        "dpas.hf.hf.8.8 (M1, 16) %0.0 %%null.0 %1.0 AV(0,0)\n}\n"
        : "=rw"(acc) : "rw"(b), "rw"(a));
  }
#endif
}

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
                      const i32x8 &b0, const i32x8 &b1, float scale,
                      f32x8 (&acc)[Rows / 8]) {
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
  for (int i = 0; i < Rows / 16; ++i) {
    auto block = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
        reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1,
        coord{t * 32, row + i * 16});
    f32x8 lo, hi;
    mul<BF>(lo, sycl::bit_cast<i16x8>(block.lo.lo), b0);
    mul<BF>(hi, sycl::bit_cast<i16x8>(block.lo.hi), b0);
    mad<BF>(lo, sycl::bit_cast<i16x8>(block.hi.lo), b1);
    mad<BF>(hi, sycl::bit_cast<i16x8>(block.hi.hi), b1);
    acc[2*i] += lo * scale;
    acc[2*i+1] += hi * scale;
  }
#else
  std::abort();
#endif
}

template <int Rows>
inline void prefetch_a(const void *a, int m, int k, int t, int row) {
#ifdef __SYCL_DEVICE_ONLY__
  if constexpr (Rows == 64)
    __builtin_IB_subgroup_block_read_prefetch_u16_m16k16v2(
        reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1, coord{t * 32, row}, 4);
  else
    __builtin_IB_subgroup_block_read_prefetch_u16_m8k16v2(
        reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1, coord{t * 32, row}, 4);
#endif
}

template <int Grf, class F>
struct MatrixKernel {
  F body;
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<Grf>,
        sycl::ext::oneapi::experimental::sub_group_size<16>};
  }
  void operator()(sycl::nd_item<2> it) const { body(it); }
};

// Keep the same 64-row A panel for two adjacent 16-column weight
// panels. At 128 FP32 accumulator registers this path needs large GRFs.
template <bool BF>
inline void wide_mad(const void *a, int m, int k, int t, int row, f32x8 (&left)[8],
                     f32x8 (&right)[8], const i32x8 &l0, const i32x8 &l1,
                     const i32x8 &r0, const i32x8 &r1, float sl, float sr) {
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    auto block = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
        reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1,
        coord{t * 32, row + i * 16});
    auto a00 = sycl::bit_cast<i16x8>(block.lo.lo);
    auto a01 = sycl::bit_cast<i16x8>(block.lo.hi);
    auto a10 = sycl::bit_cast<i16x8>(block.hi.lo);
    auto a11 = sycl::bit_cast<i16x8>(block.hi.hi);
    f32x8 lo, hi, lo2, hi2;
    mul<BF>(lo, a00, l0);
    mul<BF>(hi, a00, r0);
    mul<BF>(lo2, a01, l0);
    mul<BF>(hi2, a01, r0);
    mad<BF>(lo, a10, l1);
    mad<BF>(hi, a10, r1);
    mad<BF>(lo2, a11, l1);
    mad<BF>(hi2, a11, r1);
    left[i*2] += lo * sl;
    right[i*2] += hi * sr;
    left[i*2+1] += lo2 * sl;
    right[i*2+1] += hi2 * sr;
  }
#else
  std::abort();
#endif
}

template <bool BF>
inline void expand_panel(u32x4 v, unsigned e, i32x8 &lo, i32x8 &hi) {
  lo = join(expand<BF>(v[0], e), expand<BF>(v[1], e));
  hi = join(expand<BF>(v[2], e), expand<BF>(v[3], e));
}

template <bool BF>
void run_wide(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
              void *out, int m, int n, int k) {
  using T = std::conditional_t<BF, bf16, sycl::half>;
  auto dst = static_cast<T *>(out);
  auto weights = reinterpret_cast<const u32x4 *>(w);
  int groups = k / 32;
  int mt = (m + 63) / 64, nt = n / 32;
  int h = mt % 2 == 0 ? 2 : 1;
  int width = nt % 4 == 0 ? 4 : nt % 2 == 0 ? 2 : 1;
  int both = (mt / h) | (nt / width);
  int mask = both % 4 == 0 ? 3 : both % 2 == 0 ? 1 : 0;
  auto kernel = [=](sycl::nd_item<2> it) {
    int gy = it.get_group(0), gx = it.get_group(1);
    int by = (gy & ~mask) | (gx & mask);
    int bx = (gx & ~mask) | (gy & mask);
    int row = (by * h + it.get_local_id(0)) * 64;
    int col = bx * width + it.get_local_id(1) / 16;
    int lane = it.get_local_id(1) % 16;
    int base = col * groups * 32 + lane;
    f32x8 left[8] = {}, right[8] = {};
    for (int t = 0; t < groups; ++t) {
      int li = base + t * 16, ri = li + groups * 16;
      unsigned le = s[li], re = s[ri];
      u32x4 l = weights[li], r = weights[ri];
      float sl = block_scale<BF>(le), sr = block_scale<BF>(re);
      prefetch_a<64>(a, m, k, t + 3, row + (col % 4) * 16);
      i32x8 l0, l1, r0, r1;
      // For normal BF16 panels both unpack biases are immediate constants.
      // If any column needs a high E8M0 code, retain each lane's own bias.
      if (!BF || sycl::all_of_group(it.get_sub_group(), le <= 246 && re <= 246)) {
        expand_panel<BF>(l, 0, l0, l1);
        expand_panel<BF>(r, 0, r0, r1);
      } else {
        expand_panel<BF>(l, le, l0, l1);
        expand_panel<BF>(r, re, r0, r1);
      }
      wide_mad<BF>(a, m, k, t, row, left, right, l0, l1, r0, r1, sl, sr);
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      if (row + i < m) {
        int off = (row + i) * n + col * 32 + lane;
        dst[off] = T(left[i / 8][i % 8] * (BF ? 1.0f : 16384.0f));
        dst[off + 16] = T(right[i / 8][i % 8] * (BF ? 1.0f : 16384.0f));
      }
    }
  };
  sycl::nd_range<2> range({size_t(mt), size_t(nt * 16)}, {size_t(h), size_t(width * 16)});
  q.parallel_for(range, MatrixKernel<256, decltype(kernel)>{kernel});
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
  int split = Rows == 64 ? 1 : m <= 32 ? 4 : m <= 64 ? 2 : 1;
  int htiles = (mt * split + 3) / 4;
  int wtiles = nt / cols;
  int mask = (htiles | wtiles) % 4 == 0 ? 3 : (htiles | wtiles) % 2 == 0 ? 1 : 0;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> partial(split > 1 ? 4 * 64 * Rows : 1, h);
    auto kernel = [=](sycl::nd_item<2> it) {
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
        // Each column subgroup prefetches a different panel of A.
        prefetch_a<Rows>(a, m, k, t + 3 * split, row + (lx / 16) * (Rows / 4));
        i32x8 b0 = join(expand<BF>(word[0], e), expand<BF>(word[1], e));
        i32x8 b1 = join(expand<BF>(word[2], e), expand<BF>(word[3], e));
        float scale = block_scale<BF>(e);
        block_mad<BF, Rows>(a, m, k, t, row, b0, b1, scale, acc);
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
        if (row + i < m) dst[(row + i) * n + col * 16 + lane] = T(acc[i / 8][i % 8] * (BF ? 1.0f : 16384.0f));
      }
    };
    sycl::nd_range<2> range({size_t(htiles * 4), size_t(n)}, {4, size_t(cols * 16)});
    // With fewer than 2048 subgroups in flight the smaller register
    // allocation cannot increase occupancy on this 32-core Xe2 device.
    if constexpr (Rows == 64) {
      if (m * n < 2048 * 64 * 16) {
        h.parallel_for(range, MatrixKernel<256, decltype(kernel)>{kernel});
        return;
      }
    }
    h.parallel_for(range, MatrixKernel<128, decltype(kernel)>{kernel});
  });
}
}  // namespace

void prefill(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
             void *out, int m, int n, int k, int dtype) {
  // Share an activation panel across twice as many columns only when
  // enough independent tiles remain to occupy all Xe cores.
  if (m >= 128 && n % 32 == 0 && m * n >= 2048 * 64 * 16) {
    if (dtype == 0) run_wide<true>(q, a, w, s, out, m, n, k);
    else run_wide<false>(q, a, w, s, out, m, n, k);
  } else if (m >= 128) {
    if (dtype == 0) run<true, 64>(q, a, w, s, out, m, n, k);
    else run<false, 64>(q, a, w, s, out, m, n, k);
  } else {
    if (dtype == 0) run<true, 32>(q, a, w, s, out, m, n, k);
    else run<false, 32>(q, a, w, s, out, m, n, k);
  }
}
