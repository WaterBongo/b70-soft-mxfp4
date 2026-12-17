#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>

// One workgroup owns [Rows,16] outputs. Its SIMD16 subgroups stripe the
// K-blocks and finish the reduction in SLM, never writing global partials.
namespace {
using BF16 = sycl::ext::oneapi::bfloat16;
template<typename T, int N>
using Vec = T __attribute__((ext_vector_type(N)));
using Words = Vec<uint32_t, 4>;
using Pairs = Vec<uint32_t, 8>;

// A 2D block read delivers two 16-column matrices in DPAS A order.
// Hardware fills edge rows outside the supplied height with zeros.
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" Vec<uint16_t, 8> __builtin_IB_subgroup_block_read_flat_u16_m4k16v2(
    intptr_t, int, int, int, Vec<int, 2>);
SYCL_EXTERNAL extern "C" Vec<uint16_t, 16> __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
    intptr_t, int, int, int, Vec<int, 2>);
SYCL_EXTERNAL extern "C" Vec<uint16_t, 32> __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
    intptr_t, int, int, int, Vec<int, 2>);
#endif

template<int Rows>
inline Vec<uint16_t, 2 * Rows> load_a(const uint16_t *a, int m, int k,
                                      int first, int block, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto base = reinterpret_cast<intptr_t>(a);
  const int pitch = k * 2 - 1;
  const Vec<int, 2> coord{block * 32, first};
  if constexpr (Rows == 4)
    return __builtin_IB_subgroup_block_read_flat_u16_m4k16v2(base, pitch, m - 1, pitch, coord);
  else if constexpr (Rows == 8)
    return __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(base, pitch, m - 1, pitch, coord);
  else if constexpr (Rows == 16)
    return __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(base, pitch, m - 1, pitch, coord);
  else
    return {a[block * 32 + lane], a[block * 32 + lane + 16]};
#else
  return {};
#endif
}

// The offline permutation places consecutive k values in matching
// nibbles of a word's two halves. BF16 treats all eight magnitude nibbles
// independently. Adding six raises bit 3 iff x >= 2, adding seven
// tests x != 0. The reconstructed (exponent:mantissa) is
//     x + [x>=2] + (2*bias-3)*[x!=0].
// Adding [x>=2] never overflows a nibble (7 -> 8).
template<bool BF>
inline void unpack(Pairs &b, int start, uint32_t word, uint16_t biased_exp) {
  // FP16 DPAS on Xe2 accepts the unmodified E2M1 exponent/fraction at
  // 2^-14 scale, including 0.5 * 2^-14. Undo this after the 32-way dot.
  if constexpr (!BF) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t v = word >> (4 * i);
      b[start + i] = ((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12);
    }
    return;
  }
  constexpr int shift = 6;
  const uint32_t x = word & 0x77777777u;
  const uint32_t mant = x + (((x + 0x66666666u) >> 3) & 0x11111111u);
  const uint32_t nz = x + 0x77777777u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int offset = 4 * i;
    const uint32_t sign = (word << (12 - offset)) & 0x80008000u;
    const uint32_t bits = offset <= shift ? mant << (shift - offset)
                                         : mant >> (offset - shift);
    const uint32_t exp = ((nz >> offset) & 0x00080008u) * biased_exp;
    b[start + i] = sign | (exp + (bits & (0x000f000fu << shift)));
  }
}

inline float e8m0(uint32_t exponent) {
  // E8M0 uses exponent 0 for 2^-127, and 0xff for NaN.
  const uint32_t extra = (exponent == 0 || exponent == 255) ? 0x00400000u : 0u;
  return sycl::bit_cast<float>((exponent << 23) | extra);
}

// A is row-major across lanes. B contains the eight VNNI pairs for
// this lane's column. vISA requires 32-bit operand aliases for DPAS.
template<bool BF, int R>
inline Vec<float, R> dpas(Vec<float, R> c, Vec<uint16_t, R> a, Pairs b) {
#ifdef __SYCL_DEVICE_ONLY__
#define DECODE_DPAS(type)                                                     \
  asm ("{\n"                                                                  \
       ".decl wa v_type=G type=UD num_elts=%4 alias=<%1,0>\n"                 \
       "dpas." type "." type ".8.%3 (M1, 16) %0.0 %0.0 %2.0 wa(0,0)\n"       \
       "}\n" : "+rw"(c) : "rw"(a), "rw"(b), "P"(R), "P"(R*8))
  if constexpr (BF) {
    DECODE_DPAS("bf");
  } else {
    DECODE_DPAS("hf");
  }
#undef DECODE_DPAS
#endif
  return c;
}

// At 128 GRFs Xe2 admits twice as many resident threads as at 256.
template<class F>
struct SmallGRF {
  F body;
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>};
  }
  void operator()(sycl::nd_item<1> item) const { body(item); }
};

template<bool BF, int Rows, int Groups>
class DecodeKernel;

template<bool BF, int Rows, int Groups>
void launch(sycl::queue &q, const uint16_t *a, const Words *w, const uint8_t *s,
            uint16_t *out, int m, int n, int k) {
  constexpr int R = Rows > 8 ? 8 : Rows;
  constexpr int Panels = Rows / R;
  constexpr int Threads = 16 * Groups;
  const int blocks = k / 32;
  const size_t tiles = size_t(n / 16) * ((m + Rows - 1) / Rows);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> partials(Rows * Threads, h);
    h.parallel_for<DecodeKernel<BF, Rows, Groups>>(
        sycl::nd_range<1>(tiles * Threads, Threads),
        SmallGRF{[=](sycl::nd_item<1> item) {
          auto sg = item.get_sub_group();
          const int lane = sg.get_local_linear_id();
          const int group = sg.get_group_linear_id();
          const int tile = item.get_group_linear_id();
          const int first = (tile / (n / 16)) * Rows;
          const int col = (tile % (n / 16)) * 16 + lane;

          Vec<float, R> sum[Panels] = {};
          for (int block = group; block < blocks; block += Groups) {
            const int idx = (col - lane) * blocks + block * 16 + lane;
            const Words raw = w[idx];
            const auto av = load_a<Rows>(a, m, k, first, block, lane);
            // BF16 activations can approach FLT_MAX. Give the unscaled
            // 32-way dot eight exponent bits of headroom (32*6 < 256)
            // whenever the compensating FP32 scale remains representable.
            const uint32_t e = s[idx];
            const uint32_t rebias = BF && e <= 246 ? 8u : 0u;
            const float scale = e8m0(e + rebias);
            const uint16_t biased_exp = (2 * (127 - rebias) - 3) << 3;

            Pairs b[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
              for (int j = 0; j < 2; ++j)
                unpack<BF>(b[t], j * 4, raw[t * 2 + j], biased_exp);
            }

#pragma unroll
            for (int p = 0; p < Panels; ++p) {
              Vec<float, R> dot = {};
#pragma unroll
              for (int t = 0; t < 2; ++t) {
                Vec<uint16_t, R> x;
#pragma unroll
                for (int r = 0; r < R; ++r)
                  x[r] = av[t * Rows + p * R + r];
                dot = dpas<BF, R>(dot, x, b[t]);
              }
              if constexpr (!BF) dot *= 16384.0f;
              sum[p] += dot * scale;
            }
          }

#pragma unroll
          for (int r = 0; r < Rows; ++r)
            partials[(r * Groups + group) * 16 + lane] = sum[r / R][r % R];
          sycl::group_barrier(item.get_group());
          for (int r = group; r < Rows && first + r < m; r += Groups) {
            float value = 0;
#pragma unroll
            for (int g = 0; g < Groups; ++g)
              value += partials[(r * Groups + g) * 16 + lane];
            using Output = std::conditional_t<BF, BF16, sycl::half>;
            out[(first + r) * n + col] = sycl::bit_cast<uint16_t>(Output(value));
          }
        }});
  });
}

template<bool BF>
void dispatch(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
              void *out, int m, int n, int k) {
  const auto *x = static_cast<const uint16_t *>(a);
  const auto *packed = reinterpret_cast<const Words *>(w);
  auto *y = static_cast<uint16_t *>(out);
  if (m == 1)
    launch<BF, 1, 16>(q, x, packed, s, y, m, n, k);
  else if (m <= 4)
    launch<BF, 4, 16>(q, x, packed, s, y, m, n, k);
  else if (m <= 8)
    launch<BF, 8, 16>(q, x, packed, s, y, m, n, k);
  else
    launch<BF, 16, 16>(q, x, packed, s, y, m, n, k);
}
}  // namespace

void decode(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
            void *out, int m, int n, int k, int dtype) {
  if (dtype == 0)
    dispatch<true>(q, a, w, s, out, m, n, k);
  else
    dispatch<false>(q, a, w, s, out, m, n, k);
}
