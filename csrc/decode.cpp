#include <sycl/sycl.hpp>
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

// The offline permutation puts consecutive k values in corresponding
// nibbles of the two 16-bit halves. Decode both halves with 32-bit ALU.
// Magnitude code x maps to (exponent:mantissa) = x + (2*bias - 3)*[x>0]
// + [x>1]. In particular, x=1 becomes 0.5, and sign survives x=0.
template<bool BF>
inline uint32_t e2m1_pair(uint32_t v) {
  constexpr int shift = BF ? 6 : 9;
  constexpr int bias = BF ? 127 : 15;
  const uint32_t x = v & 0x00070007u;
  const uint32_t nonzero = (x + 0x00070007u) & 0x00080008u;
  const uint32_t normal  = (x + 0x00060006u) & 0x00080008u;
  const uint32_t mag = (x << shift) + (normal << (shift - 3))
      + nonzero * ((2 * bias - 3) << (shift - 3));
  return mag | ((v & 0x00080008u) << 12);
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
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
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
            const float scale = e8m0(s[idx]);

            Pairs b[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
              for (int j = 0; j < 8; ++j)
                b[t][j] = e2m1_pair<BF>(raw[t * 2 + j / 4] >> (4 * (j % 4)));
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
        });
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
