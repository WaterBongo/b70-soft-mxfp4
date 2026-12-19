#include "dsv41_cpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

namespace {

inline float expand(uint16_t u) { return std::bit_cast<float>(static_cast<uint32_t>(u) << 16); }

inline uint16_t bf16(float x) {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

// E4M3FN round-trip on exact BF16 input. The power-of-two block scale
// leaves the exponent bias irrelevant for normal values. Above the first
// normal the low four BF16 fraction bits are dropped, ties to even. Below
// it, consecutive representable values are exactly 2^(shift-9) apart.
void quantize(const uint16_t *src, uint16_t *dst) {
  float amax = 1.e-4f;
  for (int j = 0; j < 32; ++j)
    amax = std::max(amax, std::abs(expand(src[j])));
  int upper;
  const int shift = (std::frexp(amax * (1.f / 448.f), &upper) == .5f) ? upper - 1 : upper;
  const int base = (127 - 6 + shift) << 7;
  const float unit = std::ldexp(1.f, shift - 9);
  for (int j = 0; j < 32; ++j) {
    const int magnitude = src[j] & 0x7fff;
    const int rounded = magnitude < base ? bf16(std::nearbyint(expand(magnitude) / unit) * unit)
                                         : (magnitude + 7 + ((magnitude >> 4) & 1)) & ~15;
    dst[j] = (src[j] & 0x8000) | rounded;
  }
}

// Low nibble first. VPERMW reads exactly five low bits per word, so
// duplicating the table makes input bit 4 irrelevant to the low half.
// The shift puts the high nibble into the index of the second BF16 lane.
inline __m512bh unpack(const uint8_t *src, __m512i lut) {
  const auto v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src)));
  const auto idx = _mm512_or_si512(v, _mm512_slli_epi32(v, 12));
  return (__m512bh)_mm512_permutexvar_epi16(idx, lut);
}

inline float e8m0(uint8_t u) {
  uint32_t bits = static_cast<uint32_t>(u) << 23;
  if (u == 0 || u == 255)
    bits |= 0x00400000;
  return std::bit_cast<float>(bits);
}

// Four rows share each activation fetch. Pairs are multiplied by DPBF16PS,
// then the group scale is folded into the accumulation in FP32.
template <bool Striped>
inline void dot4(const uint8_t *w, const uint8_t *s, const uint16_t *x, int k, float *result) {
  alignas(32) static constexpr uint16_t codes[16] = {0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040,
                                                     0x4080, 0x40c0, 0x8000, 0xbf00, 0xbf80, 0xbfc0,
                                                     0xc000, 0xc040, 0xc080, 0xc0c0};
  const __m512i lut =
      _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i *>(codes)));
  __m512 acc[4] = {};
  const int groups = k / 32;
  for (int b = 0; b < groups; ++b) {
    const __m512bh a = (__m512bh)_mm512_loadu_si512(x + b * 32);
#pragma GCC unroll 4
    for (int row = 0; row < 4; ++row) {
      const int block = row * groups + b;
      const int code = Striped ? 16 * b + row : block;
      const auto weights = unpack(w + code * 16, lut);
      const auto pair = _mm512_dpbf16_ps(_mm512_setzero_ps(), a, weights);
      acc[row] = _mm512_fmadd_ps(pair, _mm512_set1_ps(e8m0(s[block])), acc[row]);
    }
  }
  for (int row = 0; row < 4; ++row)
    result[row] = expand(bf16(_mm512_reduce_add_ps(acc[row])));
}

// Four adjacent rows never cross a 16-row stripe. For packed weights,
// position the pointer at the first lane and advance 16 lanes per K block.
template <bool Striped> inline size_t row_start(int row, int k) {
  if constexpr (Striped)
    return size_t(row & ~15) * k / 2 + (row & 15) * 16;
  return size_t(row) * k / 2;
}

template <bool Striped>
void expert(const uint8_t *weights, const uint8_t *scales, const uint16_t *x, float coeff,
            uint16_t *out, int hidden, int inter, int threads) {
  if (!weights || !scales || !x || !out || hidden <= 0 || inter <= 0 || hidden % 32 || inter % 32 ||
      threads < 1)
    throw std::invalid_argument("invalid CPU expert arguments");
  const size_t elements = size_t(hidden) * inter;
  const size_t bytes = elements / 2;
  const size_t groups = elements / 32;
  std::vector<uint16_t> input(hidden), mid(inter);
#pragma omp parallel num_threads(threads) if (threads > 1)
  {
#pragma omp for schedule(static)
    for (int col = 0; col < hidden; col += 32)
      quantize(x + col, input.data() + col);
#pragma omp for schedule(static)
    for (int start = 0; start < inter; start += 32) {
      for (int i = start; i < start + 32; i += 4) {
        const size_t offset = size_t(i) * hidden;
        float gate[4], up[4];
        auto *codes = weights + row_start<Striped>(i, hidden);
        dot4<Striped>(codes, scales + offset / 32, input.data(), hidden, gate);
        dot4<Striped>(codes + 2 * bytes, scales + 2 * groups + offset / 32, input.data(),
                      hidden, up);
        for (int j = 0; j < 4; ++j) {
          const float g = std::min(10.f, gate[j]);
          const float u = std::clamp(up[j], -10.f, 10.f);
          mid[i + j] = bf16((g / (1.f + std::exp(-g))) * u * coeff);
        }
      }
      quantize(mid.data() + start, mid.data() + start);
    }
#pragma omp for schedule(static)
    for (int i = 0; i < hidden; i += 4) {
      const size_t offset = size_t(i) * inter;
      float value[4];
      dot4<Striped>(weights + bytes + row_start<Striped>(i, inter), scales + groups + offset / 32,
                    mid.data(), inter, value);
      for (int j = 0; j < 4; ++j)
        out[i + j] = bf16(value[j]);
    }
  }
}
} // namespace

extern "C" void dsv41_cpu_expert(const uint8_t *weights, const uint8_t *scales, const uint16_t *x,
                                 float coeff, uint16_t *out, int hidden, int inter, int threads) {
  expert<false>(weights, scales, x, coeff, out, hidden, inter, threads);
}

extern "C" void dsv41_cpu_striped_expert(const uint8_t *weights, const uint8_t *scales,
                                         const uint16_t *x, float coeff, uint16_t *out,
                                         int hidden, int inter, int threads) {
  expert<true>(weights, scales, x, coeff, out, hidden, inter, threads);
}
