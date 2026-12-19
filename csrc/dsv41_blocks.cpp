// Model-specific nonlinear blocks for the text decoder. All residual
// tensors are [token, stream, channel]. Compute reductions in FP32.
#include "dsv41_ops.hpp"
#include "dpas.hpp"
#include "dsv41_math.hpp"
#include "dsv41_reduce.hpp"
namespace dsv {
namespace {
inline float f(U16 x) { return sycl::bit_cast<float>(uint32_t(x) << 16); }
inline U16 b(float x) { return sycl::bit_cast<U16>(BF16(x)); }
inline float sig(float x) { return 1.f / (1.f + exp32(-x)); }
inline float sum4(sycl::sub_group sg, float v, int delta) {
  // Both axes of a [4,4] CPU reduction accumulate in source order.
  // Use a common base lane so all members round identically.
  int base = int(sg.get_local_linear_id()) & ~(3 * delta);
  return sycl::select_from_group(sg, v, base) + sycl::select_from_group(sg, v, base + delta) +
         sycl::select_from_group(sg, v, base + 2 * delta) +
         sycl::select_from_group(sg, v, base + 3 * delta);
}

// The first four lanes consume consecutive groups of four values
// in source order. Both supported 4*h widths are divisible by 256.
inline float hc_tail(sycl::sub_group sg, const U16 *x, const float *w, int k) {
  float acc = 0.f;
  for (int i = 0; i < k; i += 256) {
#pragma unroll
    for (int t = 0; t < 256; t += 16) {
      int idx = i + t + sg.get_local_linear_id();
      float products = f(x[idx]) * w[idx];
      acc += products;
      acc += sycl::permute_group_by_xor(sg, products, 4);
      acc += sycl::permute_group_by_xor(sg, products, 8);
      acc += sycl::permute_group_by_xor(sg, products, 12);
    }
  }
  return acc;
}

class DsvRmsDecode;
class DsvMixDecode;

// Partition the existing CPU order into independent 512-value partials.
// Each subgroup contributes two consecutive SIMD16 vectors. SG0 merges
// them in the original 8192-element cascade before the horizontal sum.
inline void decode_inverse(sycl::nd_item<1> it, const U16 *x, int n,
                           const sycl::local_accessor<float> &scratch) {
  auto sg = it.get_sub_group();
  int lane = sg.get_local_linear_id(), group = sg.get_group_linear_id();
  int blocks = (n + 511) / 512;
  for (int block = group; block < blocks; block += sg.get_group_linear_range()) {
    float a = 0.f, c = 0.f;
    int base = block * 512 + lane;
#pragma unroll
    for (int k = 0; k < 512; k += 32) {
      if (base + k < n) {
        float u = f(x[base + k]), v = f(x[base + k + 16]);
        a += u * u;
        c += v * v;
      }
    }
    scratch[block * 32 + lane] = a;
    scratch[block * 32 + lane + 16] = c;
  }
  sycl::group_barrier(it.get_group());
  if (!group) {
    float u = 0.f, v = 0.f;
    for (int start = 0; start < blocks; start += 16) {
      float a = 0.f, c = 0.f;
#pragma unroll 4
      for (int k = start; k < sycl::min(start + 16, blocks); ++k) {
        a += scratch[k * 32 + lane];
        c += scratch[k * 32 + lane + 16];
      }
      u += a;
      v += c;
    }
    float part = u + sycl::permute_group_by_xor(sg, u, 8);
    part += v;
    part += sycl::permute_group_by_xor(sg, v, 8);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sum += sycl::group_broadcast(sg, part, i);
    if (!lane)
      scratch[blocks * 32] = inv_sqrt(sum / float(n) + 1.e-20f);
  }
}
class DsvRms;
class DsvMix;
class DsvSink;
class DsvCollapse;
class DsvResidual;
class DsvEmbed;
class DsvTable;
class DsvEngram;
class DsvRoute;
class DsvSilu;
} // namespace
void rms(sycl::queue &q, const U16 *x, const U16 *w, U16 *out, int rows, int h) {
  if (!rows)
    return;
  if (rows == 1) {
    q.submit([&](sycl::handler &handler) {
      sycl::local_accessor<float> scratch(((h + 511) / 512) * 32 + 1, handler);
      handler.parallel_for<DsvRmsDecode>(sycl::nd_range<1>(256, 256),
          SmallGRF{[=](sycl::nd_item<1> it) {
            decode_inverse(it, x, h, scratch);
            sycl::group_barrier(it.get_group());
            float inv = scratch[((h + 511) / 512) * 32];
#pragma unroll 4
            for (int i = it.get_local_linear_id(); i < h; i += 256)
              out[i] = b(f(x[i]) * inv * f(w[i]));
          }});
    });
    return;
  }
  q.parallel_for<DsvRms>(sycl::nd_range<1>(size_t(rows) * 16, 16),
                         SmallGRF{[=](sycl::nd_item<1> it) {
                           int t = it.get_group_linear_id(), l = it.get_local_linear_id();
                           auto at = [=](int i) { return f(x[t * h + i]); };
                           float inv = row_inv_rms(it.get_sub_group(), h, at);
                           for (int i = l; i < h; i += 16)
                             out[t * h + i] = b(at(i) * inv * f(w[i]));
                         }});
}

void hc(sycl::queue &q, const U16 *x, const Mix &m, float *mix, float *next, int rows, int h) {
  auto fn = m.matrix, scale = m.scale, base = m.base;
  if (rows == 1) {
    q.submit([&](sycl::handler &handler) {
      sycl::local_accessor<float> scratch(sycl::max(128, ((4 * h + 511) / 512) * 32 + 1), handler);
      handler.parallel_for<DsvMixDecode>(sycl::nd_range<1>(25 * 128, 128),
          SmallGRF{[=](sycl::nd_item<1> it) {
            const int j = it.get_group_linear_id(), lane = it.get_local_linear_id();
            const int k = 4 * h;
            if (j == 24) {
              decode_inverse(it, x, k, scratch);
              if (!lane)
                mix[j] = scratch[((k + 511) / 512) * 32];
              return;
            }
            const float *w = fn + j * k;
            if (j >= 16) {
              auto sg = it.get_sub_group();
              if (sg.get_group_linear_id() == 0) {
                float acc = hc_tail(sg, x, w, k);
                if (lane < 4)
                  scratch[lane] = acc;
              }
              // Keep the horizontal fold explicit. A shuffle reduction
              // can become adjacent pairs rather than the required 0+2, 1+3.
              sycl::group_barrier(it.get_group());
              if (!lane)
                mix[j] = (scratch[0] + scratch[2]) + (scratch[1] + scratch[3]);
              return;
            }
            float a = 0.f;
            const int first = lane * 192, last = sycl::min(first + 192, k);
            for (int i = first; i < last; i += 8) {
              auto u = *reinterpret_cast<const Vec<U16, 8> *>(x + i);
              auto v = *reinterpret_cast<const Vec<float, 8> *>(w + i);
#pragma unroll
              for (int t = 0; t < 8; ++t)
                a = sycl::fma(f(u[t]), v[t], a);
            }
            scratch[lane] = a;
            sycl::group_barrier(it.get_group());
            if (!lane) {
              float total = 0.f;
#pragma unroll 8
              for (int n = 0; n < (k + 191) / 192; ++n)
                total += scratch[n];
              mix[j] = total;
            }
          }});
    });
  } else {
    // Keep the GEMM reduction tree independent of sequence length. The CPU
    // SGEMM packs in 192-channel panels. A workgroup owns a single output.
    q.submit([&](sycl::handler &handler) {
      sycl::local_accessor<float> part(128, handler);
      handler.parallel_for<DsvMix>(sycl::nd_range<1>(size_t(rows) * 25 * 128, 128),
                                   SmallGRF{[=](sycl::nd_item<1> it) {
                                     const int t = it.get_group_linear_id(), r = t / 25, j = t % 25,
                                               l = it.get_local_linear_id();
                                     int k = 4 * h;
                                     auto in = x + r * k;
                                     if (j == 24) {
                                       if (l < 16) {
                                         auto at = [=](int i) { return f(in[i]); };
                                         float y = row_inv_rms(it.get_sub_group(), k, at);
                                         if (!l)
                                           mix[t] = y;
                                       }
                                       return;
                                     }
                                     auto w = fn + j * k;
                                     // The trailing eight columns use four noncontracted sums.
                                     if (j >= 16) {
                                       if (l < 4) {
                                         float a = 0;
#pragma unroll 8
                                         for (int i = l; i < k; i += 4)
                                           a += f(in[i]) * w[i];
                                         part[l] = a;
                                       }
                                       sycl::group_barrier(it.get_group());
                                       if (!l)
                                         mix[t] = (part[0] + part[2]) + (part[1] + part[3]);
                                       return;
                                     }
                                     float v = 0;
                                     int begin = l * 192, end = sycl::min(k, begin + 192);
#pragma unroll 8
                                     for (int i = begin; i < end; ++i)
                                       v = sycl::fma(f(in[i]), w[i], v);
                                     part[l] = v;
                                     sycl::group_barrier(it.get_group());
                                     if (!l) {
                                       float a = 0;
#pragma unroll 4
                                       for (int n = 0; n < (k + 191) / 192; ++n)
                                         a += part[n];
                                       mix[t] = a;
                                     }
                                   }});
    });
  }
  q.parallel_for<DsvSink>(sycl::nd_range<1>(size_t(rows) * 16, 16),
                          SmallGRF{[=](sycl::nd_item<1> it) {
                            auto sg = it.get_sub_group();
                            int t = it.get_group_linear_id(), l = it.get_local_linear_id();
                            float *z = mix + t * 25;
                            float inv = z[24], v = z[8 + l] * inv * scale[2] + base[8 + l];
                            // Four rows and columns share a single SIMD16 subgroup.
                            float high = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 1));
                            high = sycl::fmax(high, sycl::permute_group_by_xor(sg, high, 2));
                            v = exp32(v - high);
                            v = v * (1.f / sum4(sg, v, 1)) + 1.e-6f;
                            v /= sum4(sg, v, 4) + 1.e-6f;
                            for (int i = 1; i < 20; ++i) {
                              v /= sum4(sg, v, 1) + 1.e-6f;
                              v /= sum4(sg, v, 4) + 1.e-6f;
                            }
                            z[8 + l] = v;
                            if (l < 4) {
                              next[t * 4 + l] = sig(z[l] * inv * scale[0] + base[l]) + 1.e-6f;
                              z[4 + l] = 2 * sig(z[4 + l] * inv * scale[1] + base[4 + l]);
                            }
                          }});
}
void collapse(sycl::queue &q, const U16 *x, const float *pre, U16 *out, int rows, int h) {
  q.parallel_for<DsvCollapse>(sycl::nd_range<1>(size_t(rows) * h, 128),
                              SmallGRF{[=](sycl::nd_item<1> it) {
                                int i = it.get_global_linear_id(), r = i / h, c = i % h;
                                float y = 0;
#pragma unroll
                                for (int j = 0; j < 4; ++j)
                                  y += f(x[(r * 4 + j) * h + c]) * pre[r * 4 + j];
                                out[i] = b(y);
                              }});
}
void residual(sycl::queue &q, const U16 *in, const U16 *dx, const float *mix, U16 *out, int rows,
              int h) {
  q.parallel_for<DsvResidual>(sycl::nd_range<1>(size_t(rows) * h, 128),
                              SmallGRF{[=](sycl::nd_item<1> it) {
                                int i = it.get_global_linear_id(), r = i / h, c = i % h;
                                float x[4];
#pragma unroll
                                for (int j = 0; j < 4; ++j)
                                  x[j] = f(in[(4 * r + j) * h + c]);
                                auto z = mix + r * 25;
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                  float a = 0;
#pragma unroll
                                  for (int k = 0; k < 4; ++k)
                                    a = sycl::fma(x[k], z[8 + 4 * k + j], a);
                                  out[(4 * r + j) * h + c] = b(a + z[4 + j] * f(dx[i]));
                                }
                              }});
}
void embed(sycl::queue &q, const U16 *w, U16 *out, float *pre, int rows, int h) {
  q.parallel_for<DsvEmbed>(sycl::nd_range<1>(size_t(rows) * h, 128),
                           SmallGRF{[=](sycl::nd_item<1> it) {
                             int i = it.get_global_linear_id(), t = i / h, c = i % h;
                             if (c < 4)
                               pre[t * 4 + c] = c == 0 ? 1.f : 0.f;
                             U16 val = w[i];
#pragma unroll
                             for (int j = 0; j < 4; ++j)
                               out[(4 * t + j) * h + c] = val;
                           }});
}
void eg_unpack(sycl::queue &q, const uint8_t *raw, const uint8_t *scales, U16 *out, int count) {
  q.parallel_for<DsvTable>(sycl::nd_range<1>(count, 32), SmallGRF{[=](sycl::nd_item<1> it) {
                             int i = it.get_global_linear_id();
                             uint32_t a = raw[i];
                             auto half =
                                 sycl::bit_cast<_Float16>(U16(((a & 127) << 7) | ((a & 128) << 8)));
                             out[i] = b((float(half) * 256.f) * e8m0(scales[i / 32]));
                           }});
}
void eg_gate(sycl::queue &q, U16 *x, const U16 *kv, const U16 *qw, const U16 *kw, int rows, int h) {
  q.parallel_for<DsvEngram>(
      sycl::nd_range<1>(size_t(rows) * 4 * 16, 16), SmallGRF{[=](sycl::nd_item<1> it) {
        int t = it.get_group_linear_id(), r = t / 4, j = t % 4, l = it.get_local_linear_id();
        auto sg = it.get_sub_group();
        auto a = [=](int i) { return f(x[t * h + i]); };
        auto k = [=](int i) { return f(kv[(r * 5 + j) * h + i]); };
        float xx = row_inv_rms(sg, h, a), kk = row_inv_rms(sg, h, k);
        float dot = row_sum(
            sg, h, [=](int i) { return a(i) * (f(qw[j * h + i]) * f(kw[j * h + i])) * k(i); });
        dot = dot * (xx * kk) / sycl::sqrt(float(h));
        float gate =
            sig(sycl::copysign(sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1.e-6f)), dot));
        for (int i = l; i < h; i += 16)
          x[t * h + i] = b(a(i) + gate * f(kv[(r * 5 + 4) * h + i]));
      }});
}
void route(sycl::queue &q, const float *score, const float *bias, Route *output, int rows) {
  q.parallel_for<DsvRoute>(
      sycl::nd_range<1>(size_t(rows) * 128, 128), SmallGRF{[=](sycl::nd_item<1> it) {
        int row = it.get_group_linear_id(), l = it.get_local_linear_id();
        float raw[3], adjusted[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          int e = l + j * 128;
          float v = score[row * 384 + e];
          // Mirror softplus(beta=1, threshold=20) before adding the routing bias.
          float weight = v > 20.f ? v : log1p_pos(exp32(sycl::min(v, 20.f)));
          raw[j] = sycl::sqrt(weight);
          adjusted[j] = raw[j] + bias[e];
        }
        auto g = it.get_group();
        float selected[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          float local = sycl::fmax(adjusted[0], sycl::fmax(adjusted[1], adjusted[2]));
          float best = sycl::reduce_over_group(g, local, sycl::maximum<float>());
          int j = adjusted[0] == best ? 0 : adjusted[1] == best ? 1 : 2;
          int e =
              sycl::reduce_over_group(g, local == best ? l + 128 * j : 384, sycl::minimum<int>());
          float val =
              sycl::reduce_over_group(g, e == l + 128 * j ? raw[j] : 0.f, sycl::plus<float>());
          if (e == l + 128 * j)
            adjusted[j] = -__builtin_inff();
          selected[k] = val;
          if (!l)
            output[row * 6 + k] = Route{e, val};
        }
        // The 6-element CPU sum accumulates the two tail elements into
        // lane zero before adding the other three partial sums.
        if (!l) {
          float total =
              selected[0] + selected[4] + selected[5] + selected[1] + selected[2] + selected[3];
#pragma unroll
          for (int k = 0; k < 6; ++k)
            output[row * 6 + k].coeff = selected[k] / (total + 1.e-20f) * 1.5f;
        }
      }});
}
void shared_silu(sycl::queue &q, U16 *gate, const U16 *up, int count) {
  q.parallel_for<DsvSilu>(sycl::nd_range<1>(count, 128), SmallGRF{[=](sycl::nd_item<1> it) {
                            int i = it.get_global_linear_id();
                            float g = sycl::fmin(f(gate[i]), 10.f);
                            gate[i] =
                                b((g / (1.f + exp32(-g))) * sycl::clamp(f(up[i]), -10.f, 10.f));
                          }});
}
} // namespace dsv
