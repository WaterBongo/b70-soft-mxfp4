// Causal DeepSeek-V4.1 attention for one sequence, using uncompressed
// BF16 storage for the quantized/dequantized rolling and compressed caches.
#include "dsv41_attn.hpp"
#include "dpas.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace dsv {
namespace {
using U = uint16_t;
inline float val(U v) { return float(sycl::bit_cast<BF16>(v)); }
inline U bf(float v) { return sycl::bit_cast<U>(BF16(v)); }
inline float rounded(float v) { return val(bf(v)); }
inline int div_up(int n, int d) { return (n + d - 1) / d; }
void require(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(message);
}

// Quantizers return dequantized values. A power of two is exact in FP32;
// rounding to a uniform grid at the smallest exponent also covers subnormals.
inline float scale_up(float x) {
  return sycl::bit_cast<float>((sycl::bit_cast<uint32_t>(x) + 0x7fffffu) & 0x7f800000u);
}
inline float e4(float x) {
  const uint32_t field = sycl::bit_cast<uint32_t>(x) & 0x7f800000u;
  const float step = sycl::fmax(0x1p-9f, sycl::bit_cast<float>(field) * 0.125f);
  return sycl::clamp(sycl::rint(x / step) * step, -448.f, 448.f);
}
// Division by an E4M3 scale can round a midpoint to either side of a
// decision boundary. These seven products are exact for binary scales,
// so compare in the unscaled domain and resolve all ties to even.
inline float scaled_e2(float x, float s) {
  const float a = sycl::fabs(x);
  float y = a <= 0.25f * s ? 0.f : 0.5f;
  y = a >= 0.75f * s ? 1.f : y;
  y = a > 1.25f * s ? 1.5f : y;
  y = a >= 1.75f * s ? 2.f : y;
  y = a > 2.5f * s ? 3.f : y;
  y = a >= 3.5f * s ? 4.f : y;
  y = a > 5.f * s ? 6.f : y;
  return sycl::copysign(y * s, x);
}
inline float e2(float x) {
  const float a = sycl::fabs(x);
  const float step = a >= 4.f ? 2.f : (a >= 2.f ? 1.f : 0.5f);
  return sycl::clamp(sycl::rint(x / step) * step, -6.f, 6.f);
}

// Each entry contains the cosine and sine of an adjacent-pair rotation.
std::vector<float> rotations(const AttentionConfig &c) {
  const int r = c.rope;
  auto boundary = [&](double turns) {
    return r * std::log(c.original_ctx / (turns * 2 * std::acos(-1.0))) /
           (2 * std::log(double(c.compress_theta)));
  };
  const float lo = c.original_ctx ? std::max(0., std::floor(boundary(c.beta_fast))) : 0;
  const float hi = c.original_ctx ? std::min(double(r - 1), std::ceil(boundary(c.beta_slow))) : 0;
  std::vector<float> table(size_t(2) * c.capacity * r);
  for (int mode = 0; mode < 2; ++mode) {
    for (int j = 0; j < r / 2; ++j) {
      const float theta = mode ? c.compress_theta : c.theta;
      const float freq = 1.f / std::pow(theta, float(2 * j) / r);
      const float ramp = (mode && c.original_ctx)
                             ? std::clamp((j - lo) / std::max(1e-3f, hi - lo), 0.f, 1.f)
                             : 0.f;
      const float f = (freq / c.factor) * ramp + freq * (1 - ramp);
      for (int t = 0; t < c.capacity; ++t) {
        const int off = (mode * c.capacity + t) * r + 2 * j;
        table[off] = std::cos(t * f);
        table[off + 1] = std::sin(t * f);
      }
    }
  }
  return table;
}

enum class Kind { Query, Window, Index, Latent, Output };
template <Kind> class DsvRotate;

// Rotate only the RoPE tail. The attention heads are unquantized, the
// window uses MXFP8, the index uses MXFP4, and the pooled KV uses 16-element
// E2M1 groups with a rounded E4M3 scale. Both operands have BF16 boundaries.
template <Kind K>
void rotate(sycl::queue &q, U *dst, const U *src, const float *rot, int start, int rows, int stride,
            int heads, int d, int r) {
  constexpr int count = K == Kind::Latent ? 1 : 2;
  const int n = rows * heads * d / count;
  q.parallel_for<DsvRotate<K>>(
      sycl::nd_range<1>(n, 16), SmallGRF{[=](sycl::nd_item<1> it) {
        const int i = int(it.get_global_linear_id()) * count;
        const int col = (i % d) - (d - r);
        const int row = i / (d * heads);
        const auto sg = it.get_sub_group();
        float a = val(src[i]), b = 0.f;
        if constexpr (count == 2)
          b = val(src[i + 1]);
        if (col >= 0) {
          const float *tr = rot + (start + stride * row) * r + (col & ~1);
          const float cs = tr[0], sn = (K == Kind::Output) ? -tr[1] : tr[1];
          if constexpr (count == 2) {
            const float f = a * cs - b * sn;
            b = rounded(a * sn + b * cs);
            a = rounded(f);
          } else {
            const float pair = val(src[i ^ 1]);
            a = rounded(a * cs + pair * ((i & 1) ? sn : -sn));
          }
        }
        if constexpr (K == Kind::Window || K == Kind::Index || K == Kind::Latent) {
          const float peak = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(a), sycl::fabs(b)),
                                                     sycl::maximum<float>());
          if constexpr (K == Kind::Window) {
            const float s = scale_up(sycl::fmax(peak, 1e-4f) * (1.f / 448.f));
            a = e4(a / s) * s;
            b = e4(b / s) * s;
          } else {
            const float s = (K == Kind::Latent)
                                ? e4(sycl::fmax(peak, 6.f * 0x1p-9f) * (1.f / 6.f))
                                : scale_up(sycl::fmax(peak, 6.f * 0x1p-126f) * (1.f / 6.f));
            if constexpr (K == Kind::Latent)
              a = scaled_e2(a, s);
            else {
              a = e2(a / s) * s;
              b = e2(b / s) * s;
            }
          }
        }
        dst[i] = bf(a);
        if constexpr (count == 2)
          dst[i + 1] = bf(b);
      }});
}

template <int, int> class DsvPairProjection;
class DsvPairPooling;

// Gate and latent share one A-panel load. Raw BF16 checkpoint rows
// provide DPAS B pairs directly. Only a single-token row streams the
// weights through L1 without allocating L2, as prefill has panel reuse.
template <int Rows, int Parts>
void project_pairs(sycl::queue &q, const U *x, float *work, float *tail, const AttentionWeights &w,
                   int rows, int hidden, int d, int odd) {
  constexpr int threads = Parts * 16;
  const auto *kv = static_cast<const Pairs *>(w.comp_wkv.data);
  const auto *gate = static_cast<const Pairs *>(w.comp_wgate.data);
  const size_t groups = size_t(div_up(rows, Rows)) * (d / 16);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> partial(Parts > 1 ? 2 * threads : 1, h);
    h.parallel_for<DsvPairProjection<Rows, Parts>>(
        sycl::nd_range<1>(groups * threads, threads), SmallGRF{[=](sycl::nd_item<1> it) {
          const auto sg = it.get_sub_group();
          const int lane = sg.get_local_linear_id(), part = sg.get_group_linear_id();
          const int i = int(it.get_group_linear_id()) * 16;
          const int col = i % d + lane, row = i / d * Rows;
          const int base = col * (hidden / 16);
          Vec<float, Rows> a{}, b{};
          for (int block = part; block < hidden / 32; block += Parts) {
            const auto input = load_a<Rows>(x, rows, hidden, row, block, lane);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              Vec<U, Rows> act;
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                act[r] = input[half * Rows + r];
              const int p = base + block * 2 + half;
              Pairs v, g;
              if constexpr (Parts > 1) {
                v = stream_weights(kv)[p];
                g = stream_weights(gate)[p];
              } else {
                v = kv[p];
                g = gate[p];
              }
              a = dpas<true, Rows>(a, act, v);
              b = dpas<true, Rows>(b, act, g);
            }
          }
          if constexpr (Parts > 1) {
            static_assert(Rows == 1);
            partial[part * 16 + lane] = a[0];
            partial[threads + part * 16 + lane] = b[0];
            sycl::group_barrier(it.get_group());
            if (part)
              return;
#pragma unroll
            for (int j = 1; j < Parts; ++j) {
              a[0] += partial[j * 16 + lane];
              b[0] += partial[threads + j * 16 + lane];
            }
          }
          if (odd && row == 0) {
            work[col] = tail[col];
            work[d + col] = tail[d + col];
          }
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            if (row + r < rows) {
              const int offset = (row + r + odd) * 2 * d + col;
              work[offset] = a[r];
              work[offset + d] = b[r];
            }
          }
        }});
  });
}

// For ratio two, the gates and projected vectors remain FP32 up to the
// final weighted sum. A chunk may start or end halfway through a group.
void pool_pairs(sycl::queue &q, const U *x, U *latent, float *work, float *tail,
                const AttentionWeights &w, int rows, int hidden, int d, int odd) {
  if (rows == 1)
    project_pairs<1, 8>(q, x, work, tail, w, rows, hidden, d, odd);
  else
    project_pairs<8, 1>(q, x, work, tail, w, rows, hidden, d, odd);
  const int count = (rows + odd) / 2;
  q.parallel_for<DsvPairPooling>(
      sycl::nd_range<1>(div_up(rows + odd, 2) * d, 16), SmallGRF{[=](sycl::nd_item<1> it) {
        const int i = it.get_global_linear_id(), pair = i / d, col = i % d;
        const float *base = work + pair * 4 * d + col;
        if (pair == count) {
          tail[col] = base[0];
          tail[d + col] = base[d];
        } else {
          const float mx = sycl::fmax(base[d], base[3 * d]);
          const float a = sycl::exp(base[d] - mx);
          const float b = sycl::exp(base[3 * d] - mx);
          const float inv = 1.f / (a + b);
          latent[i] = bf(base[0] * (a * inv) + base[2 * d] * (b * inv));
        }
      }});
}

class DsvIndexScores;

// Monotonic BF16 encoding, reserving 0 for masked positions and 65535 for
// the candidate block pinned by the causal boundary. Give ±0 the same key.
inline U order_key(float value) {
  const U bits = value == 0.f ? U(0) : bf(value);
  return (bits & 0x8000u) ? U(~bits) : U(bits ^ 0x8000u);
}

void index_scores(sycl::queue &q, const U *query, const U *keys, const U *weights, U *scores,
                  int rows, int start, int ratio, int count, int heads, int d) {
  constexpr int dim = 128;
  const float scale = 1.f / std::sqrt(float(heads * d));
  q.parallel_for<DsvIndexScores>(
      sycl::nd_range<1>(size_t(rows) * count * 16, 16), SmallGRF{[=](sycl::nd_item<1> it) {
        const int i = it.get_group_linear_id(), lane = it.get_local_linear_id();
        const int row = i / count, col = i - row * count;
        if (col >= ((start + row + 1) >> (ratio - 1)))
          return;
        const auto sg = it.get_sub_group();
        Vec<U, 8> key;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          key[j] = keys[col * dim + lane + 16 * j];
        float sum = 0.f;
        for (int h = 0; h < heads; ++h) {
          const int p = row * heads + h;
          float dot = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j)
            dot = sycl::fma(val(query[p * dim + lane + 16 * j]), val(key[j]), dot);
          dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
          const float weight = rounded(val(weights[p]) * scale);
          sum += rounded(sycl::fmax(0.f, rounded(dot)) * weight);
        }
        if (lane == 0)
          scores[i] = order_key(sum);
      }});
}

template <bool> class DsvSelect;

// Find the k-th score in BF16 key space. One packed prefix scan emits the
// winners in position order, preferring earlier keys at the cutoff.
// The same selection primitive builds the coarser candidate mask.
template <bool Blocks>
void select_positions(sycl::queue &q, const U *scores, uint8_t *candidates, int *selected,
                      int start, int rows, int ratio, int cols, int block, int limit, bool filter) {
  constexpr int threads = 256;
  const int width = Blocks ? div_up(cols, block) : cols;
  const int pitch = div_up(cols, block);
  const int shift = std::countr_zero(unsigned(block));
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<U, 1> keys(width, h);
    sycl::local_accessor<int, 1> totals(threads / 16, h);
    h.parallel_for<DsvSelect<Blocks>>(
        sycl::nd_range<1>(size_t(rows) * threads, threads), SmallGRF{[=](sycl::nd_item<1> it) {
          const int row = it.get_group_linear_id(), lane = it.get_local_linear_id();
          const auto group = it.get_group();
          const int visible = (start + row + 1) >> (ratio - 1);
          const int n = Blocks ? ((visible + block - 1) >> shift) : visible;
          const int k = sycl::min(n, limit);
          if (!k)
            return;
          const U *src = scores + row * cols;
          for (int i = lane; i < n; i += threads) {
            if constexpr (Blocks) {
              U v = i == n - 1 ? 0xffff : 0;
              for (int j = i << shift; j < sycl::min(visible, (i + 1) << shift); ++j)
                v = sycl::max(v, src[j]);
              keys[i] = v;
            } else {
              const bool live = !filter || candidates[row * pitch + (i >> shift)];
              keys[i] = live ? src[i] : 0;
            }
          }
          sycl::group_barrier(group);
          int threshold = 0;
#pragma unroll 1
          for (int bit = 32768; bit; bit >>= 1) {
            const int pivot = threshold | bit;
            int above = 0;
            for (int i = lane; i < n; i += threads)
              above += keys[i] >= pivot;
            const int total = sycl::reduce_over_group(group, above, sycl::plus<int>());
            if (total >= k)
              threshold = pivot;
          }
          int above = 0;
          for (int i = lane; i < n; i += threads)
            above += keys[i] > threshold;
          const int ties = k - sycl::reduce_over_group(group, above, sycl::plus<int>());
          // At most 4096 positions. The low and high halfwords count
          // equal and better scores independently, with no carry.
          int previous = 0;
          for (int v = 0; v < n; v += threads) {
            const int i = v + lane;
            const int key = i < n ? int(keys[i]) : -1;
            const int pair = ((key > threshold) << 16) + (key == threshold);
            // The 16 lanes of each subgroup scan the same 16 partial
            // totals. This avoids a generic work-group scan and its
            // runtime subgroup-count checks.
            const auto sg = it.get_sub_group();
            const int l = sg.get_local_linear_id(), g = sg.get_group_linear_id();
            const int part = sycl::inclusive_scan_over_group(sg, pair, sycl::plus<int>());
            if (l == 15)
              totals[g] = part;
            sycl::group_barrier(group);
            const int local = totals[l];
            const int scan = sycl::inclusive_scan_over_group(sg, local, sycl::plus<int>());
            const int rank = previous + sycl::group_broadcast(sg, scan - local, g) + part - pair;
            previous += sycl::group_broadcast(sg, scan, 15);
            sycl::group_barrier(group);
            const int used = rank & 0xffff;
            const bool keep = pair > 1 || (pair == 1 && used < ties);
            if constexpr (Blocks) {
              if (i < n)
                candidates[row * pitch + i] = uint8_t(keep);
            } else {
              const int idx = (rank >> 16) + sycl::min(used, ties);
              if (keep)
                selected[row * limit + idx] = i;
            }
          }
        }});
  });
}

class DsvSparse;
class DsvWindowSave;

struct DsvKV {
  const U *ring, *current, *pooled;
  const int *indices;
  int window, dim, topk, ratio;
  // The current segment and previous ring are read separately to avoid
  // a prefill chunk overwriting keys that an early query still needs.
  const U *get(int row, int j, int pos, int start, int len) const {
    if (j >= len) {
      const int index = indices ? indices[row * topk + j - len] : j - len;
      return pooled + dim * index;
    }
    const int key = pos + 1 - len + j;
    return key < start ? ring + (key & (window - 1)) * dim : current + (key - start) * dim;
  }
};

void sparse(sycl::queue &q, U *query, const DsvKV &kv, const float *sink, int rows, int start,
            int heads) {
  constexpr int threads = 128;
  const float sc = 1.f / std::sqrt(float(kv.dim));
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> weights(kv.window + kv.topk, h);
    sycl::local_accessor<uintptr_t, 1> addresses(kv.window + kv.topk, h);
    h.parallel_for<DsvSparse>(
        sycl::nd_range<1>(size_t(rows) * heads * threads, threads),
        SmallGRF{[=](sycl::nd_item<1> it) {
          const int line = it.get_group_linear_id(), row = line / heads, head = line % heads;
          const int pos = start + row;
          const int win = sycl::min(pos + 1, kv.window);
          const int count = win + (kv.ratio ? sycl::min((pos + 1) >> (kv.ratio - 1), kv.topk) : 0);
          const auto sg = it.get_sub_group();
          const auto group = it.get_group();
          const int lane = sg.get_local_linear_id(), lid = it.get_local_linear_id();
          U *out = query + line * kv.dim;
          // Resolve irregular, shared positions just once. The reductions
          // below have the same shape for window keys and compressed keys.
          for (int j = lid; j < count; j += threads)
            addresses[j] = reinterpret_cast<uintptr_t>(kv.get(row, j, pos, start, win));
          sycl::group_barrier(group);
          float mx = sink[head];
          auto score_keys = [&]<int D>() {
            using Quad = Vec<U, 4>;
            Quad a[D / 64];
#pragma unroll
            for (int i = 0; i < D / 64; ++i)
              a[i] = reinterpret_cast<const Quad *>(out)[lane + 16 * i];
            for (int j = sg.get_group_linear_id(); j < count; j += threads / 16) {
              const auto *key = reinterpret_cast<const Quad *>(addresses[j]);
              float score = 0.f;
#pragma unroll
              for (int i = 0; i < D / 64; ++i) {
                const auto b = key[lane + 16 * i];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                  score = sycl::fma(val(a[i][k]), val(b[k]), score);
              }
              score = sycl::reduce_over_group(sg, score, sycl::plus<float>()) * sc;
              mx = sycl::fmax(mx, score);
              if (!lane)
                weights[j] = score;
            }
          };
          if (kv.dim == 512)
            score_keys.template operator()<512>();
          else
            score_keys.template operator()<128>();
          mx = sycl::reduce_over_group(group, mx, sycl::maximum<float>());
          sycl::group_barrier(group);
          float z = 0;
          for (int j = lid; j < count; j += threads) {
            const float e = sycl::exp(weights[j] - mx);
            weights[j] = e;
            z += e;
          }
          z = sycl::reduce_over_group(group, z, sycl::plus<float>()) + sycl::exp(sink[head] - mx);
          sycl::group_barrier(group);
          auto accumulate = [&]<int D>() {
            constexpr int width = D / threads;
            using Data = Vec<U, width>;
            Vec<float, width> y{};
#pragma unroll 4
            for (int j = 0; j < count; ++j) {
              const Data v = reinterpret_cast<const Data *>(addresses[j])[lid];
#pragma unroll
              for (int k = 0; k < width; ++k)
                y[k] = sycl::fma(weights[j], val(v[k]), y[k]);
            }
            Data result;
#pragma unroll
            for (int k = 0; k < width; ++k)
              result[k] = bf(y[k] / z);
            reinterpret_cast<Data *>(out)[lid] = result;
          };
          if (kv.dim == 512)
            accumulate.template operator()<512>();
          else
            accumulate.template operator()<128>();
        }});
  });
}

void publish(sycl::queue &q, U *ring, const U *current, int start, int rows, int window, int d) {
  const int save = std::min(rows, window);
  q.parallel_for<DsvWindowSave>(sycl::nd_range<1>(save * d, 16), SmallGRF{[=](sycl::nd_item<1> it) {
                                  const int i = it.get_global_linear_id() + (rows - save) * d;
                                  ring[(start * d + i) & (window * d - 1)] = current[i];
                                }});
}

struct DsvBuffers {
  sycl::queue q;
  std::vector<void *> owned;
  size_t bytes = 0;
  explicit DsvBuffers(sycl::queue &queue) : q(queue) {}
  template <typename T> T *alloc(size_t count) {
    T *p = sycl::aligned_alloc_device<T>(64, count, q);
    if (!p)
      throw std::bad_alloc();
    bytes += count * sizeof(T);
    owned.push_back(p);
    return p;
  }
  ~DsvBuffers() {
    q.wait();
    for (auto *p : owned)
      sycl::free(p, q);
  }
};

struct DsvLayerKV {
  U *window = nullptr, *keys = nullptr, *pool = nullptr;
  float *tail = nullptr;
  bool owns_k = false, owns_index = false;
  int ratio = 0;
};

} // namespace

struct AttentionState::Impl {
  DsvBuffers arena;
  AttentionConfig c;
  std::vector<DsvLayerKV> layers;
  U *qr, *query, *kv, *down, *latent, *index_query, *weights, *scores;
  int *positions;
  uint8_t *candidates;
  float *work, *freqs;
  Impl(sycl::queue &q, AttentionConfig cfg, const std::vector<int> &ratios,
       const std::vector<int> &sources, const std::vector<int> &indices)
      : arena(q), c(cfg) {
    require(q.is_in_order(), "attention requires an in-order queue");
    require(c.capacity > 0 && c.capacity <= 4096 && c.max_prefill > 0 &&
                c.max_prefill <= c.capacity && c.window > 0 && c.window <= 4096 && c.heads > 0 &&
                c.index_heads > 0 && c.groups > 0 && !(c.heads % c.groups) &&
                (c.dim == 128 || c.dim == 512) && c.index_dim == 128 &&
                !(c.window & (c.window - 1)) && c.window + c.topk <= 4096 && c.rope > 0 &&
                !(c.rope % 2) && c.rope <= std::min(c.dim, c.index_dim) &&
                std::has_single_bit(unsigned(c.candidate_block_size)) &&
                c.candidate_topk_blocks > 0 && c.topk > 0,
            "unsupported attention dimensions");
    require(c.candidate_source < 0 ||
                c.topk <= (c.candidate_topk_blocks - 1) * c.candidate_block_size + 1,
            "candidate budget cannot cover index_topk");
    const size_t m = c.max_prefill, n = c.capacity;
    // Shared per-step scratch. Nothing in run() allocates or fences the queue.
    qr = arena.alloc<U>(m * c.q_rank);
    query = arena.alloc<U>(m * c.heads * c.dim);
    kv = arena.alloc<U>(m * c.dim);
    down = arena.alloc<U>(m * c.groups * c.o_rank);
    latent = arena.alloc<U>(m * c.dim);
    index_query = arena.alloc<U>(m * c.index_heads * c.index_dim);
    weights = arena.alloc<U>(m * c.index_heads);
    scores = arena.alloc<U>(m * n);
    positions = arena.alloc<int>(m * c.topk);
    candidates = arena.alloc<uint8_t>(m * div_up(c.capacity, c.candidate_block_size));
    work = arena.alloc<float>((m + 1) * 2 * c.dim);
    freqs = arena.alloc<float>(n * c.rope * 2);
    const auto lut = rotations(c);
    q.memcpy(freqs, lut.data(), lut.size() * sizeof(float)).wait_and_throw();

    U *pool = nullptr, *keys = nullptr;
    int shared_ratio = 0;
    bool available = false, has_candidates = false;
    for (int i = 0; i < int(ratios.size()); ++i) {
      DsvLayerKV l;
      l.ratio = ratios[i];
      l.owns_k = std::find(sources.begin(), sources.end(), i) != sources.end();
      l.owns_index = std::find(indices.begin(), indices.end(), i) != indices.end();
      require(l.ratio >= 0 && l.ratio <= 2, "unsupported KV compression ratio");
      l.window = arena.alloc<U>(size_t(c.window) * c.dim);
      if (l.owns_k) {
        require(l.owns_index && l.ratio != 0, "invalid KV source");
        const size_t count = std::max<size_t>(1, n / l.ratio);
        pool = arena.alloc<U>(count * c.dim);
        keys = arena.alloc<U>(count * c.index_dim);
        if (l.ratio == 2)
          l.tail = arena.alloc<float>(2 * c.dim);
        shared_ratio = l.ratio;
        available = true;
      }
      if (l.ratio) {
        require(available && l.ratio == shared_ratio, "missing KV source for indexer");
        l.pool = pool;
        l.keys = keys;
      } else {
        require(!l.owns_index, "indexer needs a compressed source");
      }
      if (i == c.candidate_source) {
        require(l.owns_index, "candidate layer missing index weights");
        has_candidates = true;
      }
      if (l.owns_index && c.candidate_source >= 0 && i > c.candidate_source)
        require(has_candidates && l.ratio == ratios[c.candidate_source],
                "candidate/key stride mismatch");
      layers.push_back(l);
    }
  }

  void run(int layer, int start, int rows, const AttentionWeights &w, const U *x, U *out) {
    require(start >= 0 && rows > 0 && rows <= c.max_prefill && start <= c.capacity - rows,
            "attention input exceeds cache");
    auto &q = arena.q;
    const auto &l = layers.at(layer);
    const int end = start + rows, d = c.dim;
    const float *rot = freqs + (l.ratio ? c.capacity * c.rope : 0);
    linear(q, x, w.wq_a, qr, rows);
    rms(q, qr, w.q_norm, qr, rows, c.q_rank);
    linear(q, qr, w.wq_b, query, rows);
    rotate<Kind::Query>(q, query, query, rot, start, rows, 1, c.heads, d, c.rope);
    linear(q, x, w.wkv, kv, rows);
    rms(q, kv, w.kv_norm, kv, rows, d);
    rotate<Kind::Window>(q, kv, kv, rot, start, rows, 1, 1, d, c.rope);
    if (l.owns_k) {
      const int first = start / l.ratio;
      const int count = end / l.ratio - first;
      if (l.ratio == 2)
        pool_pairs(q, x, latent, work, l.tail, w, rows, c.hidden, d, start & 1);
      else
        linear(q, x, w.comp_wkv, latent, rows);
      if (count) {
        rms(q, latent, w.comp_norm, latent, count, d);
        U *k = l.keys + first * c.index_dim;
        linear(q, latent, w.index_wk, k, count);
        rms(q, k, w.index_k_norm, k, count, c.index_dim);
        rotate<Kind::Index>(q, k, k, rot, first * l.ratio, count, l.ratio, 1, c.index_dim, c.rope);
        rotate<Kind::Latent>(q, l.pool + first * d, latent, rot, first * l.ratio, count, l.ratio, 1,
                             d, c.rope);
      }
    }
    // Up to index_topk every compressed position wins, and the causal
    // result is independent of all query scores. Always publish new keys.
    const bool prune = l.ratio && end / l.ratio > c.topk;
    if (l.owns_index && prune) {
      const int cols = end / l.ratio;
      linear(q, qr, w.index_wq_b, index_query, rows);
      rotate<Kind::Index>(q, index_query, index_query, rot, start, rows, 1, c.index_heads,
                          c.index_dim, c.rope);
      linear(q, x, w.index_weights_proj, weights, rows);
      index_scores(q, index_query, l.keys, weights, scores, rows, start, l.ratio, cols,
                   c.index_heads, c.index_dim);
      const int block = c.candidate_block_size;
      const bool cascade = c.candidate_source >= 0 && cols > c.candidate_topk_blocks * block;
      if (cascade && layer == c.candidate_source)
        select_positions<true>(q, scores, candidates, positions, start, rows, l.ratio, cols, block,
                               c.candidate_topk_blocks, false);
      select_positions<false>(q, scores, candidates, positions, start, rows, l.ratio, cols, block,
                              c.topk, cascade && layer > c.candidate_source);
    }
    const DsvKV view{l.window, kv, l.pool, prune ? positions : nullptr,
                     c.window, d,  c.topk, l.ratio};
    sparse(q, query, view, w.sink, rows, start, c.heads);
    publish(q, l.window, kv, start, rows, c.window, d);
    rotate<Kind::Output>(q, query, query, rot, start, rows, 1, c.heads, d, c.rope);
    linear(q, query, w.wo_a, down, rows, c.groups);
    linear(q, down, w.wo_b, out, rows);
  }
};

AttentionState::AttentionState(sycl::queue &queue, AttentionConfig cfg,
                               const std::vector<int> &ratios, const std::vector<int> &kv_sources,
                               const std::vector<int> &index_sources)
    : impl_(std::make_unique<Impl>(queue, cfg, ratios, kv_sources, index_sources)) {}
AttentionState::~AttentionState() = default;
size_t AttentionState::bytes() const { return impl_->arena.bytes; }

void AttentionState::run(int layer, int start, int rows, const AttentionWeights &w, const U *x,
                         U *out) {
  impl_->run(layer, start, rows, w, x, out);
}

} // namespace dsv
