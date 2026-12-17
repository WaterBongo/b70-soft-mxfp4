// Reuse the M2-A register decoder, DPAS dot and FP32 SwiGLU epilogue.
#include "moe.cpp"

namespace {
class DeviceRoutes;
class Gather;
class Combine;

// Metadata is [number of tiles | (expert, first, live) x capacity | inverse].
// One workgroup is sufficient for a device-local histogram and two scans.
void routes(sycl::queue &q, const int64_t *ids, int *meta, int e, int rows,
            int cap, int tile_rows) {
  int threads = (e + 15) / 16 * 16;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int> counts(threads, h), rank(rows, h);
    h.parallel_for<DeviceRoutes>(
        sycl::nd_range<1>(threads, threads),
        SmallGRF{[=](sycl::nd_item<1> item) {
          int t = item.get_local_linear_id();
          auto wg = item.get_group();
          counts[t] = 0;
          sycl::group_barrier(wg);
          for (int j = t; j < rows; j += threads) {
            // Clamp only the internal dereference. Combine explicitly
            // returns NaN for the token containing the invalid assignment.
            int expert = uint64_t(ids[j]) < uint64_t(e) ? int(ids[j]) : 0;
            sycl::atomic_ref<int, sycl::memory_order::relaxed,
                sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                counter(counts[expert]);
            rank[j] = counter.fetch_add(1);
          }
          sycl::group_barrier(wg);
          int count = counts[t];
          int nt = (count + tile_rows - 1) / tile_rows;
          int first = sycl::exclusive_scan_over_group(wg, count, sycl::plus<int>());
          int offset = sycl::exclusive_scan_over_group(wg, nt, sycl::plus<int>());
          if (t + 1 == threads) meta[0] = offset + nt;
          for (int j = 0; j < nt; ++j) {
            int *desc = meta + 1 + 3 * (offset + j);
            desc[0] = t;
            desc[1] = first + j * tile_rows;
            desc[2] = sycl::min(tile_rows, count - j * tile_rows);
          }
          counts[t] = first;
          sycl::group_barrier(wg);
          for (int j = t; j < rows; j += threads) {
            int expert = uint64_t(ids[j]) < uint64_t(e) ? int(ids[j]) : 0;
            meta[1 + 3 * cap + j] = counts[expert] + rank[j];
          }
        }});
  });
}

template<bool BF, bool Gate, int R, bool Qwen = false>
class Projection;

template<bool BF, bool Gate, int R, bool Qwen = false>
void projection(sycl::queue &q, const uint16_t *x, const Words *w, const uint8_t *s,
                void *y, const int *meta, const int64_t *ids, int e, int cap,
                int out_features, int in_features, bool match_decode) {
  const int width = Qwen ? (Gate ? 768 : 2048) : out_features;
  const int k = Qwen ? (Gate ? 2048 : 768) : in_features;
  constexpr int outputs = Gate ? 2 : 1;
  int panels = width / 16;
  int blocks = k / 32;
  int jobs = cap * panels;
  // Use exactly the same split-K reduction as eight independent assignments
  // in single-token decode. Scheduling and weight reuse still use all jobs.
  int cost = match_decode ? 8 * panels : jobs;
  int target = Gate && blocks >= 128 ? 8192 : Gate && blocks >= 64 && cost >= 512 ? 4096 : 2048;
  int stripes = 1;
  while (stripes < 16 && stripes * 2 <= blocks && size_t(cost) * stripes < target)
    stripes *= 2;
  // Qwen3 serial and matched verification split gate/up eight ways and
  // down twice. Constant bounds let IGC unroll the FP32 SLM reduction.
  const int groups = Qwen ? (Gate ? 8 : 2) : stripes;
  int threads = groups * 16;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> partial(groups > 1 ? R * threads * outputs : 1, h);
    h.parallel_for<Projection<BF, Gate, R, Qwen>>(
        sycl::nd_range<1>(size_t(jobs) * threads, threads),
        SmallGRF{[=](sycl::nd_item<1> item) {
          int job = item.get_group_linear_id();
          int tile = job / panels;
          const auto sg = item.get_sub_group();
          int lane = sg.get_local_linear_id(), part = sg.get_group_linear_id();
          int expert, first, live;
          if constexpr (R == 1) {
            // One token has eight independent assignments. Read its ID
            // in each projection, and read x directly without a gather.
            expert = uint64_t(ids[tile]) < uint64_t(e) ? int(ids[tile]) : 0;
            first = tile;
            live = 1;
          } else {
            if (tile >= meta[0]) return;
            const int *desc = meta + 1 + 3 * tile;
            expert = desc[0];
            first = desc[1];
            live = desc[2];
          }
          int col = job % panels * 16 + lane;
          size_t stride = size_t(width) * blocks;
          size_t base = size_t(expert) * outputs * stride + size_t(col - lane) * blocks + lane;
          auto a = x + size_t(R == 1 && Gate ? 0 : first) * k;
          const auto weights = [&] {
            if constexpr (Qwen) return stream_weights(w);
            else return w;
          }();
          Vec<float, R> g = {}, u = {};
          for (int block = part; block < blocks; block += groups) {
            auto av = load_a<R>(a, live, k, 0, block, lane);
            size_t idx = base + size_t(block) * 16;
            accumulate<BF, R>(g, av, Words(weights[idx]), s[idx]);
            if constexpr (Gate)
              accumulate<BF, R>(u, av, Words(weights[idx + stride]), s[idx + stride]);
          }
          if (groups == 1) {
#pragma unroll
            for (int r = 0; r < R; ++r)
              if (r < live) store<BF, Gate>(y, (first + r) * width + col, g[r], u[r]);
            return;
          }
#pragma unroll
          for (int r = 0; r < R; ++r) {
            int p = r * threads + part * 16 + lane;
            partial[p] = g[r];
            if constexpr (Gate) partial[p + R * threads] = u[r];
          }
          sycl::group_barrier(item.get_group());
          for (int r = part; r < live; r += groups) {
            float gate = 0, up = 0;
            for (int j = 0; j < groups; ++j) {
              int p = r * threads + j * 16 + lane;
              gate += partial[p];
              if constexpr (Gate) up += partial[p + R * threads];
            }
            store<BF, Gate>(y, (first + r) * width + col, gate, up);
          }
        }});
  });
}

template<bool BF, bool Gate>
void project(sycl::queue &q, const uint16_t *x, const Words *w, const uint8_t *s,
             void *y, const int *meta, const int64_t *ids, int e, int cap,
             int width, int k, int r, bool match_decode) {
  if constexpr (BF) {
    if ((match_decode || cap == 8) && width == (Gate ? 768 : 2048) && k == (Gate ? 2048 : 768)) {
      if (r == 1) return projection<BF, Gate, 1, true>(q,x,w,s,y,meta,ids,e,cap,width,k,match_decode);
      if (r == 8) return projection<BF, Gate, 8, true>(q,x,w,s,y,meta,ids,e,cap,width,k,match_decode);
    }
  }
  if (r == 1) projection<BF, Gate, 1>(q,x,w,s,y,meta,ids,e,cap,width,k,match_decode);
  else if (r == 8) projection<BF, Gate, 8>(q,x,w,s,y,meta,ids,e,cap,width,k,match_decode);
  else projection<BF, Gate, 16>(q,x,w,s,y,meta,ids,e,cap,width,k,match_decode);
}
}  // namespace

void dynamic_route(sycl::queue &q, const uint16_t *x, const int64_t *ids,
                   const float *coeff, const Words *w1, const uint8_t *s1,
                   const Words *w2, const uint8_t *s2, int *meta, uint16_t *a,
                   uint16_t *z, float *down, float *y, int b, int e, int h,
                   int inter, int cap, int r, bool bf, bool match_decode) {
  const int *inverse = meta + 1 + 3 * cap;
  if (b != 1) {
    routes(q, ids, meta, e, b * 8, cap, r);
    q.parallel_for<Gather>(sycl::range<1>(size_t(b) * h), [=](sycl::id<1> id) {
      using Chunk = Vec<uint16_t, 8>;
      int j = id[0] / (h / 8);
      int col = id[0] % (h / 8);
      reinterpret_cast<Chunk *>(a)[inverse[j] * (h / 8) + col] =
          reinterpret_cast<const Chunk *>(x)[(j / 8) * (h / 8) + col];
    });
  }
  if (bf) {
    project<true, true>(q,a,w1,s1,z,meta,ids,e,cap,inter,h,r,match_decode);
    project<true, false>(q,z,w2,s2,down,meta,ids,e,cap,h,inter,r,match_decode);
  } else {
    project<false, true>(q,a,w1,s1,z,meta,ids,e,cap,inter,h,r,match_decode);
    project<false, false>(q,z,w2,s2,down,meta,ids,e,cap,h,inter,r,match_decode);
  }
  q.parallel_for<Combine>(sycl::range<1>(size_t(b) * h), [=](sycl::id<1> id) {
    int token = id[0] / h, col = id[0] % h;
    float sum = 0;
    bool valid = true;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int index = token * 8 + j;
      valid &= uint64_t(ids[index]) < uint64_t(e);
      int row = b == 1 ? j : inverse[index];
      sum += coeff[index] * down[row * h + col];
    }
    y[id[0]] = valid ? sum : sycl::bit_cast<float>(0x7fc00000u);
  });
}
