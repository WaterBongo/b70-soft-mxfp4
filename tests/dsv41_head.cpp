// Benchmark the linked production head on one BF16 row. Exclude uploads,
// panel packing, warmup and the readback from synchronized wall times.
#include "dsv41_ops.hpp"
#include <chrono>
#include <cstdio>

extern "C" int measure_head(const uint16_t *weights, const uint16_t *input, float *output,
                            double *seconds, int count) {
  constexpr int n = 129280, k = 5120;
  using Clock = std::chrono::steady_clock;
  try {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    auto allocate = [&]<typename T>(size_t len) {
      auto p = sycl::malloc_device<T>(len, q);
      if (!p)
        throw std::bad_alloc();
      return p;
    };
    auto x = allocate.operator()<uint16_t>(k);
    auto raw = allocate.operator()<uint16_t>(size_t(n) * k);
    auto packed = allocate.operator()<uint16_t>(size_t(n) * k);
    auto y = allocate.operator()<float>(n);
    q.memcpy(x, input, k * sizeof(uint16_t));
    q.memcpy(raw, weights, size_t(n) * k * sizeof(uint16_t));
    dsv::pack(q, raw, packed, n, k, false);
    q.wait_and_throw();
    sycl::free(raw, q);
    const dsv::Weight head{packed, nullptr, n, k, nullptr};
    for (int i = count ? -8 : -1; i < count; ++i) {
      const auto start = Clock::now();
      dsv::head(q, x, head, y, 1);
      q.wait_and_throw();
      if (i >= 0)
        seconds[i] = std::chrono::duration<double>(Clock::now() - start).count();
    }
    q.memcpy(output, y, n * sizeof(float)).wait_and_throw();
    sycl::free(x, q);
    sycl::free(y, q);
    sycl::free(packed, q);
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "head benchmark failed: %s\n", ex.what());
    return 1;
  }
}
