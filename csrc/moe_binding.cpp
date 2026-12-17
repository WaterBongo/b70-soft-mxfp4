#include <pybind11/pybind11.h>
#include "moe.h"

decltype(grouped) grouped_bucketed;
PYBIND11_MODULE(_native, mod) {
    auto bind = [&](const char *name, decltype(&grouped) fn) {
      mod.def(name, [fn](uintptr_t queue, uintptr_t x, uintptr_t w, uintptr_t s,
                     uintptr_t y, uintptr_t meta, uintptr_t scratch, int m,
                     int n, int k, int tiles, int mode, bool bf, bool fused) {
        auto &q = *reinterpret_cast<sycl::queue *>(queue);
        if (!q.is_in_order()) throw std::runtime_error("expected in-order XPU queue");
        fn(q, reinterpret_cast<const uint16_t *>(x),
                reinterpret_cast<const uint8_t *>(w), reinterpret_cast<const uint8_t *>(s),
                reinterpret_cast<void *>(y), reinterpret_cast<int *>(meta),
                reinterpret_cast<int *>(scratch), m, n, k, tiles, mode, bf, fused);
      });
    };
    bind("run", &grouped);
    bind("run_bucketed", &grouped_bucketed);
}
