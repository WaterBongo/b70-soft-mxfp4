#include <pybind11/pybind11.h>
#include "mxfp8.h"

PYBIND11_MODULE(_mxfp8, mod) {
  mod.def("run", [](uintptr_t queue, uintptr_t x, uintptr_t weights, uintptr_t scales,
                    uintptr_t out, int m, int n, int k) {
    auto &q = *reinterpret_cast<sycl::queue *>(queue);
    if (!q.is_in_order()) throw std::runtime_error("expected an in-order XPU queue");
    mxfp8(q, reinterpret_cast<const uint16_t *>(x), reinterpret_cast<const uint8_t *>(weights),
          reinterpret_cast<const uint8_t *>(scales), reinterpret_cast<uint16_t *>(out), m, n, k);
  });
}
