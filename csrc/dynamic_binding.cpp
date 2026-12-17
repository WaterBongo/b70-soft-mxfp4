#include <pybind11/pybind11.h>
#include <sycl/sycl.hpp>

using Words = uint32_t __attribute__((ext_vector_type(4)));
void dynamic_route(sycl::queue &, const uint16_t *, const int64_t *, const float *,
                   const Words *, const uint8_t *, const Words *, const uint8_t *,
                   int *, uint16_t *, uint16_t *, float *, float *,
                   int, int, int, int, int, int, bool, bool);

PYBIND11_MODULE(_dynamic, mod) {
  mod.def("run", [](uintptr_t queue, uintptr_t x, uintptr_t ids, uintptr_t coeff,
                    uintptr_t w1, uintptr_t s1, uintptr_t w2, uintptr_t s2,
                    uintptr_t meta, uintptr_t a, uintptr_t z, uintptr_t d, uintptr_t y,
                    int b, int e, int h, int inter, int cap, int rows, bool bf, pybind11::args options) {
    if (options.size() > 1) throw std::runtime_error("unexpected route options");
    bool match = options.size() && options[0].cast<bool>();
    auto &q = *reinterpret_cast<sycl::queue *>(queue);
    if (!q.is_in_order()) throw std::runtime_error("expected an in-order XPU queue");
    dynamic_route(q, reinterpret_cast<const uint16_t *>(x),
                  reinterpret_cast<const int64_t *>(ids), reinterpret_cast<const float *>(coeff),
                  reinterpret_cast<const Words *>(w1), reinterpret_cast<const uint8_t *>(s1),
                  reinterpret_cast<const Words *>(w2), reinterpret_cast<const uint8_t *>(s2),
                  reinterpret_cast<int *>(meta), reinterpret_cast<uint16_t *>(a),
                  reinterpret_cast<uint16_t *>(z), reinterpret_cast<float *>(d),
                  reinterpret_cast<float *>(y), b, e, h, inter, cap, rows, bf, match);
  });
}
