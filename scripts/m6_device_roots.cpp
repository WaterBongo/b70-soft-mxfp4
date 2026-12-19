// Independent probe, built outside the inference extension. Use the production
// reciprocal-root expression and SYCL modes on caller-provided FP32 tensors.
#include "dpas.hpp"
#include "dsv41_reduce.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <memory>
#include <stdexcept>

namespace py = pybind11;
using Tensor = py::array_t<float, py::array::c_style>;
template <bool Reciprocal> class M6RootProbe;

class Probe {
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};

public:
  std::string name() const { return q.get_device().get_info<sycl::info::device::name>(); }

  template <bool Reciprocal> Tensor evaluate(const Tensor &x) {
    if (x.ndim() != 1 || x.size() <= 0)
      throw std::invalid_argument("expected a nonempty FP32 vector");
    const size_t count = size_t(x.size());
    Tensor result(x.size());
    auto release = [&](float *p) { sycl::free(p, q); };
    std::unique_ptr<float, decltype(release)> data(sycl::malloc_device<float>(count, q), release);
    if (!data)
      throw std::bad_alloc();
    auto *p = data.get();
    q.copy(x.data(), p, count).wait_and_throw();
    q.parallel_for<M6RootProbe<Reciprocal>>(
         sycl::nd_range<1>(((count + 127) / 128) * 128, 128),
         SmallGRF{[=](sycl::nd_item<1> item) {
           const size_t i = item.get_group(0) * 128 + item.get_local_id(0);
           if (i < count)
             p[i] = Reciprocal ? dsv::inv_sqrt(p[i]) : sycl::sqrt(p[i]);
         }})
        .wait_and_throw();
    q.copy(p, result.mutable_data(), count).wait_and_throw();
    return result;
  }
};

PYBIND11_MODULE(_m6_roots, m) {
  py::class_<Probe>(m, "Probe")
      .def(py::init<>())
      .def_property_readonly("name", &Probe::name)
      .def("sqrt", &Probe::evaluate<false>)
      .def("inv_sqrt", &Probe::evaluate<true>);
}
