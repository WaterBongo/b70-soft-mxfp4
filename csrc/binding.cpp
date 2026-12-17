// Compile the host bridge separately so device compilation never sees ATen.
#include <ATen/ops/empty.h>
#include <c10/xpu/XPUStream.h>
#include <torch/csrc/utils/pybind.h>
#include <sycl/sycl.hpp>

void MXFP4_ENTRYPOINT(sycl::queue&, const void*, const uint8_t*, const uint8_t*, void*,
        int, int, int, int);

static at::Tensor gemm(const at::Tensor& a, const at::Tensor& w, const at::Tensor& s,
                       at::Tensor supplied) {
    TORCH_CHECK(a.is_xpu() && a.device() == w.device() && a.device() == s.device(),
                "inputs must be on the same XPU");
    TORCH_CHECK(a.dim() == 2 && w.dim() == 4 && s.dim() == 3 &&
                a.is_contiguous() && w.is_contiguous() && s.is_contiguous(),
                "expected contiguous A and repacked weights/scales");
    const auto m = a.size(0), k = a.size(1), n = w.size(0) * 16;
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && k % 32 == 0 && w.size(1) == k/32 &&
                w.size(2) == 16 && w.size(3) == 16 && w.sizes().slice(0, 3) == s.sizes(),
                "bad packed shape or incompatible K");
    TORCH_CHECK(w.numel() <= INT32_MAX && a.numel() <= INT32_MAX && m*n <= INT32_MAX,
                "tile indices exceed 32 bits");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) % 16) == 0 &&
                (reinterpret_cast<uintptr_t>(a.data_ptr()) % 64) == 0,
                "weights require 16-byte alignment and A requires 64-byte alignment");
#ifdef W4A8
    TORCH_CHECK(a.scalar_type() == at::kChar, "expected signed INT8 activations");
    auto out = at::empty({m, n}, a.options().dtype(at::kFloat));
#else
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 || a.scalar_type() == at::kHalf,
                "expected BF16 or FP16 activations");
    at::Tensor out;
    if (supplied.defined()) {
        TORCH_CHECK(supplied.device() == a.device() && supplied.scalar_type() == a.scalar_type()
                    && supplied.is_contiguous() && supplied.dim() == 2
                    && supplied.size(0) == m && supplied.size(1) == n
                    && !supplied.requires_grad() && !supplied.is_neg(),
                    "out must be contiguous [M,N] on A's device and dtype without autograd");
        auto start = reinterpret_cast<uintptr_t>(supplied.data_ptr());
        for (auto t : {&a, &w, &s}) {
            auto other = reinterpret_cast<uintptr_t>(t->data_ptr());
            TORCH_CHECK(start + supplied.nbytes() <= other || other + t->nbytes() <= start,
                        "out must not overlap A, weights or scales");
        }
        out = supplied;
        out.unsafeGetTensorImpl()->bump_version();
    } else {
        out = at::empty({m, n}, a.options());
    }
#endif
    auto& queue = c10::xpu::getCurrentXPUStream(a.get_device()).queue();
    MXFP4_ENTRYPOINT(queue, a.data_ptr(), w.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(),
       out.data_ptr(), m, n, k, a.scalar_type() == at::kHalf);
    return out;
}

PYBIND11_MODULE(MODULE_NAME, module) {
    module.def("gemm", [](const at::Tensor &a, const at::Tensor &w, const at::Tensor &s) {
        return gemm(a, w, s, {});
    });
#ifndef W4A8
    module.def("gemm_out", &gemm);
#endif
}
