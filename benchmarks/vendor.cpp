// Dense vendor baselines only. The caller owns the XPU tensors and stream
// through the final synchronize. No repacking, host copies, or private queue.
#include <pybind11/pybind11.h>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <oneapi/mkl/blas.hpp>
#include <cstdint>
#include <unordered_map>

namespace py = pybind11;
namespace mkl = oneapi::mkl;
namespace interop = dnnl::sycl_interop;

static py::cpp_function bind_gemm(std::uintptr_t queue, std::uintptr_t a,
                                  std::uintptr_t b, std::uintptr_t c,
                                  int m, int n, int k, bool use_mkl, bool s8) {
    auto q = *reinterpret_cast<sycl::queue *>(queue);
    if (!q.is_in_order())
        throw std::invalid_argument("baseline requires an in-order XPU queue");

    if (use_mkl) {
        if (s8) throw std::invalid_argument("expected BF16 for oneMKL");
        using bf = mkl::bfloat16;
        return py::cpp_function([=]() mutable {
            mkl::blas::row_major::gemm(q, mkl::transpose::nontrans, mkl::transpose::nontrans,
                                       m, n, k, 1.0f, reinterpret_cast<const bf *>(a), k,
                                       reinterpret_cast<const bf *>(b), n,
                                       0.0f, reinterpret_cast<bf *>(c), n);
        });
    }

    using namespace dnnl;
    using dt = memory::data_type;
    using tag = memory::format_tag;
    auto eng = interop::make_engine(q.get_device(), q.get_context());
    auto strm = interop::make_stream(eng, q);
    auto src_type = s8 ? dt::s8 : dt::bf16;
    auto dst_type = s8 ? dt::s32 : dt::bf16;
    auto src = memory::desc({m, k}, src_type, tag::ab);
    auto wei = memory::desc({k, n}, src_type, tag::ab);
    auto dst = memory::desc({m, n}, dst_type, tag::ab);
    auto op = matmul(matmul::primitive_desc(eng, src, wei, dst));
    auto wrap = [&](const memory::desc &desc, std::uintptr_t data) {
        return interop::make_memory(desc, eng, interop::memory_kind::usm,
                                    reinterpret_cast<void *>(data));
    };
    std::unordered_map<int, memory> args{{DNNL_ARG_SRC, wrap(src, a)},
                                         {DNNL_ARG_WEIGHTS, wrap(wei, b)},
                                         {DNNL_ARG_DST, wrap(dst, c)}};
    return py::cpp_function([=]() mutable { op.execute(strm, args); });
}

PYBIND11_MODULE(_vendor, mod) {
    mod.def("bind_gemm", &bind_gemm);
    const auto *v = dnnl_version();
    mod.attr("dnnl_version") = py::make_tuple(v->major, v->minor, v->patch);
}
