// Nontimed Level Zero launch diagnostics. Capture the loaded kernel's metadata.
#include <level_zero/layers/zel_tracing_api.h>
#include <level_zero/layers/zel_tracing_register_cb.h>
#include <cstdio>
#include <vector>

namespace {
zel_tracer_handle_t tracer = nullptr;
uintptr_t host_start = 0, host_end = 0;
template <typename Params>
void ZE_APICALL copied(Params *args, ze_result_t status, void *, void **) {
    if (status != ZE_RESULT_SUCCESS) return;
    auto source = reinterpret_cast<uintptr_t>(*args->psrcptr);
    auto bytes = *args->psize;
    bool payload = source >= host_start && source < host_end;
    std::fprintf(stderr, "ZE_COPY bytes=%zu weight=%d offset=%zu\n",
                 bytes, int(payload), payload ? size_t(source-host_start) : 0);
}
template <typename Params>
void ZE_APICALL launched(Params *args, ze_result_t status, void *, void **) {
    if (status != ZE_RESULT_SUCCESS) return;
    const auto kernel = *args->phKernel;
    ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    size_t size = 0;
    if (zeKernelGetProperties(kernel, &props) != ZE_RESULT_SUCCESS ||
        zeKernelGetName(kernel, &size, nullptr) != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "ZE_METADATA unavailable\n");
        return;
    }
    std::vector<char> name(size);
    if (zeKernelGetName(kernel, &size, name.data()) != ZE_RESULT_SUCCESS) return;
    std::fprintf(stderr, "ZE_METADATA spill=%u private=%u local=%u simd=%u name=%s\n",
                 props.spillMemSize, props.privateMemSize, props.localMemSize,
                 props.maxSubgroupSize, name.data());
}
}

extern "C" unsigned start(uintptr_t host, size_t size) {
    host_start = host;
    host_end = host + size;
    const zel_tracer_desc_t desc{ZEL_STRUCTURE_TYPE_TRACER_DESC, nullptr, &tracer};
    if (auto r = zelTracerCreate(&desc, &tracer)) return r;
    if (auto r = zelTracerCommandListAppendLaunchKernelRegisterCallback(
            tracer, ZEL_REGISTER_EPILOGUE, launched)) return r;
    if (auto r = zelTracerCommandListAppendLaunchKernelWithParametersRegisterCallback(
            tracer, ZEL_REGISTER_EPILOGUE, launched)) return r;
    if (auto r = zelTracerCommandListAppendLaunchKernelWithArgumentsRegisterCallback(
            tracer, ZEL_REGISTER_EPILOGUE, launched)) return r;
    if (auto r = zelTracerCommandListAppendMemoryCopyRegisterCallback(
            tracer, ZEL_REGISTER_EPILOGUE, copied)) return r;
    if (auto r = zelTracerCommandListAppendMemoryCopyWithParametersRegisterCallback(
            tracer, ZEL_REGISTER_EPILOGUE, copied)) return r;
    return zelTracerSetEnabled(tracer, true);
}
extern "C" unsigned stop() {
    if (auto r = zelTracerSetEnabled(tracer, false)) return r;
    return zelTracerDestroy(tracer);
}
