#include <pybind11/pybind11.h>
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <stdexcept>
#include <vector>

namespace {
constexpr auto l0 = sycl::backend::ext_oneapi_level_zero;

void check(ze_result_t status, const char *what) {
  if (status != ZE_RESULT_SUCCESS)
    throw std::runtime_error(std::string(what) + " failed with Level Zero status "
                             + std::to_string(static_cast<unsigned>(status)));
}

// Import a copy-only immediate list in the existing PyTorch context. Keep
// profiling tags, event dependencies and DMA on the very same in-order list.
class CopyQueue {
 public:
  explicit CopyQueue(uintptr_t compute) {
    auto &ref = *reinterpret_cast<sycl::queue *>(compute);
    auto context = ref.get_context();
    auto device = ref.get_device();
    auto native_device = sycl::get_native<l0>(device);
    auto native_context = sycl::get_native<l0>(context);
    uint32_t groups = 0;
    check(zeDeviceGetCommandQueueGroupProperties(native_device, &groups, nullptr),
          "enumerate engine groups");
    std::vector<ze_command_queue_group_properties_t> props(
        groups, {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
    check(zeDeviceGetCommandQueueGroupProperties(native_device, &groups, props.data()),
          "read engine groups");
    for (; ordinal < groups; ++ordinal) {
      auto flags = props[ordinal].flags;
      if (props[ordinal].numQueues && (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY)
          && !(flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) break;
    }
    if (ordinal == groups)
      throw std::runtime_error("no dedicated Level Zero copy engine on this XPU");

    ze_command_queue_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    desc.ordinal = ordinal;
    desc.index = 0;
    desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ze_command_list_handle_t list = nullptr;
    check(zeCommandListCreateImmediate(native_context, native_device, &desc, &list),
          "create immediate copy list");
    sycl::backend_input_t<l0, sycl::queue> input{
        list, device, sycl::ext::oneapi::level_zero::ownership::transfer,
        sycl::property_list{sycl::property::queue::in_order{}}};
    queue = std::make_unique<sycl::queue>(sycl::make_queue<l0>(input, context));
    auto native = sycl::get_native<l0>(*queue);
    auto *imported = std::get_if<ze_command_list_handle_t>(&native);
    if (!imported || *imported != list || !queue->is_in_order())
      throw std::runtime_error("SYCL did not preserve the native in-order copy list");
  }

  uintptr_t ptr() const { return reinterpret_cast<uintptr_t>(queue.get()); }
  uint32_t ordinal = 0;
 private:
  std::unique_ptr<sycl::queue> queue;
};
}  // namespace

PYBIND11_MODULE(_copy_queue, m) {
  pybind11::class_<CopyQueue>(m, "CopyQueue")
      .def(pybind11::init<uintptr_t>())
      .def_property_readonly("ptr", &CopyQueue::ptr)
      .def_readonly("ordinal", &CopyQueue::ordinal);
}
