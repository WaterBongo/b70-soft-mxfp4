// Passive PTI view collector for a single instrumented run. Timestamp units are ns.
#include "dsv41_profile.hpp"
#include <pti/pti_view.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace {
struct Row {
  char kind;
  std::uint64_t start, end, append, size;
  std::uint32_t engine;
  std::string name;
};
std::mutex guard;
std::vector<Row> rows;
std::atomic<int> errors{0};
bool gpu = false;
constexpr auto kernels = PTI_VIEW_DEVICE_GPU_KERNEL;
constexpr auto copies = PTI_VIEW_DEVICE_GPU_MEM_COPY;
void request(unsigned char **ptr, size_t *n) {
  *n = 2 << 20;
  *ptr = static_cast<unsigned char *>(std::malloc(*n));
  if (!*ptr) std::abort();
}
template <class T> void device(char kind, T *r, std::uint64_t bytes) {
  if (!r->_start_timestamp || r->_end_timestamp <= r->_start_timestamp) ++errors;
  rows.push_back({kind, r->_start_timestamp, r->_end_timestamp, r->_append_timestamp,
                  bytes, r->_engine_ordinal, r->_name ? r->_name : "unknown"});
}
void complete(unsigned char *ptr, size_t, size_t used) {
  std::lock_guard lock(guard);
  pti_view_record_base *base = nullptr;
  while (used) {
    auto rc = ptiViewGetNextRecord(ptr, used, &base);
    if (rc == PTI_STATUS_END_OF_BUFFER) break;
    if (rc != PTI_SUCCESS) { ++errors; break; }
    if (base->_view_kind == kernels)
      device('K', reinterpret_cast<pti_view_record_kernel_v2 *>(base), 0);
    else if (base->_view_kind == copies) {
      auto r = reinterpret_cast<pti_view_record_memory_copy_v2 *>(base);
      device('M', r, r->_bytes);
    }
  }
  std::free(ptr);
}
}
extern "C" std::uint64_t xray_now() { return ptiViewGetTimestamp(); }
extern "C" void xray_host(const char *name, std::uint64_t bytes, std::uint64_t start) {
  auto end = xray_now();
  std::lock_guard lock(guard);
  rows.push_back({'H', start, end, 0, bytes, 0, name});
}
extern "C" int xray_start(int enable) {
  rows.reserve(1 << 18);
  gpu = enable;
  if (!gpu) return 0;
  if (auto rc = ptiViewSetCallbacks(request, complete)) return rc;
  if (auto rc = ptiViewEnable(kernels)) return rc;
  return ptiViewEnable(copies);
}
extern "C" int xray_stop(const char *file) {
  if (gpu) {
    if (auto rc = ptiViewDisable(kernels)) return rc;
    if (auto rc = ptiViewDisable(copies)) return rc;
    if (auto rc = ptiFlushAllViews()) return rc;
  }
  std::lock_guard lock(guard);
  auto f = std::fopen(file, "wx");
  if (!f) return -1;
  std::fprintf(f, "kind\tstart\tend\tappend\tsize\tengine\tname\n");
  for (auto &r : rows)
    std::fprintf(f, "%c\t%lu\t%lu\t%lu\t%lu\t%u\t%s\n", r.kind, r.start, r.end,
                 r.append, r.size, r.engine, r.name.c_str());
  if (std::fclose(f)) return -2;
  return -errors.load();
}
