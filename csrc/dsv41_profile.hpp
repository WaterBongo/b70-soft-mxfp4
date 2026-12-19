#pragma once
// Included only by the out-of-tree X-ray build. One PTI clock for host and GPU.
#include <cstdint>
extern "C" std::uint64_t xray_now();
extern "C" void xray_host(const char *, std::uint64_t, std::uint64_t);
namespace xray {
struct Scope {
  const char *name;
  std::uint64_t bytes;
  std::uint64_t start = xray_now();
  ~Scope() { xray_host(name, bytes, start); }
};
}
