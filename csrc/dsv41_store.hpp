#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

namespace dsv {

struct Entry {
  int expert; // layer-local id
  int slot;   // index in Store::device(), -1 if running a CPU cold expert
};
struct Plan {
  std::vector<Entry> hot, warm, cold;
};
struct HostExpert {
  const uint8_t *weights; // w1, w2, w3 striped as for the device
  const uint8_t *scales;  // s1, s2, s3
};

class Store {
public:
  using Rows = std::vector<std::vector<int64_t>>;
  // Pass the three objects returned by storage.layout(), then model dimensions.
  // The compute queue must be in order and outlive this store. One caller.
  Store(const std::vector<std::string> &files, const Rows &experts, const Rows &engrams, int hidden,
        int inter, int n_experts, int vslots, int hslots, sycl::queue &compute);
  ~Store();
  Store(const Store &) = delete;
  Store &operator=(const Store &) = delete;

  // Slot order is w1,w2,w3,s1,s2,s3 with stride 3*H*I*17/32.
  // Both caches stripe weight planes as [N/16,K/32,16,16 bytes].
  // E8M0 scales and the on-disk checkpoint keep their original layout.
  uint8_t *device() const;
  // Request distinct ids from one layer. The caller has consumed router output on
  // the CPU, so all previous expert compute is complete. Hot slots are ready now.
  // Invariant-test mode: call prime(0 or 1) ONCE before inference, then pass the
  // same tier here. Force 2 always refetches. Use -1 for the adaptive policy.
  Plan begin(int layer, const std::vector<int> &ids, int force = -1, bool cpu_cold = false);
  // Optional decode wait. The first n entries of plan.warm can be consumed
  // on return while later DMA proceeds. Still call ready_warm to close the wave.
  void ready_prefix(size_t n);
  void ready_warm(); // call before computing warm, even when warm is empty
  void ready_cold(); // call before cold (or CPU pointers), even on all-hot
  HostExpert host(int layer, int expert) const; // cold bytes valid until next begin
  void prime(int tier); // fixture only, requires room for all experts at the chosen tier

  // Synchronous direct reads to user-owned contiguous CPU [R,256] and [R,8] buffers.
  void engram(int layer, const std::vector<int64_t> &rows, uint8_t *q, uint8_t *scales);
  // [tier0, tier1, tier2, NVMe expert bytes, H2D expert bytes,
  //  Engram rows, NVMe Engram bytes, anonymous host bytes, device bytes, pinned DMA bytes]
  std::vector<uint64_t> stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};
} // namespace dsv
