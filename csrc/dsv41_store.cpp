#include "dsv41_store.hpp"
#include "dsv41_direct.hpp"

#include <array>
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#endif
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <list>
#include <mutex>
#include <span>
#include <thread>
#include <barrier>
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

namespace dsv {
namespace {
void require(bool ok, const char *msg) {
  if (!ok)
    throw std::invalid_argument(msg);
}

// Xe host USM cannot be pinned again by Linux direct I/O. Importing a
// 96 GiB userptr can exhaust the kernel's GPU mapping budget. Keep direct
// I/O destinations in anonymous pages, and DMA through two pinned windows.
// An independent copy thread owns the BCS list and both staging windows.
struct Arena {
  enum Kind { Host, Pinned, Device };
  Kind kind;
  sycl::context context;
  uint8_t *data;
  size_t bytes;

  Arena(sycl::queue &q, Kind which, size_t stride, int count)
      : kind(which), context(q.get_context()) {
    require(stride > 0 && count > 0 && stride <= SIZE_MAX / count, "invalid arena size");
    bytes = stride * count;
    if (kind == Host) {
      void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED)
        io::error("mmap expert bank");
      madvise(p, bytes, MADV_HUGEPAGE);
      data = static_cast<uint8_t *>(p);
    } else {
      auto alloc = kind == Device ? sycl::aligned_alloc_device(io::page, bytes, q)
                                  : sycl::aligned_alloc_host(io::page, bytes, q);
      data = static_cast<uint8_t *>(alloc);
      if (!data)
        throw std::bad_alloc();
    }
  }
  Arena(const Arena &) = delete;
  ~Arena() {
    if (kind == Host)
      munmap(data, bytes);
    else
      sycl::free(data, context);
  }
};

// Direct reads land in the host slot at file-aligned displacements. On
// ingest, use the pinned window as scratch for one in-place permutation.
// The scales follow the packed weights in RAM, so every subsequent warm hit
// is a contiguous copy. Slot count, aligned extents and ring depth stay fixed.
struct Stage {
  uint8_t *slot;
  const uint8_t *raw_scales;
};

// Warm DMA windows are aligned and immediately consumed by the copy
// engine, never reread by this worker. Bypass cache write allocation on
// full lines and publish the streaming stores before the worker barrier.
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
__attribute__((target("avx2")))
void stream_to_dma(uint8_t *dst, const uint8_t *src, size_t bytes) {
  for (size_t j = 0; j < bytes; j += 64) {
    if (j + 2048 < bytes)
      __builtin_prefetch(src + j + 2048);
    auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + j));
    auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + j + 32));
    _mm256_stream_si256(reinterpret_cast<__m256i *>(dst + j), a);
    _mm256_stream_si256(reinterpret_cast<__m256i *>(dst + j + 32), b);
  }
  _mm_sfence();
}
#endif

void copy_to_dma(uint8_t *dst, const uint8_t *src, size_t bytes) {
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
  if (__builtin_cpu_supports("avx2") && bytes >= 65536 &&
      ((reinterpret_cast<uintptr_t>(dst) | bytes) & 63) == 0) {
    stream_to_dma(dst, src, bytes);
    return;
  }
#endif
  std::memcpy(dst, src, bytes);
}

class Pack {
public:
  enum Op { Stripe, Warm };

private:
  static constexpr int threads = 12;
  std::barrier<> barrier_{threads};
  std::array<std::thread, threads - 1> workers_;
  std::span<const Stage> slots_;
  uint8_t *window_ = nullptr;
  size_t offset_ = 0, bytes_ = 0;
  size_t hidden_, intermediate_, weights_, scales_;
  Op op_ = Stripe;

  void stripe(size_t n, const Stage &src, uint8_t *out) const {
    if (!n) {
      // File displacements differ, so these regions may overlap. Neither
      // spans any weight bytes. Assign the move to just one worker.
      std::memmove(src.slot + weights_, src.raw_scales, scales_);
      std::memcpy(out + weights_, src.slot + weights_, scales_);
      return;
    }
    // The copy thread moves the scales while the other workers
    // transform weights. Neither operation touches the other's bytes.
    --n;
    // Assign whole groups of 16 adjacent channels to individual workers.
    size_t plane = scales_ / 3;
    for (int p = 0; p < 3; ++p) {
      size_t blocks = (p == 1 ? intermediate_ : hidden_) / 32;
      size_t groups = plane / (16 * blocks);
      size_t start = groups * n / (threads - 1);
      size_t end = groups * (n + 1) / (threads - 1);
      for (size_t g = start; g < end; ++g) {
        size_t row = p * plane + g * blocks * 16;
        auto *w = src.slot + row * 16;
        auto *dst = out + row * 16;
        for (size_t k = 0; k < blocks; ++k) {
#pragma unroll
          for (int col = 0; col < 16; ++col)
            std::memcpy(dst + (k * 16 + col) * 16, w + (col * blocks + k) * 16, 16);
        }
        // Each worker owns both the input and output of this complete
        // 16-channel group. Retain its packed bytes while still cache-hot.
        std::memcpy(w, dst, blocks * 16 * 16);
      }
    }
  }

  void stage(size_t n) const {
    for (size_t i = 0; i < slots_.size(); ++i) {
      auto *buf = window_ + i * (weights_ + scales_);
      const auto &slot = slots_[i];
      if (op_ == Stripe) {
        stripe(n, slot, buf);
      } else {
        size_t first = offset_ + bytes_ * n / threads;
        size_t count = bytes_ * (n + 1) / threads - bytes_ * n / threads;
        copy_to_dma(buf + first, slot.slot + first, count);
      }
    }
  }
  void halt() {
    window_ = nullptr;
    for (auto &t : workers_)
      if (!t.joinable())
        barrier_.arrive_and_drop();
    barrier_.arrive_and_wait();
    for (auto &t : workers_)
      if (t.joinable())
        t.join();
  }

public:
  Pack(int h, int inter)
      : hidden_(h), intermediate_(inter), weights_(3ull * h * inter / 2),
        scales_(3ull * h * inter / 32) {
    try {
      for (size_t i = 0; i < workers_.size(); ++i)
        workers_[i] = std::thread([this, i] {
          for (;;) {
            barrier_.arrive_and_wait();
            if (!window_)
              return;
            stage(i + 1);
            barrier_.arrive_and_wait();
          }
        });
    } catch (...) {
      halt();
      throw;
    }
  }
  ~Pack() { halt(); }
  void run(Op op, uint8_t *window, std::span<const Stage> slots, size_t offset, size_t bytes) {
    op_ = op;
    window_ = window;
    slots_ = slots;
    offset_ = offset;
    bytes_ = bytes;
    barrier_.arrive_and_wait();
    stage(0);
    barrier_.arrive_and_wait();
  }
};

// Same dedicated copy-only engine selection as csrc/copy_queue.cpp.
// The native list stays in the compute context. Its writes must complete
// before the corresponding expert can be consumed on the compute queue.
class Copies {
  ze_command_list_handle_t list_{};
  static void check(ze_result_t rc) {
    if (rc != ZE_RESULT_SUCCESS)
      throw std::runtime_error("Level Zero expert DMA status " + std::to_string(uint32_t(rc)));
  }

public:
  explicit Copies(sycl::queue &compute) {
    constexpr auto api = sycl::backend::ext_oneapi_level_zero;
    auto device = sycl::get_native<api>(compute.get_device());
    auto context = sycl::get_native<api>(compute.get_context());
    uint32_t n = 0;
    check(zeDeviceGetCommandQueueGroupProperties(device, &n, nullptr));
    std::vector<ze_command_queue_group_properties_t> groups(n);
    for (auto &g : groups)
      g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    check(zeDeviceGetCommandQueueGroupProperties(device, &n, groups.data()));
    for (uint32_t k = 0; k < n; ++k) {
      if (groups[k].numQueues && (groups[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
          !(groups[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
        ze_command_queue_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        desc.ordinal = k;
        desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        check(zeCommandListCreateImmediate(context, device, &desc, &list_));
        return;
      }
    }
    throw std::runtime_error("dedicated Level Zero copy engine unavailable");
  }
  void put(void *dst, const void *src, size_t bytes) {
    check(zeCommandListAppendMemoryCopy(list_, dst, src, bytes, nullptr, 0, nullptr));
  }
  void wait() { check(zeCommandListHostSynchronize(list_, UINT64_MAX)); }
  ~Copies() {
    zeCommandListHostSynchronize(list_, UINT64_MAX);
    zeCommandListDestroy(list_);
  }
};

struct Extent {
  size_t file, w, s, rows;
};

// Three recency lists distinguish new, repeated and frequent accesses.
// New entries go through probation instead of displacing a frequent key.
// Recency still matters: promotion beyond a quota ages the oldest key to
// the next lower class. All current requests are explicitly protected.
struct Bank {
  std::vector<int> slot, owner;
  std::vector<int> tier;
  std::vector<std::list<int>::iterator> link;
  std::array<std::list<int>, 3> recency;
  size_t used = 0;
  Bank(int capacity, int keys)
      : slot(keys, -1), owner(capacity, -1), tier(capacity), link(capacity) {}
  void move(int idx, int level) {
    auto &list = recency[level];
    list.splice(list.begin(), recency[tier[idx]], link[idx]);
    tier[idx] = level;
  }
  void touch(int key) {
    int idx = slot[key];
    move(idx, std::min(tier[idx] + 1, 2));
    if (recency[2].size() > owner.size() / 3)
      move(recency[2].back(), 1);
    if (recency[1].size() + recency[2].size() > 2 * owner.size() / 3)
      move(recency[1].back(), 0);
  }
  int victim(const std::vector<uint8_t> &live) {
    if (used < owner.size()) {
      int idx = used++;
      recency[0].push_front(idx);
      link[idx] = recency[0].begin();
      return idx;
    }
    for (auto &list : recency)
      for (auto it = list.rbegin(); it != list.rend(); ++it)
        if (!live[owner[*it]]) {
          int idx = *it;
          slot[owner[idx]] = -1;
          move(idx, 0);
          return idx;
        }
    throw std::logic_error("cache wave exceeds capacity");
  }
  int allocate(int key, const std::vector<uint8_t> &live) {
    if (slot[key] != -1) {
      touch(key);
      return slot[key];
    }
    int idx = victim(live);
    owner[idx] = key;
    slot[key] = idx;
    return idx;
  }
};

struct Job {
  int key, src, dst;
};
} // namespace

struct Store::Impl {
  sycl::queue &compute;
  int count, layers;
  size_t weights, scales, wspace, hsize;
  std::vector<io::File> files;
  std::vector<Extent> experts, tables;
  std::unique_ptr<Arena> device, host, pinned;
  Copies copy;
  Pack pack;
  io::Ring ring;
  static constexpr size_t eg_group = 128, eg_stride = io::page * 4;
  std::unique_ptr<void, decltype(&free)> eg_pages{
      aligned_alloc(io::page, eg_group * eg_stride), free};
  std::vector<io::Read> eg_batch, expert_batch;
  Bank vram, ram;
  std::vector<uint8_t> live;
  std::vector<uint64_t> counters;
  std::vector<Job> cold, warm;
  int phase = 0;
  static constexpr int group = 12;

  // Direct I/O publishes groups as they complete. Concurrent DMA consumes
  // warm hits first, then cold groups, while the main thread computes hits.
  std::mutex mutex;
  std::condition_variable signal;
  bool reading = false, copying = false, stop = false, warm_ready = false;
  size_t fetched = 0, warm_prefix = 0;
  std::exception_ptr failure;
  std::thread io_worker, dma_worker;

  void read_loop() {
    std::unique_lock lock(mutex);
    while (true) {
      signal.wait(lock, [&] { return reading || stop; });
      if (stop)
        return;
      try {
        while (fetched < cold.size()) {
          auto part = std::span<const Job>(cold).subspan(
              fetched, std::min<size_t>(group, cold.size() - fetched));
          lock.unlock();
          fetch(part);
          lock.lock();
          if (stop)
            return;
          fetched += part.size();
          signal.notify_all();
        }
      } catch (...) {
        if (!lock.owns_lock())
          lock.lock();
        failure = std::current_exception();
      }
      reading = false;
      signal.notify_all();
    }
  }

  void dma_loop() {
    std::unique_lock lock(mutex);
    while (true) {
      signal.wait(lock, [&] { return copying || stop; });
      if (stop)
        return;
      try {
        lock.unlock();
        transfer(warm, false);
        lock.lock();
        warm_ready = true;
        signal.notify_all();
        size_t sent = 0;
        while (sent < cold.size()) {
          signal.wait(lock, [&] { return fetched > sent || failure || stop; });
          if (stop)
            return;
          if (failure)
            break;
          auto part = std::span<const Job>(cold).subspan(sent, fetched - sent);
          lock.unlock();
          transfer(part, true);
          lock.lock();
          sent += part.size();
        }
      } catch (...) {
        if (!lock.owns_lock())
          lock.lock();
        failure = std::current_exception();
      }
      copying = false;
      signal.notify_all();
    }
  }

  Impl(const std::vector<std::string> &names, const Rows &extents, const Rows &engram, int h, int i,
       int e, int vs, int hs, sycl::queue &q)
      : compute(q), count(e), layers(extents.size() / std::max(e, 1)), weights(3ull * h * i / 2),
        scales(3ull * h * i / 32), wspace(io::aligned(weights + io::page - 1)),
        hsize(wspace + io::aligned(scales + io::page - 1)), tables(layers), copy(q), pack(h, i),
        vram(std::max(vs, 0), extents.size()), ram(std::max(hs, 0), extents.size()),
        live(extents.size(), 0), counters(9, 0) {
    if (!eg_pages)
      throw std::bad_alloc();
    eg_batch.reserve(eg_group * 2);
    expert_batch.reserve(group * (2 + (weights + scales) / (1 << 20)));
    require(q.is_in_order(), "expected in-order queue");
    require(h > 0 && i > 0 && h <= 65536 && i <= 65536 && h % 32 == 0 && i % 32 == 0,
            "invalid MXFP4 dimensions");
    require(e > 0 && layers > 0 && extents.size() < INT32_MAX && extents.size() % e == 0 &&
                vs >= e && hs >= e,
            "insufficient expert slots");
    for (const auto &s : names)
      files.emplace_back(s);
    for (const auto &t : extents) {
      require(t.size() == 3, "invalid expert extent");
      auto &f = files.at(t[0]);
      f.check(t[1], weights);
      f.check(t[2], scales);
      experts.push_back({size_t(t[0]), size_t(t[1]), size_t(t[2]), 0});
    }
    for (const auto &t : engram) {
      require(t.size() == 5 && t[0] >= 0 && t[0] < layers && t[4] > 0 && t[4] <= INT32_MAX &&
                  tables[t[0]].rows == 0,
              "invalid Engram extent");
      auto &f = files.at(t[1]);
      f.check(t[2], 256ull * t[4]);
      f.check(t[3], 8ull * t[4]);
      tables[t[0]] = {size_t(t[1]), size_t(t[2]), size_t(t[3]), size_t(t[4])};
    }
    host = std::make_unique<Arena>(q, Arena::Host, hsize, hs);
    device = std::make_unique<Arena>(q, Arena::Device, weights + scales, vs);
    pinned = std::make_unique<Arena>(q, Arena::Pinned, weights + scales, group * 2);
    counters[7] = host->bytes;
    counters[8] = vs * (weights + scales);
    counters.push_back(pinned->bytes);
    io_worker = std::thread(&Impl::read_loop, this);
    try {
      dma_worker = std::thread(&Impl::dma_loop, this);
    } catch (...) {
      shutdown();
      throw;
    }
  }
  ~Impl() { shutdown(); }
  void shutdown() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    signal.notify_all();
    io_worker.join();
    if (dma_worker.joinable())
      dma_worker.join();
    compute.wait();
  }

  int key(int layer, int id) const {
    require(layer >= 0 && layer < layers && id >= 0 && id < count, "invalid expert id");
    return layer * count + id;
  }
  uint8_t *slot_data(int key, int slot) const {
    require(slot >= 0 && ram.owner.at(slot) == key, "expert absent in host bank");
    return host->data + hsize * slot;
  }
  void fetch(std::span<const Job> jobs) {
    auto &batch = expert_batch;
    batch.clear();
    for (auto &j : jobs) {
      auto &x = experts[j.key];
      auto *base = host->data + hsize * j.src;
      counters[3] += io::Ring::append(batch, files[x.file], x.w, weights, base);
      counters[3] += io::Ring::append(batch, files[x.file], x.s, scales, base + wspace);
    }
    ring.read(batch);
  }
  void transfer(std::span<const Job> jobs, bool ingest) {
    if (jobs.empty())
      return;
    const size_t stride = weights + scales;
    std::array<Stage, group> views;
    const bool decode = jobs.size() <= 6;
    const size_t chunk = decode ? 1 : group;
    // Start BCS on a fraction of the first warm expert. Only warm storage
    // has the final linear layout. Keep the rest of the wave in whole slots.
    constexpr size_t first_chunks = 4;
    size_t segments = !ingest && decode && stride >= (4u << 20) ? first_chunks : 1;
    size_t completed = 0;
    bool second = false;
    while (!jobs.empty()) {
      auto part = jobs.first(std::min(chunk, jobs.size()));
      auto slots = std::span<Stage>(views).first(part.size());
      uint8_t *buf = pinned->data + second * group * stride;
      for (size_t i = 0; i < part.size(); ++i) {
        auto *base = slot_data(part[i].key, part[i].src);
        auto &x = experts[part[i].key];
        slots[i] = {base + x.w % io::page, base + wspace + x.s % io::page};
      }
      const size_t bytes = stride / segments;
      const bool upload = part.front().dst >= 0;
      // Disjoint slices stay valid until the next whole-window wait.
      for (size_t seg = 0; seg < segments; ++seg) {
        const size_t offset = seg * bytes;
        pack.run(ingest ? Pack::Stripe : Pack::Warm, buf, slots, offset, bytes);
        if (completed && seg == 0)
          copy.wait();
        if (upload)
          for (size_t i = 0; i < part.size(); ++i)
            copy.put(device->data + part[i].dst * stride + offset, buf + i * stride + offset, bytes);
      }
      if (upload)
        counters[4] += part.size() * stride;
      if (!ingest && decode && completed) {
        // Publish the previous window only after enqueuing the next one.
        {
          std::lock_guard lock(mutex);
          warm_prefix = completed;
        }
        signal.notify_all();
      }
      completed += part.size();
      jobs = jobs.subspan(part.size());
      segments = 1;
      second = !second;
    }
    copy.wait();
  }
};

Store::Store(const std::vector<std::string> &files, const Rows &experts, const Rows &engrams, int h,
             int i, int e, int vs, int hs, sycl::queue &q)
    : p_(std::make_unique<Impl>(files, experts, engrams, h, i, e, vs, hs, q)) {}
Store::~Store() = default;
uint8_t *Store::device() const { return p_->device->data; }
std::vector<uint64_t> Store::stats() const {
  require(p_->phase == 0, "read counters only between waves");
  return p_->counters;
}

void Store::prime(int tier) {
  auto &p = *p_;
  require((tier == 0 || tier == 1) && p.phase == 0, "invalid prime");
  require((tier ? p.ram : p.vram).owner.size() >= p.experts.size(), "prime requires full bank");
  p.compute.wait_and_throw();
  for (int l = 0; l < p.layers; ++l) {
    std::vector<Job> jobs;
    for (int i = 0; i < p.count; ++i) {
      int k = p.key(l, i);
      jobs.push_back({k, p.ram.allocate(k, p.live), tier ? -1 : p.vram.allocate(k, p.live)});
    }
    p.fetch(jobs);
    p.transfer(jobs, true);
  }
}

Plan Store::begin(int layer, const std::vector<int> &ids, int force, bool cpu_cold) {
  auto &p = *p_;
  require(p.phase == 0 && force >= -1 && force <= 2, "invalid expert request");
  require(layer >= 0 && layer < p.layers, "invalid layer");
  Plan plan;
  std::fill(p.live.begin(), p.live.end(), 0);
  for (int id : ids) {
    int k = p.key(layer, id);
    require(!p.live[k], "duplicate expert request");
    p.live[k] = 1;
  }
  p.phase = 1;
  p.cold.clear();
  p.warm.clear();
  for (int id : ids) {
    int k = p.key(layer, id);
    bool hot = (force < 0 || force == 0) && p.vram.slot[k] >= 0;
    bool cached = force != 2 && p.ram.slot[k] >= 0;
    require(force != 0 || hot, "unprimed tier 0");
    require(force != 1 || cached, "unprimed tier 1");
    if (hot) {
      p.vram.touch(k);
      plan.hot.push_back({id, p.vram.slot[k]});
    } else {
      int src = p.ram.allocate(k, p.live);
      int dst = cpu_cold && !cached ? -1 : p.vram.allocate(k, p.live);
      (cached ? p.warm : p.cold).push_back({k, src, dst});
      (cached ? plan.warm : plan.cold).push_back({id, dst});
    }
  }
  p.counters[0] += plan.hot.size();
  p.counters[1] += plan.warm.size();
  p.counters[2] += plan.cold.size();
  {
    std::lock_guard lock(p.mutex);
    p.reading = !p.cold.empty();
    p.copying = p.reading || !p.warm.empty();
    p.warm_ready = p.warm.empty();
    p.fetched = p.warm_prefix = 0;
  }
  p.signal.notify_all();
  return plan;
}

void Store::ready_prefix(size_t n) {
  auto &p = *p_;
  require(p.phase == 1 && n <= p.warm.size(), "invalid warm prefix");
  std::unique_lock lock(p.mutex);
  p.signal.wait(lock, [&] { return p.warm_prefix >= n || p.warm_ready || p.failure; });
  if (p.failure)
    std::rethrow_exception(p.failure);
}

void Store::ready_warm() {
  auto &p = *p_;
  require(p.phase == 1, "expected begin before ready_warm");
  std::unique_lock lock(p.mutex);
  p.signal.wait(lock, [&] { return p.warm_ready || p.failure; });
  if (p.failure)
    std::rethrow_exception(p.failure);
  p.phase = 2;
}

void Store::ready_cold() {
  auto &p = *p_;
  require(p.phase == 2, "expected ready_warm before ready_cold");
  std::unique_lock lock(p.mutex);
  p.signal.wait(lock, [&] { return !p.copying && !p.reading; });
  if (p.failure)
    std::rethrow_exception(p.failure);
  p.phase = 0;
}

HostExpert Store::host(int layer, int expert) const {
  auto &p = *p_;
  int k = p.key(layer, expert);
  auto *base = p.slot_data(k, p.ram.slot[k]) + p.experts[k].w % io::page;
  return {base, base + p.weights};
}

void Store::engram(int layer, const std::vector<int64_t> &rows, uint8_t *q, uint8_t *scales) {
  auto &p = *p_;
  const auto &x = p.tables.at(layer);
  require(x.rows && q && scales && p.phase == 0, "invalid Engram read");
  const auto &file = p.files[x.file];
  for (auto r : rows)
    require(r >= 0 && size_t(r) < x.rows, "invalid Engram row");
  constexpr size_t group = Impl::eg_group, stride = Impl::eg_stride;
  auto *tmp = static_cast<uint8_t *>(p.eg_pages.get());
  auto &batch = p.eg_batch;
  for (size_t pos = 0; pos < rows.size(); pos += group) {
    size_t n = std::min(group, rows.size() - pos);
    batch.clear();
    for (size_t r = 0; r < n; ++r) {
      size_t row = rows[pos + r];
      auto *dst = tmp + r * stride;
      p.counters[6] += io::Ring::append(batch, file, x.w + row * 256, 256, dst);
      p.counters[6] += io::Ring::append(batch, file, x.s + row * 8, 8, dst + io::page * 2);
    }
    p.ring.read(batch);
    for (size_t r = 0; r < n; ++r) {
      size_t row = rows[pos + r];
      auto *src = tmp + r * stride;
      std::memcpy(q + 256 * (pos + r), src + (x.w + row * 256) % io::page, 256);
      std::memcpy(scales + 8 * (pos + r), src + 2 * io::page + (x.s + row * 8) % io::page, 8);
    }
  }
  p.counters[5] += rows.size();
}
} // namespace dsv
