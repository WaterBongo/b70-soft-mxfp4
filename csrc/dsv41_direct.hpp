#pragma once

// Linux direct reads for the native checkpoint. No liburing dependency. A ring
// has a single producer/consumer thread and never outlives its I/O buffers.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace dsv::io {

constexpr size_t page = 4096;
inline size_t aligned(size_t bytes) { return (bytes + page - 1) & ~(page - 1); }

inline void error(const char *message, int code = errno) {
  throw std::system_error(code, std::generic_category(), message);
}

struct File {
  int fd;
  size_t size;

  explicit File(const std::string &name) : fd(open(name.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC)) {
    if (fd < 0)
      error("open O_DIRECT");
    struct stat s{};
    if (fstat(fd, &s) < 0 || !S_ISREG(s.st_mode) || s.st_size <= 0) {
      close(fd);
      throw std::invalid_argument("expected a nonempty checkpoint shard");
    }
    size = s.st_size;
  }
  File(File &&other) noexcept : fd(other.fd), size(other.size) { other.fd = -1; }
  ~File() {
    if (fd >= 0)
      close(fd);
  }
  void check(uint64_t start, uint64_t bytes) const {
    if (start > size || bytes > size - start)
      throw std::out_of_range("tensor extent exceeds shard");
  }
};

struct Region {
  uint8_t *memory = nullptr;
  size_t bytes = 0;
  Region() = default;
  Region(const Region &) = delete;
  Region &operator=(const Region &) = delete;
  void map(int fd, size_t n, off_t offset) {
    auto *ptr = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
    if (ptr == MAP_FAILED)
      error("io_uring mmap");
    memory = static_cast<uint8_t *>(ptr);
    bytes = n;
  }
  ~Region() {
    if (memory)
      munmap(memory, bytes);
  }
};

struct Read {
  int fd;
  uint64_t offset;
  uint8_t *dst;
  uint32_t size;
  uint32_t required; // The final aligned read can straddle EOF.
};

class Ring {
  struct Handle {
    int fd = -1;
    ~Handle() {
      if (fd >= 0)
        close(fd);
    }
  };
  io_uring_params conf_{};
  Region sq_, cq_, entries_;
  Handle handle_;
  uint8_t *results_;
  io_uring_cqe *events_;
  io_uring_sqe *requests_;
  unsigned *slots_;

  static std::atomic_ref<unsigned> word(uint8_t *region, unsigned offset) {
    return std::atomic_ref<unsigned>(*reinterpret_cast<unsigned *>(region + offset));
  }
  int enter(unsigned submit, unsigned wait) {
    for (;;) {
      int ret = syscall(SYS_io_uring_enter, handle_.fd, submit, wait,
                        wait ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
      if (ret >= 0)
        return ret;
      if (errno != EINTR)
        error("io_uring_enter");
    }
  }

public:
  explicit Ring(unsigned depth = 256) {
    handle_.fd = syscall(SYS_io_uring_setup, depth, &conf_);
    if (handle_.fd < 0)
      error("io_uring_setup");
    auto sq_bytes = conf_.sq_off.array + conf_.sq_entries * sizeof(unsigned);
    auto cq_bytes = conf_.cq_off.cqes + conf_.cq_entries * sizeof(io_uring_cqe);
    if (conf_.features & IORING_FEAT_SINGLE_MMAP) {
      sq_.map(handle_.fd, std::max(sq_bytes, cq_bytes), IORING_OFF_SQ_RING);
      results_ = sq_.memory;
    } else {
      sq_.map(handle_.fd, sq_bytes, IORING_OFF_SQ_RING);
      cq_.map(handle_.fd, cq_bytes, IORING_OFF_CQ_RING);
      results_ = cq_.memory;
    }
    entries_.map(handle_.fd, conf_.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
    slots_ = reinterpret_cast<unsigned *>(sq_.memory + conf_.sq_off.array);
    events_ = reinterpret_cast<io_uring_cqe *>(results_ + conf_.cq_off.cqes);
    requests_ = reinterpret_cast<io_uring_sqe *>(entries_.memory);
  }

  // A destination owns aligned(bytes + start % page) bytes. Data begins
  // at the original file displacement, with no memmove before DMA.
  static size_t append(std::vector<Read> &reads, const File &file, size_t start, size_t bytes,
                       uint8_t *buffer) {
    file.check(start, bytes);
    if (!buffer || uintptr_t(buffer) % page)
      throw std::invalid_argument("direct-read destination must be page aligned");
    size_t skip = start % page;
    size_t total = aligned(skip + bytes);
    constexpr size_t chunk = 1u << 20;
    for (size_t i = 0; i < total; i += chunk) {
      size_t n = std::min(chunk, total - i);
      reads.push_back({file.fd, start - skip + i, buffer + i, uint32_t(n),
                       uint32_t(std::min(n, skip + bytes - i))});
    }
    return total;
  }

  void read(const std::vector<Read> &batch) {
    auto tail = word(sq_.memory, conf_.sq_off.tail);
    auto head = word(results_, conf_.cq_off.head);
    auto done = word(results_, conf_.cq_off.tail);
    auto sqpos = tail.load(std::memory_order_acquire);
    auto cqpos = head.load(std::memory_order_acquire);
    size_t issued = 0, completed = 0;
    int first_error = 0;
    while (completed < batch.size()) {
      unsigned count = 0;
      while (issued < batch.size() && issued - completed < conf_.sq_entries) {
        auto &r = batch[issued];
        unsigned index = sqpos++ & (conf_.sq_entries - 1);
        slots_[index] = index;
        auto &sqe = requests_[index];
        sqe = {};
        sqe.opcode = IORING_OP_READ;
        sqe.fd = r.fd;
        sqe.addr = uintptr_t(r.dst);
        sqe.off = r.offset;
        sqe.len = r.size;
        sqe.user_data = issued++;
        ++count;
      }
      if (count) {
        tail.store(sqpos, std::memory_order_release);
        while (count) {
          int sent = enter(count, 0);
          if (!sent)
            error("io_uring did not submit any requests", EIO);
          count -= sent;
        }
      }
      if (done.load(std::memory_order_acquire) == cqpos)
        enter(0, 1);
      auto end = done.load(std::memory_order_acquire);
      while (cqpos != end) {
        const auto &cqe = events_[cqpos++ & (conf_.cq_entries - 1)];
        if (cqe.res < 0 && !first_error)
          first_error = -cqe.res;
        if (!first_error && uint32_t(cqe.res) < batch.at(cqe.user_data).required)
          first_error = EIO;
        ++completed;
      }
      head.store(cqpos, std::memory_order_release);
    }
    // Do not release or reuse any buffers until even failed requests have drained.
    if (first_error)
      error("direct read", first_error);
  }
};

} // namespace dsv::io
