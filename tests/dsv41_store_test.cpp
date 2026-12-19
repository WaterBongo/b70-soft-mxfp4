// Raw-byte cross-check of the native storage backend. Metadata comes from
// scripts/test_dsv41_store.py. No compute or model code is needed.
#include "dsv41_store.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unistd.h>

static void check(bool ok) {
  if (!ok)
    throw std::runtime_error("store check failed");
}
static dsv::Store::Rows read_rows(size_t n, int width) {
  dsv::Store::Rows rows(n, std::vector<int64_t>(width));
  for (auto &row : rows)
    for (auto &v : row)
      check(bool(std::cin >> v));
  return rows;
}

int main(int argc, char **argv) try {
  int h, i, e, layers, tables, files;
  check(bool(std::cin >> h >> i >> e >> layers >> tables >> files));
  std::vector<std::string> paths(files);
  std::vector<int> fds(files);
  for (int k = 0; k < files; ++k) {
    check(bool(std::getline(std::cin >> std::ws, paths[k])));
    fds[k] = open(paths[k].c_str(), O_RDONLY);
    check(fds[k] >= 0);
  }
  auto experts = read_rows(layers * e, 3);
  auto engrams = read_rows(tables, 5);
  int vslots = argc > 1 ? std::stoi(argv[1]) : e;
  int hslots = argc > 2 ? std::stoi(argv[2]) : 2 * e;
  int prime = argc > 3 ? std::stoi(argv[3]) : -1;
  unsigned seed = std::random_device{}();
  std::cout << "seed " << seed << std::endl;
  std::mt19937 rng(seed);
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  dsv::Store s(paths, experts, engrams, h, i, e, vslots, hslots, q);
  const size_t w = 3ull * h * i / 2, a = 3ull * h * i / 32, stride = w + a;
  if (prime >= 0 && prime <= 1)
    s.prime(prime);

  for (auto &t : engrams) {
    std::vector<int64_t> rows = {0, t[4] - 1, 0};
    for (int r = 0; r < 257; ++r)
      rows.push_back(rng() % t[4]);
    std::vector<uint8_t> codes(rows.size() * 256), scales(rows.size() * 8), ref(256);
    s.engram(t[0], rows, codes.data(), scales.data());
    for (size_t r = 0; r < rows.size(); ++r) {
      check(pread(fds[t[1]], ref.data(), 256, t[2] + rows[r] * 256) == 256);
      check(!std::memcmp(ref.data(), codes.data() + 256 * r, 256));
      check(pread(fds[t[1]], ref.data(), 8, t[3] + rows[r] * 8) == 8);
      check(!std::memcmp(ref.data(), scales.data() + 8 * r, 8));
    }
  }

  auto rejects = [&](const std::vector<int> &ids) {
    try {
      s.begin(0, ids);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("accepted invalid expert id");
  };
  rejects({-1});
  rejects({e});
  rejects({0, 0});
  std::vector<uint8_t> ref(stride), copy(stride), first(stride);
  auto wave = [&](int l, int n, bool cpu = false) {
    std::vector<int> ids(e);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(n);
    auto start = std::chrono::steady_clock::now();
    auto plan = s.begin(l, ids, prime, cpu);
    // Consume the leading copy while the worker continues the rest of a
    // decode wave. Validate this snapshot independently after the wave.
    bool prefix = n <= 6 && plan.warm.size() > 1;
    if (prefix) {
      s.ready_prefix(1);
      q.memcpy(first.data(), s.device() + plan.warm.front().slot * stride, stride).wait_and_throw();
      s.ready_prefix(plan.warm.size());
    }
    s.ready_warm();
    s.ready_cold();
    double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "layer " << l << " hot/warm/cold " << plan.hot.size() << '/' << plan.warm.size()
              << '/' << plan.cold.size() << " " << ms << " ms" << std::endl;
    std::vector<int> seen;
    for (auto *list : {&plan.hot, &plan.warm, &plan.cold}) {
      int checked = 0;
      for (auto t : *list) {
        seen.push_back(t.expert);
        if (stride > 1000000 && ++checked > 3)
          continue;
        auto &meta = experts.at(l * e + t.expert);
        check(pread(fds[meta[0]], ref.data(), w, meta[1]) == ssize_t(w));
        check(pread(fds[meta[0]], ref.data() + w, a, meta[2]) == ssize_t(a));
        // Independently validate both physical copies against raw weights.
        // A hot device expert may have lost its host copy through eviction.
        auto validate = [&](const uint8_t *packed) {
          size_t plane = w / 3;
          for (int p = 0; p < 3; ++p) {
            size_t columns = p == 1 ? h : i;
            size_t blocks = plane / (columns * 16);
            for (size_t c = 0; c < columns; ++c)
              for (size_t k = 0; k < blocks; ++k) {
                size_t tile = (c / 16 * blocks + k) * 16 + c % 16;
                check(!std::memcmp(ref.data() + p * plane + (c * blocks + k) * 16,
                                   packed + p * plane + tile * 16, 16));
              }
          }
          check(!std::memcmp(ref.data() + w, packed + w, a));
        };
        if (t.slot >= 0) {
          q.memcpy(copy.data(), s.device() + t.slot * stride, stride).wait_and_throw();
          validate(copy.data());
        } else {
          check(cpu && list == &plan.cold);
        }
        if (list != &plan.hot) {
          auto x = s.host(l, t.expert);
          check(x.scales == x.weights + w);
          validate(x.weights);
        }
        if (prefix && t.expert == plan.warm.front().expert)
          check(!std::memcmp(first.data(), copy.data(), stride));
      }
    }
    std::sort(seen.begin(), seen.end());
    std::sort(ids.begin(), ids.end());
    check(ids == seen);
  };
  wave(0, e);
  wave(0, 6);
  wave(1, e);
  wave(0, 6);
  wave(2, 11, true);
  wave(0, e);
  auto stats = s.stats();
  if (prime < 0 && vslots == e && hslots >= e * 2)
    check(stats[0] && stats[1] && stats[2]);
  if (prime >= 0)
    check(stats[prime] && stats[prime] == stats[0] + stats[1] + stats[2]);
  for (int fd : fds)
    close(fd);
  std::cout << "PASS";
  for (auto x : stats)
    std::cout << ' ' << x;
  std::cout << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << std::endl;
  return 1;
}
