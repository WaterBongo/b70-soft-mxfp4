// One native call owns a complete text forward, including routing and cache fills.
#include "dsv41_ops.hpp"
#include "dsv41_attn.hpp"
#include "dsv41_store.hpp"
#include "dsv41_cpu.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <span>
#include <fstream>
#include <stdexcept>
#include <map>
#include <vector>
#include <memory>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
namespace py = pybind11;
namespace dsv {
using std::string;
using std::vector;
using Meta = std::map<string, vector<int64_t>>;
using Descriptors = std::map<string, std::tuple<string, int, int, string, int64_t, size_t>>;

struct Arena {
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  vector<void *> owned;
  size_t total = 0;
  template <typename T> T *alloc(size_t n) {
    auto p = sycl::malloc_device<T>(n, q);
    if (!p)
      throw std::bad_alloc();
    owned.push_back(p);
    total += n * sizeof(T);
    return p;
  }
  ~Arena() {
    q.wait();
    for (void *p : owned)
      sycl::free(p, q);
  }
};
struct Layer {
  Mix hc_attn, hc_ffn;
  AttentionWeights attn;
  const U16 *an, *fn, *egq = nullptr, *egk = nullptr;
  const float *bias;
  Weight gate, w1, w2, w3, eg;
  int table = -1;
};
struct Schedule {
  vector<Tile> tiles;
  vector<int> pairs;
};
class Decoder {
  Arena arena;
  sycl::queue &q = arena.q;
  std::unique_ptr<Store> bank;
  std::unique_ptr<AttentionState> attn;
  std::map<string, Weight> params;
  Meta meta;
  vector<int> tokens;
  vector<Layer> layers;
  int h, inter, vocab, max_rows, cap, force;
  bool hybrid;
  U16 *scratch, *x, *reduced, *delta, *sg, *su, *shared, *xq, *intermediate, *down, *eg_x, *eg_y;
  uint8_t *eg_data, *eg_scales;
  float *logits, *mix, *pre, *next, *scores;
  int *gpu_ids, *assign;
  Tile *tiles;
  Route *routes;
  vector<Route> choices;
  vector<uint8_t> raw, scales;
  vector<U16> cpu_x, cpu_y;
  // Embeddings are only gathered once per token. Keep the table on
  // the host and spend the recovered device memory on hot experts.
  vector<U16> embedding, gathered;
  // The source of an asynchronous descriptor copy must stay alive until
  // the next router readback. One hot and one cold wave plus six warm slots.
  std::array<Schedule, 8> work;
  std::array<vector<int>, 384> buckets;
  const U16 *bf(const string &name) const { return static_cast<const U16 *>(params.at(name).data); }
  const float *fp(const string &name) const {
    return static_cast<const float *>(params.at(name).data);
  }
  Weight weight(const string &key) const {
    auto w = params.at(key + ".weight");
    auto it = params.find(key + ".scale");
    if (it != params.end())
      w.scale = static_cast<const uint8_t *>(it->second.data);
    return w;
  }
  void load(const Descriptors &tensors) {
    // Bounded upload buffer. Pack large vocabulary tables in complete row groups.
    constexpr size_t limit = 64UL << 20;
    auto src = arena.alloc<uint8_t>(limit);
    vector<uint8_t> host(limit);
    std::map<string, std::ifstream> files;
    for (auto &[key, desc] : tensors) {
      auto &[dtype, n, k, path, start, len] = desc;
      auto &file = files.try_emplace(path, path, std::ios::binary).first->second;
      file.seekg(start);
      if (key == "embed.weight") {
        embedding.resize(len / sizeof(U16));
        if (!file.read(reinterpret_cast<char *>(embedding.data()), len))
          throw std::runtime_error("short read " + key);
        continue;
      }
      auto dst = arena.alloc<uint8_t>(len);
      bool fp8 = dtype == "F8_E4M3";
      bool panel = fp8 || key == "head.weight" || key.ends_with("ffn.gate.weight");
      auto stride = len / n;
      auto step = panel ? limit / (stride * 16) * 16 : limit / stride;
      for (size_t r = 0; r < size_t(n); r += step) {
        size_t m = std::min(size_t(n) - r, step), bytes = m * stride;
        if (!file.read(reinterpret_cast<char *>(host.data()), bytes))
          throw std::runtime_error("short read " + key);
        q.memcpy(panel ? src : dst + r * stride, host.data(), bytes);
        if (panel)
          pack(q, src, dst + r * stride, m, k, fp8);
        q.wait_and_throw();
      }
      params[key] = {dst, nullptr, n, k, scratch};
    }
    sycl::free(src, q);
    arena.owned.erase(std::find(arena.owned.begin(), arena.owned.end(), src));
    arena.total -= limit;
  }
  Layer bind(int i, const vector<int> &tables) {
    string p = "layers." + std::to_string(i) + ".", a = p + "attn.", f = p + "ffn.";
    auto hc_w = [this, p](string kind) {
      string base = p + "hc_" + kind + "_";
      return Mix{fp(base + "fn"), fp(base + "base"), fp(base + "scale")};
    };
    Layer l{};
    l.hc_attn = hc_w("attn");
    l.hc_ffn = hc_w("ffn");
    l.an = bf(p + "attn_norm.weight");
    l.fn = bf(p + "ffn_norm.weight");
    auto &w = l.attn;
    w.wq_a = weight(a + "wq_a");
    w.wq_b = weight(a + "wq_b");
    w.wkv = weight(a + "wkv");
    w.wo_a = weight(a + "wo_a");
    w.wo_b = weight(a + "wo_b");
    w.q_norm = bf(a + "q_norm.weight");
    w.kv_norm = bf(a + "kv_norm.weight");
    w.sink = fp(a + "attn_sink");
    if (params.count(a + "compressor.wkv.weight")) {
      w.comp_wkv = weight(a + "compressor.wkv");
      if (params.count(a + "compressor.wgate.weight"))
        w.comp_wgate = weight(a + "compressor.wgate");
      w.comp_norm = bf(a + "compressor.norm.weight");
      w.index_wk = weight(a + "indexer.wk");
      w.index_k_norm = bf(a + "indexer.k_norm.weight");
    }
    if (params.count(a + "indexer.wq_b.weight")) {
      w.index_wq_b = weight(a + "indexer.wq_b");
      w.index_weights_proj = weight(a + "indexer.weights_proj");
    }
    auto it = std::find(tables.begin(), tables.end(), i);
    if (it != tables.end()) {
      l.table = it - tables.begin();
      l.eg = weight(p + "engram.wkv");
      l.egq = bf(p + "engram.q_weight");
      l.egk = bf(p + "engram.k_weight");
    }
    l.gate = weight(f + "gate");
    l.bias = fp(f + "gate.bias");
    l.w1 = weight(f + "shared_experts.w1");
    l.w2 = weight(f + "shared_experts.w2");
    l.w3 = weight(f + "shared_experts.w3");
    return l;
  }
  void engram(int layer, int start, int rows, const Layer &l) {
    vector<int64_t> ids(rows * 24);
    auto &map = meta.at("token_map");
    auto pad = meta.at("pad_id")[0];
    auto &mult = meta.at("hash_multipliers");
    auto &primes = meta.at("hash_primes");
    auto &offsets = meta.at("hash_offsets");
    for (int r = 0; r < rows; ++r) {
      uint64_t z = 0;
      for (int j = 0; j < 4; ++j) {
        int t = start + r - j;
        z ^= uint64_t(t < 0 ? pad : map[tokens[t]]) * uint64_t(mult[4 * l.table + j]);
        if (!j)
          continue;
        for (int k = 0; k < 8; ++k) {
          int c = (j - 1) * 8 + k, idx = 24 * l.table + c;
          int64_t row = int64_t(z) % primes[idx];
          ids[24 * r + c] = offsets[idx] + (row < 0 ? row + primes[idx] : row);
        }
      }
    }
    bank->engram(layer, ids, raw.data(), scales.data());
    q.memcpy(eg_data, raw.data(), rows * 6144);
    q.memcpy(eg_scales, scales.data(), rows * 192);
    eg_unpack(q, eg_data, eg_scales, eg_x, rows * 6144);
    linear(q, eg_x, l.eg, eg_y, rows);
    eg_gate(q, x, eg_y, l.egq, l.egk, rows, h);
  }
  void launch(int wave, std::span<const Entry> entries, bool decode) {
    if (entries.empty())
      return;
    auto &[tasks, ids] = work[wave];
    tasks.clear();
    ids.clear();
    for (auto [e, slot] : entries) {
      auto &input = buckets[e];
      int begin = ids.size();
      ids.insert(ids.end(), input.begin(), input.end());
      int count = int(input.size());
      // Use the full expert batch to choose the reduction layout, independent
      // of the cache tier. Small GEMMs have a four-way interleaved tail.
      const int panel = decode ? 0 : (count < 12 ? count / ExpertRows * ExpertRows : count);
      for (int j = 0; j < panel; j += ExpertRows)
        tasks.push_back({slot, begin + j, std::min(ExpertRows, panel - j), false});
      for (int j = panel; j < count; ++j)
        tasks.push_back({slot, begin + j, 1, !decode});
    }
    q.memcpy(tiles, tasks.data(), tasks.size() * sizeof(Tile));
    q.memcpy(assign, ids.data(), ids.size() * sizeof(int));
    routed(q, xq, bank->device(), routes, tiles, assign, intermediate, down, tasks.size(),
           ids.size(), h, inter, decode);
  }
  void experts(int i, const Layer &l, int rows) {
    bool decode = rows == 1, cpu = decode && hybrid;
    project_gate(q, reduced, l.gate, scores, rows);
    route(q, scores, l.bias, routes, rows);
    if (cpu)
      q.memcpy(cpu_x.data(), reduced, h * 2);
    q.memcpy(choices.data(), routes, rows * 6 * sizeof(Route)).wait_and_throw();
    vector<int> unique;
    for (int j = 0; j < rows * 6; ++j) {
      int e = choices[j].expert;
      if (e < 0 || e >= 384)
        throw std::runtime_error("invalid top-k result");
      if (buckets[e].empty())
        unique.push_back(e);
      buckets[e].push_back(j);
    }
    auto plan = bank->begin(i, unique, force, cpu);
    a8(q, reduced, xq, rows * h);
    fp8_linear(q, xq, l.w1, sg, rows);
    fp8_linear(q, xq, l.w3, su, rows);
    shared_silu(q, sg, su, rows * inter);
    linear(q, sg, l.w2, shared, rows);
    launch(0, plan.hot, decode);
    // BCS publishes each completed warm slot while it uploads the next.
    // Keep prefill grouped. All contributions land at their route index,
    // and combine still accumulates in ascending expert order.
    std::span<const Entry> warm(plan.warm);
    size_t wave = 2;
    while (decode && warm.size() > 1) {
      bank->ready_prefix(wave - 1);
      launch(wave++, warm.first(1), true);
      warm = warm.subspan(1);
    }
    bank->ready_warm();
    launch(wave, warm, decode);
    bank->ready_cold();
    if (cpu) {
      for (auto [e, slot] : plan.cold) {
        auto view = bank->host(i, e);
        int id = buckets[e][0];
        dsv41_cpu_striped_expert(view.weights, view.scales, cpu_x.data(), choices[id].coeff,
                                 cpu_y.data() + id * h, h, inter, 8);
        q.memcpy(down + id * h, cpu_y.data() + id * h, 2 * h);
      }
    } else
      launch(1, plan.cold, decode);
    combine(q, down, shared, routes, delta, rows, h);
    for (int e : unique)
      buckets[e].clear();
  }
  template <typename T> py::array_t<T> capture(const T *dev, vector<int> dims) {
    py::array_t<T> out(dims);
    q.memcpy(out.mutable_data(), dev, out.nbytes()).wait_and_throw();
    return out;
  }

public:
  Decoder(py::dict c, const Descriptors &tensors, Meta data, const vector<string> &files,
          const Store::Rows &ex, const Store::Rows &eg, int m, int capacity, int vs, int hs,
          int tier, bool cpu,
          py::array_t<float, py::array::c_style> rotations)
      : meta(std::move(data)), max_rows(m), cap(capacity), force(tier), hybrid(cpu) {
    auto get = [&](const char *key) { return c[key].cast<int>(); };
    auto list = [&](const char *key) { return c[key].cast<vector<int>>(); };
    h = get("hidden_size");
    inter = get("moe_intermediate_size");
    vocab = get("vocab_size");
    AttentionConfig ac{h,
                       get("num_attention_heads"),
                       get("head_dim"),
                       get("qk_rope_head_dim"),
                       get("q_lora_rank"),
                       get("o_groups"),
                       get("o_lora_rank"),
                       get("index_n_heads"),
                       get("index_head_dim"),
                       get("index_topk"),
                       get("sliding_window"),
                       cap,
                       m,
                       get("candidate_source_layer_id"),
                       get("candidate_block_size"),
                       get("candidate_topk_blocks")};
    if (rotations.size() != 2 * capacity * ac.rope)
      throw std::invalid_argument("invalid rotation table length");
    ac.rotations = rotations.data();
    scratch = arena.alloc<U16>(m * std::max(ac.dim * ac.heads, 6144));
    load(tensors);
    for (int i = 0; i < get("num_hidden_layers"); ++i)
      layers.push_back(bind(i, list("engram_layer_ids")));
    attn = std::make_unique<AttentionState>(q, ac, list("compress_ratios"),
                                            list("kv_source_layer_ids"),
                                            list("index_source_layer_ids"));
    x = arena.alloc<U16>(4 * m * h);
    reduced = arena.alloc<U16>(m * h);
    delta = arena.alloc<U16>(m * h);
    sg = arena.alloc<U16>(m * inter);
    su = arena.alloc<U16>(m * inter);
    shared = arena.alloc<U16>(m * h);
    xq = arena.alloc<U16>(m * h);
    intermediate = arena.alloc<U16>(6 * m * inter);
    down = arena.alloc<U16>(6 * m * h);
    eg_x = arena.alloc<U16>(m * 6144);
    eg_y = arena.alloc<U16>(m * h * 5);
    eg_data = arena.alloc<uint8_t>(m * 6144);
    eg_scales = arena.alloc<uint8_t>(m * 192);
    raw.resize(m * 6144);
    scales.resize(m * 192);
    pre = arena.alloc<float>(m * 4);
    next = arena.alloc<float>(m * 4);
    mix = arena.alloc<float>(m * 25);
    scores = arena.alloc<float>(m * 384);
    logits = arena.alloc<float>(std::min(m, 128) * vocab);
    routes = arena.alloc<Route>(6 * m);
    assign = arena.alloc<int>(6 * m);
    tiles = arena.alloc<Tile>(6 * m);
    gpu_ids = arena.alloc<int>((vocab + 1023) / 1024);
    gathered.resize(size_t(m) * h);
    choices.resize(m * 6);
    cpu_x.resize(h);
    cpu_y.resize(6 * h);
    if (h > 256) {
      // Leave headroom for runtime pools, context and desktop residency.
      auto device = q.get_device();
      size_t total = device.get_info<sycl::info::device::global_mem_size>();
      auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device);
      uint32_t count = 0;
      if (zeDeviceGetMemoryProperties(native, &count, nullptr) == ZE_RESULT_SUCCESS && count) {
        vector<ze_device_memory_properties_t> props(count);
        for (auto &p : props)
          p.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
        if (zeDeviceGetMemoryProperties(native, &count, props.data()) == ZE_RESULT_SUCCESS) {
          size_t local = 0;
          for (auto &p : props)
            local += p.totalSize;
          if (local)
            total = local;
        }
      }
      constexpr size_t GiB = size_t(1) << 30;
      size_t cap_bytes = std::min(59 * GiB / 2, total - std::min(total, GiB / 4));
      size_t reserved = arena.total + attn->bytes() + 3 * GiB / 8;
      size_t bytes = size_t(51) * h * inter / 32;
      int slots = int((cap_bytes - std::min(cap_bytes, reserved)) / bytes);
      if (vs == 0)
        vs = slots;
      if (vs < 384 || vs > slots)
        throw std::runtime_error("insufficient VRAM for requested expert residency");
    }
    bank = std::make_unique<Store>(files, ex, eg, h, inter, 384, vs, hs, q);
    if (arena.total + attn->bytes() + bank->stats()[8] > 31675383808ULL)
      throw std::runtime_error("29.5 GiB device budget exceeded");
    if (tier == 0 || tier == 1)
      bank->prime(tier);
  }
  ~Decoder() { q.wait(); }
  vector<uint64_t> stats() const {
    auto v = bank->stats();
    v.push_back(arena.total);
    v.push_back(attn->bytes());
    return v;
  }
  py::dict run(const vector<int> &ids, int start, bool detail, bool greedy) {
    int m = ids.size();
    if ((greedy && detail) || start < 0 || (start && start != int(tokens.size())) || m < 1 || m > max_rows ||
        start > cap - m || (detail && m > 128) || *std::min_element(ids.begin(), ids.end()) < 0 ||
        *std::max_element(ids.begin(), ids.end()) >= vocab)
      throw std::invalid_argument("bad sequence position, length or token id");
    if (!start)
      tokens.clear();
    tokens.insert(tokens.end(), ids.begin(), ids.end());
    for (int i = 0; i < m; ++i)
      std::copy_n(embedding.data() + size_t(ids[i]) * h, h, gathered.data() + size_t(i) * h);
    q.memcpy(reduced, gathered.data(), size_t(m) * h * sizeof(U16));
    embed(q, reduced, x, pre, m, h);
    py::dict result;
    py::list inputs, outputs, projections, indices;
    for (int i = 0; i < int(layers.size()); ++i) {
      auto &l = layers[i];
      if (detail)
        inputs.append(py::make_tuple(capture(x, {m, 4, h}), capture(pre, {m, 4})));
      if (l.table >= 0)
        engram(i, start, m, l);
      hc(q, x, l.hc_attn, mix, next, m, h);
      collapse(q, x, pre, reduced, m, h);
      rms(q, reduced, l.an, reduced, m, h);
      attn->run(i, start, m, l.attn, reduced, delta);
      residual(q, x, delta, mix, x, m, h);
      hc(q, x, l.hc_ffn, mix, pre, m, h);
      collapse(q, x, next, reduced, m, h);
      rms(q, reduced, l.fn, reduced, m, h);
      experts(i, l, m);
      residual(q, x, delta, mix, x, m, h);
      if (detail) {
        outputs.append(capture(x, {m, 4, h}));
        projections.append(capture(pre, {m, 4}));
        py::array_t<int> route_ids({m, 6});
        for (int j = 0; j < m * 6; ++j)
          route_ids.mutable_data()[j] = choices[j].expert;
        indices.append(route_ids);
      }
    }
    int n = detail ? m : 1;
    collapse(q, x + (m - n) * 4 * h, pre + (m - n) * 4, reduced, n, h);
    rms(q, reduced, bf("norm.weight"), reduced, n, h);
    head(q, reduced, weight("head"), logits, n);
    if (greedy) {
      greedy_token(q, logits, vocab, gpu_ids);
      int token;
      q.memcpy(&token, gpu_ids, sizeof(token)).wait_and_throw();
      if (token < 0 || token >= vocab)
        throw std::runtime_error("invalid greedy selection");
      result["token"] = token;
    } else {
      result["logits"] = capture(logits, {n, vocab});
    }
    if (detail) {
      result["inputs"] = inputs;
      result["layers"] = outputs;
      result["routes"] = indices;
      result["pre"] = projections;
    }
    return result;
  }
};
} // namespace dsv
PYBIND11_MODULE(_engine, m) {
  using namespace dsv;
  py::class_<Decoder>(m, "Decoder")
      .def(py::init<py::dict, const Descriptors &, Meta, const vector<string> &,
                    const Store::Rows &, const Store::Rows &, int, int, int, int, int, bool,
                    py::array_t<float, py::array::c_style>>())
      .def("stats", &Decoder::stats)
      .def("run", &Decoder::run);
}
