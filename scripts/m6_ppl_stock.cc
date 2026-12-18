// Stock xe-serve P128 WikiText-2 replay. Link the archived upstream
// objects directly and request full vocabulary rows from the public API.
#include "deepseek_v41_model.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) try {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    constexpr int length = 128, vocab = 129280;
    if (argc != 5) throw std::runtime_error("model kernels prompt output");
    std::vector<int32_t> ids(length);
    std::ifstream in(argv[3], std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(ids.data()), length * 4) || in.peek() != EOF)
        throw std::runtime_error("bad P128 prompt");
    xe2::DeepseekV41PipelineOptions config;
    config.devices = {0};
    config.ep = config.pp = 1;
    config.model.kernel_dir = argv[2];
    config.model.max_seq_len = 4096;
    config.model.load_dspark = false;
    config.model.expert_vram_slots = 1200; // Leave room for all 128 logits rows.
    config.host_budget_bytes = 80ULL << 30;
    xe2::DeepseekV41Pipeline model(argv[1], config);
    if (model.config().vocab != vocab || model.config().n_layers != 40 ||
        model.num_stages() != 1 || model.ep2() || model.has_dspark())
        throw std::runtime_error("unexpected pipeline");
    std::vector<float> logits;
    int last = model.forward(ids, 0, &logits, true);
    if (logits.size() != length * vocab ||
        !std::all_of(logits.begin(), logits.end(), [](float x){return std::isfinite(x);}))
        throw std::runtime_error("bad vocabulary rows");
    const auto tail = logits.end() - vocab;
    if (std::max_element(tail, logits.end()) - tail != last)
        throw std::runtime_error("last token mismatch");
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(argv[4], std::ios::binary);
    out.write(reinterpret_cast<const char *>(logits.data()), logits.size()*sizeof(float));
    out.close();
    std::cout << "last_id " << last << " rows " << length << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
