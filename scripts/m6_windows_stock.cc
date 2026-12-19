// Four independent WikiText-2 windows. Keep only the expert cache between
// windows. No production xe-serve source or object is modified.
#include "deepseek_v41_model.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) try {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    if (argc != 5)
        throw std::runtime_error("expected model, kernel directory, input and output");
    constexpr int rows = 128, vocab = 129280, windows = 4;
    std::ifstream in(argv[3], std::ios::binary);
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(argv[4], std::ios::binary);
    xe2::DeepseekV41PipelineOptions settings;
    settings.devices = {0};
    settings.ep = settings.pp = 1;
    settings.model.kernel_dir = argv[2];
    settings.model.max_seq_len = 4096;
    settings.model.load_dspark = false;
    settings.model.expert_vram_slots = 1200;
    settings.host_budget_bytes = 80ULL << 30;
    xe2::DeepseekV41Pipeline model(argv[1], settings);
    if (model.config().vocab != vocab || model.config().n_layers != 40 ||
        model.num_stages() != 1 || model.ep2() || model.has_dspark())
        throw std::runtime_error("unexpected stock engine");
    for (int window = 0; window < windows; ++window) {
        std::vector<int32_t> ids(rows);
        if (!in.read(reinterpret_cast<char *>(ids.data()), rows * sizeof(int32_t)))
            throw std::runtime_error("missing input rows");
        if (window)
            model.reset();
        std::vector<float> logits;
        const int winner = model.forward(ids, 0, &logits, true);
        if (logits.size() != rows * vocab ||
            !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid logit rows");
        const auto last = logits.end() - vocab;
        if (std::max_element(last, logits.end()) - last != winner)
            throw std::runtime_error("invalid final prediction");
        out.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
        std::cout << "window " << window << " last_id " << winner << std::endl;
    }
    if (in.peek() != EOF)
        throw std::runtime_error("extra input rows");
    out.close();
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
