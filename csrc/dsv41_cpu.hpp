#pragma once

#include <cstdint>

// Optional Zen 5 host execution for one cold expert and one token. The
// checkpoint supplies three row-major matrices in w1,w2,w3 order and a
// separate span of their E8M0 scale bytes in the same order. Raw input and
// output are BF16. The caller keeps all four buffers alive until return.
extern "C" void dsv41_cpu_expert(const uint8_t *weights, const uint8_t *scales, const uint16_t *x,
                                 float coeff, uint16_t *out, int hidden, int inter, int threads);

// Store::host returns the packed 16-row stripes used by the device.
// The scales retain the original checkpoint order.
extern "C" void dsv41_cpu_striped_expert(const uint8_t *weights, const uint8_t *scales,
                                         const uint16_t *x, float coeff, uint16_t *out,
                                         int hidden, int inter, int threads);
