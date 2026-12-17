#pragma once

#include <cstdint>

// All buffers are contiguous XPU allocations on the supplied in-order queue.
// BF16 Q[B,32,S,128], K and V[B,4,capacity,128], output[B,S,4096].
// Reuse a float workspace of at least B*S*32*16*130 elements across layers.
void m5_gqa(uintptr_t queue, uintptr_t queries, uintptr_t keys, uintptr_t values,
            uintptr_t output, uintptr_t scratch, int batch, int seq, int pos,
            int capacity);
