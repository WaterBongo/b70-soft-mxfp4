#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdlib>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {
using coord = int __attribute__((ext_vector_type(2)));
using short8 = short __attribute__((ext_vector_type(8)));
using ushort32 = unsigned short __attribute__((ext_vector_type(32)));
using words4 = unsigned __attribute__((ext_vector_type(4)));
using int8v = int __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
}

// The same Xe2 subgroup interfaces used by sycl-tla's legacy MMA and copy atoms.
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u8_m32k32v1(
    intptr_t, int, int, int, coord, int);
SYCL_EXTERNAL extern "C" ushort32 __builtin_IB_subgroup_block_read_flat_u8_m32k32v1(
    intptr_t, int, int, int, coord);
#endif

namespace {
template<bool late_shuffle>
inline int8v expand(words4 raw) {
    // Compute four doubled E2M1 values at once in independent byte fields.
    // No arithmetic operation carries into the adjacent byte. For magnitude
    // codes 4..7 add 0,1,2,3 and an additional 2 for code 7.
    int8v b;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned word = raw[i / 2] >> (8 * (i % 2));
        // Interleave now or after expansion. The latter helps IGC
        // schedule full 64-row tiles in the 128-GRF variant.
        unsigned x;
        if constexpr (late_shuffle) {
            x = (word & 0x000f000fu) | ((word << 4) & 0x0f000f00u);
        } else {
            unsigned pairs = (word & 255u) | ((word >> 8) & 0xff00u);
            x = (pairs | (pairs << 12)) & 0x0f0f0f0fu;
        }
        unsigned mag = x & 0x07070707u;
        unsigned hi = (mag >> 2) & 0x01010101u;
        unsigned seven = (mag + 0x01010101u) & 0x08080808u;
        unsigned twice = mag + ((hi * 3u) & mag) + (seven >> 2);
        // The 7-bit xor followed by +1 and a sign flip maps -0 to 0.
        unsigned sign = (x >> 3) & 0x01010101u;
        unsigned y = ((twice ^ (sign * 127u)) + sign) ^ (sign << 7);
        if constexpr (late_shuffle) {
            using bytes4 = unsigned char __attribute__((ext_vector_type(4)));
            auto z = sycl::bit_cast<bytes4>(y);
            b[i] = sycl::bit_cast<int>(__builtin_shufflevector(z, z, 0, 2, 1, 3));
        } else {
            b[i] = sycl::bit_cast<int>(y);
        }
    }
    return b;
}

inline float half_scale(unsigned e) {
    // Fold 0.5 into the exponent. Codes 0 and 1 produce FP32 subnormals.
    unsigned bits = (e - 1u) << 23;
    if (e < 2) bits = 0x00200000u << e;
    if (e == 255) bits = 0x7fc00000u;
    return sycl::bit_cast<float>(bits);
}
}

namespace {
template<int grf, class F>
struct MatrixKernel {
    F body;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<grf>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const { body(it); }
};

template<int rows, int stripes, int grf=128>
void launch(sycl::queue& q, const void* a, const uint8_t* w, const uint8_t* s,
            void* out, int m, int n, int k) {
    const int groups = k / 32, cols = n / 16;
    const size_t tiles = size_t((m + rows - 1) / rows) * cols;
    auto weights = reinterpret_cast<const words4*>(w);
    auto dst = static_cast<float*>(out);
    constexpr int threads = 16 * stripes;
    q.submit([&](sycl::handler& handler) {
        sycl::local_accessor<float> partial(stripes == 1 ? 1 : rows * threads, handler);
        auto body = [=](sycl::nd_item<1> it) {
            (void)a; (void)k;  // Retain the same SYCL capture on the host and device.
            int tile = it.get_group_linear_id();
            int lane = it.get_sub_group().get_local_linear_id();
            int stripe = it.get_sub_group().get_group_linear_id();
            // Reuse each weight panel across up to eight neighboring subgroups.
            int height = (m + rows - 1) / rows;
            int band = (tile / (cols * 8)) * 8;
            int h = sycl::min(8, height - band);
            int within = tile - band * cols;
            int r = (band + within % h) * rows, c = within / h;
            float8 acc[rows / 8] = {};
            int idx = (c * groups + sycl::min(stripe, groups - 1)) * 16 + lane;
            auto raw = weights[idx];
            auto e = s[idx];
            for (int t = stripe; t < groups; t += stripes) {
                int8v b = expand<(rows == 64 && grf == 128)>(raw);
                float factor = half_scale(e);
                if constexpr (grf == 128 && rows == 64) {
                    // Keep the next panel read independent of loop control.
                    // The final iteration can safely reread its own panel.
                    idx += (t + stripes < groups) ? 16 * stripes : 0;
                    raw = weights[idx];
                    e = s[idx];
                } else if (t + stripes < groups) {
                    idx += 16 * stripes;
                    raw = weights[idx];
                    e = s[idx];
                }
                // The 2D message loads 32 rows and zero-pads the bottom tile.
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
                for (int j = 0; j < rows / 32; ++j) {
                    if constexpr (rows == 64 && grf == 128)
                        __builtin_IB_subgroup_block_read_prefetch_u8_m32k32v1(
                            reinterpret_cast<intptr_t>(a), k - 1, m - 1, k - 1,
                            coord{(t + 3 * stripes) * 32, r + j * 32}, 4);
                    auto block = __builtin_IB_subgroup_block_read_flat_u8_m32k32v1(
                        reinterpret_cast<intptr_t>(a), k - 1, m - 1, k - 1,
                        coord{t * 32, r + j * 32});
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        short8 x;
#pragma unroll
                        for (int p = 0; p < 8; ++p) x[p] = block[i * 8 + p];
                        int8v dot;
                        asm("{\n.decl A v_type=G type=UD num_elts=64 alias=<%2,0>\n"
                            "dpas.s8.s8.8.8 (M1, 16) %0.0 %%null.0 %1.0 A(0,0)\n}\n"
                            : "=rw"(dot) : "rw"(b), "rw"(x));
                        acc[j * 4 + i] += __builtin_convertvector(dot, float8) * factor;
                    }
                }
#else
                std::abort();
#endif
            }
            if constexpr (stripes == 1) {
#pragma unroll
                for (int i = 0; i < rows; ++i)
                    if (r + i < m) dst[(r + i) * n + c * 16 + lane] = acc[i / 8][i % 8];
            } else {
#pragma unroll
                for (int i = 0; i < rows; ++i)
                    partial[i * threads + stripe * 16 + lane] = acc[i / 8][i % 8];
                sycl::group_barrier(it.get_group());
                for (int i = stripe; i < rows && r + i < m; i += stripes) {
                    float x = 0;
#pragma unroll
                    for (int j = 0; j < stripes; ++j) x += partial[i * threads + j * 16 + lane];
                    dst[(r + i) * n + c * 16 + lane] = x;
                }
            }
        };
        handler.parallel_for(sycl::nd_range<1>(tiles * threads, threads),
                             MatrixKernel<grf, decltype(body)>{body});
    });
}
}

void int8(sycl::queue& q, const void* a, const uint8_t* w, const uint8_t* s,
          void* out, int m, int n, int k, int) {
    if (m <= 32) launch<32, 16>(q, a, w, s, out, m, n, k);
    else if (m <= 64) launch<32, 4>(q, a, w, s, out, m, n, k);
    // If fewer than eight subgroups per XVE launch, spend more GRFs on
    // scheduling independent DPAS messages instead of reserving occupancy.
    else if (((m + 63) / 64) * (n / 16) < 2048) launch<64, 1, 256>(q, a, w, s, out, m, n, k);
    else launch<64, 1>(q, a, w, s, out, m, n, k);
}
