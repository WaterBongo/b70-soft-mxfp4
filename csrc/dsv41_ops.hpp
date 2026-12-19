#pragma once
#include "dsv41_common.hpp"
namespace dsv {
using U16 = uint16_t;
struct Mix {
  const float *matrix, *base, *scale;
};
inline constexpr int ExpertRows = 4;
struct Tile {
  int slot, first, count;
  bool tail;
};
struct Route {
  int expert;
  float coeff;
};
void a8(sycl::queue &, const U16 *, U16 *, int count);
void pack(sycl::queue &, const void *, void *, int n, int k, bool fp8);
void head(sycl::queue &, const U16 *, const Weight &, float *, int rows);
void greedy_token(sycl::queue &, const float *, int, int *);
void project_gate(sycl::queue &, const U16 *, const Weight &, float *, int rows);
void hc(sycl::queue &, const U16 *, const Mix &, float *, float *, int rows, int h);
void collapse(sycl::queue &, const U16 *, const float *, U16 *, int rows, int h);
void residual(sycl::queue &, const U16 *, const U16 *, const float *, U16 *, int rows, int h);
void embed(sycl::queue &, const U16 *, U16 *, float *, int rows, int h);
void eg_unpack(sycl::queue &, const uint8_t *, const uint8_t *, U16 *, int count);
void eg_gate(sycl::queue &, U16 *, const U16 *, const U16 *, const U16 *, int rows, int h);
void route(sycl::queue &, const float *, const float *, Route *, int rows);
void shared_silu(sycl::queue &, U16 *, const U16 *, int count);
void routed(sycl::queue &, const U16 *, const uint8_t *, const Route *, const Tile *, const int *,
            U16 *, U16 *, int num_tiles, int pairs, int h, int inter, bool decode);
void combine(sycl::queue &, const U16 *, const U16 *, const Route *, U16 *, int rows, int h);
} // namespace dsv
