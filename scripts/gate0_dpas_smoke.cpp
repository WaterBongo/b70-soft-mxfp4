#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace syclex = sycl::ext::oneapi::experimental::matrix;

template <typename TA, typename TB, typename TC, int M, int N, int K>
bool test_dpas(sycl::queue &q, const char *label) {
  constexpr int ROWS = 64, COLS = 64, INNER = 64;
  std::vector<TA> A(ROWS * INNER);
  std::vector<TB> B(INNER * COLS);
  std::vector<TC> C(ROWS * COLS, TC(0));
  std::vector<TC> Ref(ROWS * COLS, TC(0));

  for (int i = 0; i < ROWS * INNER; ++i) A[i] = static_cast<TA>((i % 7) - 3);
  for (int i = 0; i < INNER * COLS; ++i) B[i] = static_cast<TB>(((i * 3) % 5) - 2);

  for (int r = 0; r < ROWS; ++r)
    for (int c = 0; c < COLS; ++c) {
      double acc = 0.0;
      for (int k = 0; k < INNER; ++k)
        acc += static_cast<double>(A[r * INNER + k]) * static_cast<double>(B[k * COLS + c]);
      Ref[r * COLS + c] = static_cast<TC>(acc);
    }

  TA *dA = sycl::malloc_device<TA>(A.size(), q);
  TB *dB = sycl::malloc_device<TB>(B.size(), q);
  TC *dC = sycl::malloc_device<TC>(C.size(), q);
  q.memcpy(dA, A.data(), A.size() * sizeof(TA));
  q.memcpy(dB, B.data(), B.size() * sizeof(TB));
  q.memset(dC, 0, C.size() * sizeof(TC));
  q.wait();

  constexpr int SG_SIZE = 16;
  sycl::range<2> global(ROWS / M, (COLS / N) * SG_SIZE);
  sycl::range<2> local(1, SG_SIZE);

  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<2>(global, local),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
          auto sg = item.get_sub_group();
          int tile_m = item.get_group(0) * M;
          int tile_n = item.get_group(1) * N;

          syclex::joint_matrix<sycl::sub_group, TC, syclex::use::accumulator, M, N> acc;
          syclex::joint_matrix_fill(sg, acc, TC(0));

          for (int k = 0; k < INNER; k += K) {
            syclex::joint_matrix<sycl::sub_group, TA, syclex::use::a, M, K, syclex::layout::row_major> sub_a;
            syclex::joint_matrix<sycl::sub_group, TB, syclex::use::b, K, N, syclex::layout::row_major> sub_b;
            syclex::joint_matrix_load(
                sg, sub_a,
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(dA) +
                    tile_m * INNER + k,
                INNER);
            syclex::joint_matrix_load(
                sg, sub_b,
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(dB) +
                    k * COLS + tile_n,
                COLS);
            syclex::joint_matrix_mad(sg, acc, sub_a, sub_b, acc);
          }

          syclex::joint_matrix_store(
              sg, acc,
              sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(dC) +
                  tile_m * COLS + tile_n,
              COLS, syclex::layout::row_major);
        });
  }).wait();

  q.memcpy(C.data(), dC, C.size() * sizeof(TC)).wait();
  sycl::free(dA, q);
  sycl::free(dB, q);
  sycl::free(dC, q);

  double max_err = 0.0;
  int bad = 0;
  for (int i = 0; i < ROWS * COLS; ++i) {
    double err = std::abs(static_cast<double>(C[i]) - static_cast<double>(Ref[i]));
    if (err > max_err) max_err = err;
    if (err > 1e-2) bad++;
  }
  std::cout << "  [DPAS " << label << "] max_err=" << max_err << " bad=" << bad << "/" << (ROWS * COLS)
            << (bad == 0 ? " PASS" : " FAIL") << "\n";
  return bad == 0;
}

int main() {
  sycl::queue q(sycl::gpu_selector_v);
  auto dev = q.get_device();
  std::cout << "Device: " << dev.get_info<sycl::info::device::name>() << "\n";
  std::cout << "Driver: " << dev.get_info<sycl::info::device::driver_version>() << "\n";
  bool has_matrix = dev.has(sycl::aspect::ext_intel_matrix);
  std::cout << "has(aspect::ext_intel_matrix): " << (has_matrix ? "YES" : "NO") << "\n";
  if (!has_matrix) return 1;

  bool ok = true;
  ok &= test_dpas<sycl::half, sycl::half, float, 8, 16, 16>(q, "FP16 8x16x16->FP32");
  ok &= test_dpas<sycl::ext::oneapi::bfloat16, sycl::ext::oneapi::bfloat16, float, 8, 16, 16>(q, "BF16 8x16x16->FP32");
  ok &= test_dpas<int8_t, int8_t, int32_t, 8, 16, 32>(q, "INT8 8x16x32->INT32");
  return ok ? 0 : 1;
}
