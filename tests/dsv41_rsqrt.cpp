// Independent host-side rounding certificate for the B70 output. Neither
// sqrt nor floating-point arithmetic enters the decision. Run via
// scripts/check_m6_rsqrt.py, outside the production kernel inventory.
#include <bit>
#include <cstdint>

using Wide = unsigned __int128;

// x = a * 2^(e-23), y = b * 2^(f-23). Test x * midpoint^2 on each
// side of y against one. A tie would require an odd factor >1 to
// divide a power of two. All positive finite x give normal answers.
static bool nearest(uint32_t x, uint32_t y) {
  if (y < 0x00800000u || y >= 0x7f800000u)
    return false;
  const int e = x < 0x00800000u ? -126 : int(x >> 23) - 127;
  const uint32_t a = (x & 0x007fffffu) | (x < 0x00800000u ? 0u : 0x00800000u);
  const int f = int(y >> 23) - 127;
  const uint32_t b = (y & 0x007fffffu) | 0x00800000u;
  const int shift = 71 - e - 2 * f;
  if (shift < 0 || shift > 125)
    return false;
  const uint32_t upper = 2 * b + 1;
  // The predecessor of a power of two has half the spacing.
  const int boundary = b == 0x00800000u;
  const uint32_t lower = (b << (1 + boundary)) - 1;
  return Wide(a) * lower * lower < (Wide(1) << (shift + 2 * boundary)) &&
         Wide(a) * upper * upper > (Wide(1) << shift);
}

extern "C" uint32_t mismatches(uint32_t start, const float *out, uint32_t n) {
  uint32_t bad = 0;
  for (uint32_t i = 0; i < n; ++i)
    bad += !nearest(start + i, std::bit_cast<uint32_t>(out[i]));
  return bad;
}
