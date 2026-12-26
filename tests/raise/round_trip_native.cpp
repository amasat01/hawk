// Two kernels the author writer wrote from their IR (a clamped gather and the
// edge-rule kernel), built in a normal build and run on a 12-entry table with
// rows below, inside and above it. It prints each input and output array for
// round_trip_native_check.py to compare with NumPy. The macros
// ROUND_TRIP_GATHER and ROUND_TRIP_EDGES name the written texts (quoted paths).
#include <cstdint>
#include <cstdio>
#include <vector>

#include "aether/index/SampleIndex.h"

#include ROUND_TRIP_GATHER
#include ROUND_TRIP_EDGES

namespace {

constexpr std::size_t kLength  = 12;
constexpr int kLow             = -3;
constexpr int kHigh            = 14;
constexpr std::size_t kSamples = kHigh - kLow + 1;

template<class T>
void print(const char* name, const std::vector<T>& values)
{
    std::printf("%s %zu", name, values.size());
    for (T v : values)
        std::printf(" %.17g", static_cast<double>(v));
    std::printf("\n");
}

/// A view over `data` with `length` elements.
template<class V, class T>
V viewOver(T* data, std::size_t length)
{
    return V(data, typename V::mapping_type(typename V::extents_type(length)),
        aether::Device{ });
}

} // namespace

int main()
{
    using aether::dyn;
    using aether::extents;
    using aether::View;

    std::vector<std::int32_t> row(kSamples), inside(kSamples);
    for (std::size_t s = 0; s < kSamples; ++s) {
        row[s]    = kLow + static_cast<int>(s);
        inside[s] = static_cast<int>(s % kLength);
    }
    std::vector<double> table(kLength);
    for (std::size_t k = 0; k < kLength; ++k)
        table[k] = 1.0 + 0.25 * static_cast<double>(k * k);
    std::vector<double> gathered(kSamples), clamped(kSamples),
        wrapped(kSamples), raw(kSamples);
    std::vector<int> size(kSamples);

    const auto rows = viewOver<View<const std::int32_t, extents<dyn>>>(
        row.data(), kSamples);
    const auto insides = viewOver<View<const std::int32_t, extents<dyn>>>(
        inside.data(), kSamples);
    const auto tableView
        = viewOver<View<const double, extents<dyn>>>(table.data(), kLength);
    for (std::size_t s = 0; s < kSamples; ++s) {
        const auto at = aether::SampleIndex::make(s);
        roundtrip::gather(tableView, rows, gathered[s], at);
        roundtrip::tableEdges(tableView, rows, insides, clamped[s], wrapped[s],
            raw[s], size[s], at);
    }

    print("row", row);
    print("inside", inside);
    print("table", table);
    print("gathered", gathered);
    print("clamped", clamped);
    print("wrapped", wrapped);
    print("raw", raw);
    return 0;
}
