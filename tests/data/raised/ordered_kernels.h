// Kernels in native C++ that fold in sample order: a sum over all the samples and a scatter by key.
#pragma once
#include <cstdint>

#include "aether/accum/SampleReduce.h"
#include "aether/accum/Scatter.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/View.h"

namespace tests {

using aether::Mutable;
using aether::PerSample;
using aether::Real;
using aether::SampleIndex;
using aether::View;
using aether::dyn;
using aether::extents;

/// Each sample's value plus the sum of every value, added in sample order.
inline void orderedTotal(PerSample<Real> x, Mutable<Real> y) {
    y = x + aether::sum(x, aether::contract::ordered);
}

/// The values added into bins by key, each bin's values added in sample order.
inline void orderedBins(const View<const std::int32_t, extents<dyn>> key,
                        const View<const double, extents<dyn>> value, View<double, extents<dyn>> bins,
                        SampleIndex i) {
    aether::scatter(bins, aether::contract::ordered)[key[i].eval<>()] += value[i].eval<>();
}

} // namespace tests
