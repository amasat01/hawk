// Kernels in native C++ whose derivatives the derivative-writing tests write back as C++.
#pragma once
#include <cstdint>

#include "aether/accum/SampleReduce.h"
#include "aether/accum/Scatter.h"
#include "aether/expr/Assign.h"
#include "aether/expr/Terminated.h"
#include "aether/expr/nodes/Constant.h"
#include "aether/group/Group.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/expr/Operations.h"
#include "aether/expr/nodes/Geometric.h"
#include "aether/view/Edge.h"
#include "aether/view/Filter.h"
#include "aether/view/Item.h"
#include "aether/view/View.h"

namespace tests {

using aether::Mutable;
using aether::PerSample;
using aether::Real;
using aether::SampleIndex;
using aether::View;
using aether::dyn;
using aether::extents;

/// The share of each lane in the sum of the squares over its group of eight lanes.
inline void shareOfSquares(PerSample<Real> x, Mutable<Real> y) {
    aether::Group g = aether::group(aether::lanes(8));
    Real square = x * x;
    y = square / g.sum(square);
}

/// A table read at a computed row under the clamp rule and one row on under the wrap rule, scaled by a value.
inline void tableRead(const View<const std::int32_t, extents<dyn>> row, const View<const double, extents<dyn>> table,
                      PerSample<Real> x, Mutable<Real> y, SampleIndex i) {
    aether::Int r = row[i].eval<>();
    y = table.at(r, aether::edge::clamp) * x + table.at(r + 1, aether::edge::wrap);
}

/// A table read at a computed row and at the next one, both under the clamp rule, scaled by a value.
inline void tableClamped(const View<const std::int32_t, extents<dyn>> row, const View<const double, extents<dyn>> table,
                         PerSample<Real> x, Mutable<Real> y, SampleIndex i) {
    aether::Int r = row[i].eval<>();
    y = table.at(r, aether::edge::clamp) * x + table.at(r + 1, aether::edge::clamp);
}

/// A table read at a real position, interpolated linearly under the wrap rule; and the same read under the clamp and zero
/// rules, and at the nearest element.
inline void tableSample(PerSample<Real> position, const View<const double, extents<dyn>> table, Mutable<Real> wrapped,
                        Mutable<Real> clamped, Mutable<Real> zeroed, Mutable<Real> nearest) {
    wrapped = table.sample(position, aether::filter::linear, aether::edge::wrap);
    clamped = table.sample(position, aether::filter::linear, aether::edge::clamp);
    zeroed = table.sample(position, aether::filter::linear, aether::edge::zero);
    nearest = table.sample(position, aether::filter::nearest, aether::edge::clamp);
}

/// The gain times a cross-product component of two 3-vectors, plus the product of their last components.
inline void vectorComponents(const View<const double, extents<3, dyn>> a, const View<const double, extents<3, dyn>> b,
                             aether::Uniform<Real> gain, Mutable<Real> y, SampleIndex i) {
    y = gain * (a[i].eval<0>() * b[i].eval<1>() - a[i].eval<1>() * b[i].eval<0>()) + a[i].eval<2>() * b[i].eval<2>();
}

/// A group along the `col` axis of a launch with a `row` axis: the largest value, or zero when no value of the group
/// is above one half.
inline void groupAlongAxis(aether::Axis<aether::dyn> row, aether::Axis<4> col, PerSample<Real> x, Mutable<Real> y) {
    aether::Group g = aether::group(aether::over(col));
    y = g.any(x > 0.5) ? g.max(x) : Real(0.0);
}

/// A sample is finished once twice its value is above three.
inline void finishAbove(PerSample<Real> x, Mutable<Real> y, aether::Terminated terminated) {
    y = x * 2.0;
    terminated = y > 3.0;
}

/// The gain times the dot product of two 3-vectors, and the length of their difference.
inline void dotAndGap(const View<const double, extents<3, dyn>> a, const View<const double, extents<3, dyn>> b,
                      aether::Uniform<Real> gain, Mutable<Real> y, SampleIndex i) {
    aether::Item<Real, 3> u = a[i].get();
    aether::Item<Real, 3> v = b[i].get();
    aether::Item<Real, 3> gap = u - v;
    y = gain * u.dot(v) + gap.norm();
}

/// The values added into bins by key.
inline void scatterTotals(const View<const std::int32_t, extents<dyn>> key, const View<const double, extents<dyn>> value,
                          View<double, extents<dyn>> bins, SampleIndex i) {
    aether::scatter(bins)[key[i].eval<>()] += value[i].eval<>();
}

/// One more than the sum of the values over the run, stored once into the one cell of a plane.
inline void runTotalShifted(PerSample<Real> x, View<double, extents<dyn>> f) {
    f(0) = aether::sum(x) + 1.0;
}

/// The gain times the product of the component sum of a vector and the component sum of the sum of two.
inline void vectorTotals(const View<const double, extents<3, dyn>> a, const View<const double, extents<3, dyn>> b,
                         aether::Uniform<Real> gain, Mutable<Real> y, SampleIndex i) {
    aether::Item<Real, 3> u = a[i].get();
    aether::Item<Real, 3> v = b[i].get();
    aether::Item<Real, 3> both = u + v;
    y = gain * (u.sum() * both.sum());
}

} // namespace tests
