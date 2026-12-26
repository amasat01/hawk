// Small kernels in native C++ that the raise tests turn into hawk kernels.
#pragma once
#include "aether/raise/real.h"

namespace tests {

using aether::Mutable;
using aether::PerSample;
using aether::Real;
using aether::Uniform;

/// Straight arithmetic with a uniform.
inline void scaled(PerSample<Real> x, PerSample<Real> y, Uniform<Real> k, Mutable<Real> out) {
    out = k * x * y + x - 0.5 * y;
}

/// An if / else on a traced value.
inline void clamped(PerSample<Real> v, Uniform<Real> limit, Mutable<Real> out) {
    Real r = v * 2.0;
    if (v > limit) {
        r = limit + v * 0.5;
    } else {
        r = r - limit;
    }
    out = r;
}

/// A loop of at most eight steps that stops early.
inline void newton(PerSample<Real> v, Mutable<Real> out) {
    Real root = v;
    for (int i = 0; i < 8; ++i) {
        root = 0.5 * (root + v / root);
        if (aether::math::abs(root * root - v) < 1e-12) {
            break;
        }
    }
    out = root;
}

/// Math calls.
inline void magnitude(PerSample<Real> x, PerSample<Real> y, Mutable<Real> out) {
    out = aether::math::sqrt(x * x + y * y) + aether::math::abs(x - y);
}

} // namespace tests
