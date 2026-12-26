// Two small kernels, in two parts of one translation unit, for the tests of write_derivative.
#pragma once
#include "aether/raise/real.h"

namespace tests {

using aether::Mutable;
using aether::PerSample;
using aether::Real;
using aether::Uniform;

/// The gain times the length of the vector (x, y), plus the distance between the two.
inline void gainedLength(PerSample<Real> x, PerSample<Real> y, Uniform<Real> gain, Mutable<Real> out) {
    out = gain * aether::math::sqrt(x * x + y * y) + aether::math::abs(x - y);
}

} // namespace tests
