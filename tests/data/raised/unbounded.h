// A kernel whose loop states no bound: the raise refuses it.
#pragma once
#include "aether/raise/real.h"

namespace tests {

using aether::Mutable;
using aether::PerSample;
using aether::Real;

inline void unbounded(PerSample<Real> v, Mutable<Real> out) {
    Real r = v;
    while (r > 1.0) {
        r = r * 0.5;
    }
    out = r;
}

} // namespace tests
