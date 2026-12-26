// A kernel of one input whose derivative the CMake test writes and builds.
#pragma once
#include "aether/raise/real.h"
#include "gain.h"

namespace scaling {

/// The gain times the cube.
inline void cubic(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {
    y = CUBIC_GAIN * x * x * x;
}

} // namespace scaling
