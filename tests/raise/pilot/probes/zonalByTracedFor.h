// One probe kernel of the pilot, alone in its file: the reader sets aside a whole file it cannot read.
#pragma once

#include <cstdint>

#include "aether/expr/Assign.h"
#include "aether/expr/Operations.h"
#include "aether/expr/Terminated.h"
#include "aether/expr/nodes/Constant.h"
#include "aether/expr/nodes/Geometric.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"
#include "aether/view/Item.h"
#include "aether/view/View.h"
#include "../gravity.h"

namespace pilot {

/// A `for` whose trip count is the traced degree itself.
inline void zonalByTracedFor(const View<const double, extents<3, dyn>> position,
    const View<const std::int32_t, extents<dyn>> header, const View<const double, extents<dyn>> coefficients,
    aether::Uniform<Real> radius, View<double, extents<dyn>> potential, SampleIndex i)
{
    Vec3 r      = position[i].get();
    Real big    = aether::math::sqrt(r.dot(r));
    Int degree  = header.at(0, aether::edge::clamp);
    Real total  = coefficients.at(0, aether::edge::clamp);
    for (Int n = 1; n <= degree; n = n + 1) {
        total = total + coefficients.at(n, aether::edge::clamp) * radius / big;
    }
    potential[i] = total / big;
}

} // namespace pilot
