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

/// The zonal series sum_{n=0}^{degree} c_n (radius / R)^n P_n(s) / R with the degree read from a table header, as a
/// bounded `for` whose exit is a break on the traced degree.
inline void zonalByInclusiveFor(const View<const double, extents<3, dyn>> position,
    const View<const std::int32_t, extents<dyn>> header, const View<const double, extents<dyn>> coefficients,
    aether::Uniform<Real> radius, View<double, extents<dyn>> potential, SampleIndex i)
{
    Vec3 r      = position[i].get();
    Real big    = aether::math::sqrt(r.dot(r));
    Real s      = r.get<2>() / big;
    Real shell  = radius / big;
    Int degree  = header.at(0, aether::edge::clamp);
    Real behind = 1.0;
    Real ahead  = s;
    Real power  = 1.0;
    Real total  = coefficients.at(0, aether::edge::clamp);
    Real order  = 1.0;
    for (int n = 1; n <= 8; ++n) {
        if (n > degree) {
            break;
        }
        power = power * shell;
        total = total + coefficients.at(n, aether::edge::clamp) * power * ahead;
        Real next = ((2.0 * order + 1.0) * s * ahead - order * behind) / (order + 1.0);
        behind    = ahead;
        ahead     = next;
        order     = order + 1.0;
    }
    potential[i] = total / big;
}

} // namespace pilot
