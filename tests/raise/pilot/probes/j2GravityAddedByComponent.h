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

/// J2 gravity added componentwise to the plane, as the three scalar updates a force model with plain components
/// would write.
inline void j2GravityAddedByComponent(const View<const double, extents<3, dyn>> position,
    const View<const double, extents<3, dyn>> centre, aether::Uniform<Real> mu, aether::Uniform<Real> radius,
    aether::Uniform<Real> j2, View<double, extents<3, dyn>> acceleration, SampleIndex i)
{
    Vec3 r     = position[i].get() - centre[i].get();
    Vec3 local = zonalAcceleration(r, mu, radius, j2);
    acceleration[i].at(0) = acceleration[i].eval<0>() + local.get<0>();
    acceleration[i].at(1) = acceleration[i].eval<1>() + local.get<1>();
    acceleration[i].at(2) = acceleration[i].eval<2>() + local.get<2>();
}

} // namespace pilot
