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

/// The launch's own terminated mask, read inside the kernel.
inline void j2GravityReadsMask(const View<const double, extents<3, dyn>> position,
    const View<const double, extents<3, dyn>> centre, aether::Terminated terminated, aether::Uniform<Real> mu,
    aether::Uniform<Real> radius, aether::Uniform<Real> j2, View<double, extents<3, dyn>> acceleration,
    SampleIndex i)
{
    Vec3 r = position[i].get() - centre[i].get();
    if (!terminated) {
        acceleration[i] = zonalAcceleration(r, mu, radius, j2);
    }
}

} // namespace pilot
