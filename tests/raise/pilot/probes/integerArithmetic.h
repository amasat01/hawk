// One probe kernel of the pilot, alone in its file: the reader sets aside a whole file it cannot read.
#pragma once

#include <cstdint>

#include "../gravity.h"

namespace pilot {

/// A traced integer read from a table header, multiplied by a plain integer and converted to a real.
inline void integerArithmetic(const View<const std::int32_t, extents<dyn>> header, View<double, extents<dyn>> out,
    SampleIndex i)
{
    Int degree = header.at(0, aether::edge::clamp);
    Int twice  = 2 * degree;
    out[i]     = Real(twice);
}

} // namespace pilot
