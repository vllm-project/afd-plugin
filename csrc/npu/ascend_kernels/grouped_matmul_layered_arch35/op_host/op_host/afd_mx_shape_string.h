// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the AFD plugin project
#pragma once
#include <sstream>
#include "exe_graph/runtime/tiling_context.h"

namespace afd::mx {
// ### PATCH START: format diagnostics without a private ops-base symbol.
inline std::string ShapeString(const gert::Shape &shape)
{
    std::ostringstream out;
    out << '[';
    for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
        if (dim != 0) {
            out << ", ";
        }
        out << shape.GetDim(dim);
    }
    out << ']';
    return out.str();
}
// ### PATCH END: format diagnostics without a private ops-base symbol.
} // namespace afd::mx
