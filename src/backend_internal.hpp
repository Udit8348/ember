#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ember::detail {

inline void validate_matvec_shape(std::size_t weight_count, std::size_t columns,
                                  std::size_t rows) {
    if ((columns != 0 && rows > std::numeric_limits<std::size_t>::max() / columns) ||
        weight_count != rows * columns) {
        throw std::invalid_argument("matvec weights must have output.size() * input.size() elements");
    }
}

} // namespace ember::detail
