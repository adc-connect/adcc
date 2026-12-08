//
// Copyright (C) 2026 by the adcc authors
//
// This file is part of adcc.
//
// adcc is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published
// by the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// adcc is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with adcc. If not, see <http://www.gnu.org/licenses/>.
//

#pragma once
#include "config.hh"
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace libadcc {

/** Callback which fills a block of a tensor given as a flat buffer.
 *
 * \param ranges  Half-open [start, end) index range to fill, one pair per axis.
 * \param strides Stride (in elements) of each axis within buffer.
 * \param buffer  Flat output buffer to write into.
 * \param size    Number of elements buffer holds.
 */
using BlockFiller =
      std::function<void(const std::vector<std::pair<size_t, size_t>>& ranges,
                         const std::vector<size_t>& strides, scalar_type* buffer,
                         size_t size)>;

}  // namespace libadcc
