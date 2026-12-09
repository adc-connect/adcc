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
#include <cstddef>
#include <vector>

namespace libadcc {

/** Read-only, non-owning view onto contiguous memory: the subset of C++20
 *  std::span<const T> that libadcc needs. The viewed memory must outlive the view.
 */
template <typename T>
class ConstSpan {
 public:
  ConstSpan(const T* data, size_t size) : m_data{data}, m_size{size} {}

  /** Implicit, like std::span. A temporary vector lives until the end of the full
   *  expression, so passing one as a function argument is safe; storing the view is not.
   */
  ConstSpan(const std::vector<T>& vec) : ConstSpan(vec.data(), vec.size()) {}

  const T* data() const { return m_data; }
  size_t size() const { return m_size; }
  const T& operator[](size_t i) const { return m_data[i]; }
  const T* begin() const { return m_data; }
  const T* end() const { return m_data + m_size; }

 private:
  const T* m_data;
  size_t m_size;
};

}  // namespace libadcc
