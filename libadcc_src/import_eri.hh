//
// Copyright (C) 2020 by the adcc authors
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
#include "BlockFiller.hh"
#include "MoSpaces.hh"
#include "Tensor.hh"
#include "config.hh"
#include <memory>
#include <string>

namespace libadcc {

/** Import the (antisymmetrised) electron-repulsion integral tensor in physicists'
 *  indexing convention for the given four-space MO string (e.g. "o1o1v1v1").
 *
 *  If phys_antisym_filler is true, fill_eri supplies the antisymmetrised ERI directly in
 *  physicists' indexing convention. Otherwise fill_eri is expected to supply the
 *  non-antisymmetrised ERI in chemists' indexing convention, and the
 *  antisymmetrisation is performed internally. */
std::shared_ptr<Tensor> import_eri(const BlockFiller& fill_eri, bool phys_antisym_filler,
                                   const std::shared_ptr<const MoSpaces>& mo_ptr,
                                   const std::string& space, real_type symmetry_tolerance,
                                   bool symmetry_check_on_import);

}  // namespace libadcc
