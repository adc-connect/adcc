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
#include "BlockFiller.hh"
#include "MoSpaces.hh"
#include "Tensor.hh"
#include "config.hh"
#include <memory>
#include <string>

namespace libadcc {

/** Import the Fock matrix for the given MO space pair string (e.g. "o1o1"),
 *  calling fill_fock_ff to obtain the data for each contiguous block the
 *  host program needs to provide. */
std::shared_ptr<Tensor> import_fock(const BlockFiller& fill_fock_ff,
                                    const std::shared_ptr<const MoSpaces>& mo_ptr,
                                    const std::string& space,
                                    real_type symmetry_tolerance,
                                    bool symmetry_check_on_import);

}  // namespace libadcc
