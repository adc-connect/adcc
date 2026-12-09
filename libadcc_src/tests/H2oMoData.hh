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
#include "../config.hh"
#include <vector>

namespace libadcc {
namespace tests {

/** Occupation and orbital energies of water (restricted, 7 spatial orbitals) in
 *  host-program ordering: all alpha, then all beta orbitals. */
struct H2oMoData {
  std::vector<scalar_type> occupation = {1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0};
  std::vector<scalar_type> orben      = {
        -2.0233397420161026e+01, -1.2657145550718050e+00, -6.2926710042596645e-01,
        -4.4166801612481776e-01, -3.8764506899048456e-01, 6.0283939648336604e-01,
        7.6591832861501685e-01,  -2.0233397420161026e+01, -1.2657145550718050e+00,
        -6.2926710042596645e-01, -4.4166801612481776e-01, -3.8764506899048456e-01,
        6.0283939648336604e-01,  7.6591832861501685e-01};
  bool restricted = true;
};

}  // namespace tests
}  // namespace libadcc
