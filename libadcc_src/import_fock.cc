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

#include "import_fock.hh"
#include "MoIndexTranslation.hh"
#include "exceptions.hh"
#include "make_symmetry.hh"
#include <memory>

namespace libadcc {

std::shared_ptr<Tensor> import_fock(const BlockFiller& fill_fock_ff,
                                    const std::shared_ptr<const MoSpaces>& mo_ptr,
                                    const std::string& space,
                                    real_type symmetry_tolerance,
                                    bool symmetry_check_on_import) {
  std::unique_ptr<MoIndexTranslation> trans_ptr;
  try {
    trans_ptr.reset(new MoIndexTranslation(mo_ptr, space));
  } catch (const invalid_argument& inv) {
    throw invalid_argument("Invalid fock space string: " + std::string(inv.what()));
  }
  MoIndexTranslation& idxtrans = *trans_ptr;
  if (idxtrans.ndim() != 2) {
    throw invalid_argument("Invalid fock space string " + space +
                           ": Needs to consist of exactly 2 spaces.");
  }

  // Fock operator is symmetric wrt. index permutation and transforms
  // as the totally symmetric irrep
  const std::string symmetry = "hermitian";
  std::shared_ptr<Symmetry> sym_ptr =
        make_symmetry_operator(mo_ptr, space, symmetry, "1");
  std::shared_ptr<Tensor> fock = make_tensor_zero(sym_ptr);

  auto fock_generator = [&idxtrans, &fill_fock_ff](
                              const std::vector<std::pair<size_t, size_t>>& block,
                              scalar_type* buffer) {
    // Strides, which should be used to write data to buffer
    // and size of the buffer.
    const std::vector<size_t> blength{block[0].second - block[0].first,
                                      block[1].second - block[1].first};
    const std::vector<size_t> strides{blength[1], 1};
    const size_t buffer_size = strides[0] * blength[0];

    std::vector<RangeMapping> mappings = idxtrans.map_range_to_hf_provider(block);
    for (RangeMapping& map : mappings) {
      const SimpleRange& bidx  = map.from();  // Indices of the MO subspace block
      const SimpleRange& hfidx = map.to();    // Indices translated to HF provider

      // Compute offset and remaining buffer size
      size_t offset = 0;
      for (size_t i = 0; i < 2; ++i) {
        offset += (bidx.axis(i).start() - block[i].first) * strides[i];
      }
      const size_t size = buffer_size - offset;
      fill_fock_ff({{hfidx.axis(0).start(), hfidx.axis(0).end()},
                    {hfidx.axis(1).start(), hfidx.axis(1).end()}},
                   strides, buffer + offset, size);
    }
  };
  fock->import_from(fock_generator, symmetry_tolerance, symmetry_check_on_import);
  fock->set_immutable();

  return fock;
}

}  // namespace libadcc
