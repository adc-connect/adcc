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
#include <pybind11/typing.h>  // Python.h must be included first, see python docs

#include "../BlockFiller.hh"
#include "../config.hh"
#include "../exceptions.hh"
#include "../import_eri.hh"
#include "../import_fock.hh"
#include "ndarray.hh"
#include <array>

namespace libadcc {

namespace py = pybind11;

namespace {

using PyFiller2D = py::typing::Callable<void(py::typing::Tuple<py::slice, py::slice>,
                                             NDArray<scalar_type, 2>)>;
using PyFiller4D = py::typing::Callable<void(
      py::typing::Tuple<py::slice, py::slice, py::slice, py::slice>,
      NDArray<scalar_type, 4>)>;

/** Wrap a python fill callback '(slices, out) -> None' as a BlockFiller.
 * The callback has to receive a writeable view into the buffer without any copies.*/
template <size_t N, typename PyFiller>
BlockFiller wrap_filler(PyFiller filler) {
  return [filler](const std::vector<std::pair<size_t, size_t>>& ranges,
                  const std::vector<size_t>& strides, scalar_type* buffer, size_t size) {
    if (ranges.size() != N || strides.size() != N) {
      throw dimension_mismatch("Expected " + std::to_string(N) +
                               " ranges and strides, got " +
                               std::to_string(ranges.size()) + " ranges and " +
                               std::to_string(strides.size()) + " strides.");
    }
    std::array<py::ssize_t, N> shape;
    std::array<py::ssize_t, N> byte_strides;
    py::tuple slices(N);
    // offset of the last element written: has to fit in the buffer
    size_t last = 0;
    for (size_t i = 0; i < N; ++i) {
      const size_t length = ranges[i].second - ranges[i].first;
      if (length == 0) return;  // nothing to import
      shape[i]        = static_cast<py::ssize_t>(length);
      byte_strides[i] = static_cast<py::ssize_t>(strides[i] * sizeof(scalar_type));
      slices[i]       = py::slice(static_cast<py::ssize_t>(ranges[i].first),
                                  static_cast<py::ssize_t>(ranges[i].second), 1);
      last += (length - 1) * strides[i];
    }
    if (last >= size) {
      throw dimension_mismatch("Ranges and strides need a buffer of at least " +
                               std::to_string(last + 1) + " elements, but got " +
                               std::to_string(size) + ".");
    }
    auto base = py::memoryview::from_memory(
          buffer, static_cast<py::ssize_t>(size * sizeof(scalar_type)));
    NDArray<scalar_type, N> out(shape, byte_strides, buffer, base);
    py::object ret = filler(slices, out);
    if (!ret.is_none()) {
      throw py::type_error(
            "filler callback returned " +
            py::str(py::type::of(ret).attr("__name__")).cast<std::string>() +
            ". It must write into 'out' in place and return None.");
    }
  };
};

}  // namespace

void export_import_hf(py::module& m) {
  m.def(
        "import_fock",
        [](PyFiller2D filler, std::shared_ptr<const MoSpaces> mospaces,
           const std::string& space, real_type symmetry_tolerance,
           bool symmetry_check_on_import) {
          return import_fock(wrap_filler<2>(filler), mospaces, space, symmetry_tolerance,
                             symmetry_check_on_import);
        },
        py::arg("filler"), py::arg("mospaces").none(false), py::arg("space"),
        py::arg("symmetry_tolerance"), py::arg("symmetry_check_on_import"),
        "Import the canonical Fock matrix block ``space`` (e.g. ``o1v1``) as an "
        "immutable Tensor.\n\n"
        "filler      Callback ``filler(slices, out)`` writing the Fock matrix entries "
        "for ``slices`` (host-program spin-orbital indices) in place into ``out``. Must "
        "return None.\n"
        "mospaces  MoSpaces object\n"
        "space     Space string of the block\n"
        "symmetry_tolerance  Tolerance for the symmetry check and for treating blocks as "
        "zero\n"
        "symmetry_check_on_import  Whether to check the symmetry of the imported data");
  m.def(
        "import_eri",
        [](PyFiller4D filler, bool phys_antisym_filler,
           std::shared_ptr<const MoSpaces> mospaces, const std::string& space,
           real_type symmetry_tolerance, bool symmetry_check_on_import) {
          return import_eri(wrap_filler<4>(filler), phys_antisym_filler, mospaces, space,
                            symmetry_tolerance, symmetry_check_on_import);
        },
        py::arg("filler"), py::arg("phys_antisym_filler"),
        py::arg("mospaces").none(false), py::arg("space"), py::arg("symmetry_tolerance"),
        py::arg("symmetry_check_on_import"),
        "Import the antisymmetrised ERI block ``space`` (e.g. ``o1o1v1v1``) in "
        "physicists' notation as an immutable Tensor.\n\n"
        "filler      Callback ``filler(slices, out)`` writing the ERI entries for "
        "``slices`` (host-program spin-orbital indices) in place into ``out``. Must "
        "return None. If ``phys_antisym_filler`` is True, ``filler`` is expected to "
        "supply the antisymmetrised ERI in physicists' notation <pq||rs>. Otherwise it "
        "supplies the plain ERI in chemists' notation (pq|rs), and the "
        "antisymmetrisation is done internally.\n"
        "phys_antisym_filler  Selects the convention of ``filler`` (see above)\n"
        "mospaces  MoSpaces object\n"
        "space     Space string of the block (4 spaces)\n"
        "symmetry_tolerance  Tolerance for the symmetry check and for treating blocks as "
        "zero\n"
        "symmetry_check_on_import  Whether to check the symmetry of the imported data");
}

}  // namespace libadcc
