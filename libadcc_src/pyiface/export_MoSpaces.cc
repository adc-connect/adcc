//
// Copyright (C) 2019 by the adcc authors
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
#include <pybind11/pybind11.h>  // Python.h must be included first, see python docs

#include "../MoSpaces.hh"
#include "ndarray.hh"
#include <pybind11/stl.h>

namespace libadcc {

namespace py = pybind11;

namespace {
ConstSpan<scalar_type> as_span(const NDArray<scalar_type, 1>& array,
                               const std::string& name) {
  if (!(array.flags() & py::array::c_style)) {
    throw py::type_error(name + " must be a C-contiguous array.");
  }
  return {array.data(), static_cast<size_t>(array.size())};
}
}  // namespace

void export_MoSpaces(py::module& m) {
  py::class_<MoSpaces, std::shared_ptr<MoSpaces>>(
        m, "MoSpaces",
        "Class setting up the molecular orbital index spaces and subspaces and exposing "
        "information about them. Python binding to :cpp:class:`libadcc::MoSpaces`.")
        .def(py::init([](const NDArray<scalar_type, 1>& occupation,
                         const NDArray<scalar_type, 1>& orbital_energies, bool restricted,
                         std::shared_ptr<const AdcMemory> adcmem,
                         std::vector<size_t> core_orbitals,
                         std::vector<size_t> frozen_core,
                         std::vector<size_t> frozen_virtual) {
               return std::make_shared<MoSpaces>(
                     as_span(occupation, "occupation"),
                     as_span(orbital_energies, "orbital_energies"), restricted,
                     std::move(adcmem), std::move(core_orbitals), std::move(frozen_core),
                     std::move(frozen_virtual));
             }),
             py::arg("occupation"), py::arg("orbital_energies"), py::arg("restricted"),
             py::arg("adcmem").none(false), py::arg("core_orbitals"),
             py::arg("frozen_core"), py::arg("frozen_virtual"),
             "Construct an MoSpaces object from the occupation numbers and orbital\n"
             "energies of all spin orbitals (host-program ordering: all alpha, then\n"
             "all beta orbitals). Both arrays are only read during construction.\n"
             "\n"
             "occupation        Occupation numbers (0 or 1), C-contiguous array.\n"
             "orbital_energies  Orbital energies, C-contiguous array.\n"
             "restricted        Are the orbitals the result of a restricted SCF, such\n"
             "                  that alpha and beta orbitals share the spatial part.\n"
             "adcmem            ADC memory keep-alive object to be used in all Tensors\n"
             "                  constructed using this MoSpaces object.\n"
             "core_orbitals     List of orbitals indices (in the full fock space,\n"
             "                  original ordering of the host-program), which defines "
             "                  the orbitals to be put into the core space, if any. The\n"
             "                  same number of alpha and beta orbitals should be\n"
             "                  selected. These will be forcibly occupied.\n"
             "frozen_core       List of orbital indices, which define the frozen core,\n"
             "                  i.e. those occupied orbitals, which do not take part in\n"
             "                  the ADC calculation. The same number of alpha and beta\n"
             "                  orbitals has to be selected.\n"
             "frozen_virtual    List of orbital indices, which the frozen virtuals,\n"
             "                  i.e. those virtual orbitals, which do not take part\n"
             "                  in the ADC calculation. The same number of alpha and "
             "                  beta orbitals has to be selected.\n")
        //
        .def("n_orbs", &MoSpaces::n_orbs, py::arg("space"),
             "The number of orbitals in a particular orbital subspace")
        .def("n_orbs_alpha", &MoSpaces::n_orbs_alpha, py::arg("space"),
             "The number of alpha orbitals in a particular orbital subspace")
        .def("n_orbs_beta", &MoSpaces::n_orbs_beta, py::arg("space"),
             "The number of beta orbitals in a particular orbital subspace")
        //
        .def_readonly("point_group", &MoSpaces::point_group,
                      "The name of the point group for which the data in this "
                      "class has been set up.")
        .def_readonly("irreps", &MoSpaces::irreps,
                      "The irreducible representations in the point group to "
                      "which this class has been set up.")
        .def_readonly("restricted", &MoSpaces::restricted,
                      "Are the orbitals resulting from a restricted SCF calculation, "
                      "such that alpha and beta electron share the same spatial part.")
        .def_readonly("subspaces", &MoSpaces::subspaces,
                      "The list of all orbital subspaces known to this object.")
        .def_readonly("subspaces_occupied", &MoSpaces::subspaces_occupied,
                      "The list of occupied orbital subspaces known to this object.")
        .def_readonly("subspaces_virtual", &MoSpaces::subspaces_virtual,
                      "The list of virtual orbital subspaces known to this object.")
        .def_property_readonly("has_core_occupied_space",
                               &MoSpaces::has_core_occupied_space,
                               "Does this object have a core-occupied space (i.e. is it "
                               "ready for core-valence separation)?")
        .def_property_readonly("irrep_totsym", &MoSpaces::irrep_totsym,
                               "Return the totally symmetric irreducible representation.")
        //
        .def_readonly(
              "map_index_hf_provider", &MoSpaces::map_index_hf_provider,
              "Contains for each orbital space (e.g. f, o1) a mapping from the indices\n"
              "used inside the respective space to the molecular orbital index\n"
              "convention used in the host program, i.e. to the ordering of teh arrays\n"
              "passed on construction.")
        .def_readonly(
              "map_block_start", &MoSpaces::map_block_start,
              "Contains for each orbital space the indices at which a new tensor block "
              "starts. Thus this list contains at least on index, namely 0.")
        .def_readonly(
              "map_block_irrep", &MoSpaces::map_block_irrep,
              "Contains for each orbital space the mapping from each *block* used inside "
              "the space to the irreducible representation it correspond to.")
        .def_readonly(
              "map_block_spin", &MoSpaces::map_block_spin,
              "Contains for each orbital space the mapping from each *block* used inside "
              "the space to the spin it correspond to ('a' is alpha and 'b' is beta)")
        //
        // TODO describe function
        ;
}
}  // namespace libadcc
