## vi: tabstop=4 shiftwidth=4 softtabstop=4 expandtab
## ---------------------------------------------------------------------
##
## Copyright (C) 2026 by the adcc authors
##
## This file is part of adcc.
##
## adcc is free software: you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published
## by the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## adcc is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
## GNU General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with adcc. If not, see <http://www.gnu.org/licenses/>.
##
## ---------------------------------------------------------------------
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from adcc.backends.DataHfProvider import DataHfProvider
from adcc.MolecularOrbitals import MolecularOrbitals
from adcc.MoSpaces import MoSpaces
from adcc.typing import Array1D, Array2D

from . import testcases
from .testdata_cache import testdata_cache


class CountingHfProvider(DataHfProvider):
    """Counts the calls to fill_orbcoeff_fb and fill_orben_f."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        super().__init__(data)
        self.n_fill = 0
        self.n_fill_orben = 0

    def fill_orbcoeff_fb(self, out: Array2D) -> None:
        self.n_fill += 1
        super().fill_orbcoeff_fb(out)

    def fill_orben_f(self, out: Array1D) -> None:
        self.n_fill_orben += 1
        super().fill_orben_f(out)


hfdata_cases: list[tuple[str, str]] = [
    (tc.file_name, case)
    for tc in testcases.get_by_filename("h2o_sto3g", "cn_sto3g")
    for case in tc.cases
]


def make_case(
    system: str, case: str, symmetry_check_on_import: bool = False
) -> tuple[dict, MolecularOrbitals]:
    test_case = testcases.get_by_filename(system).pop()
    data = testdata_cache._load_hfdata(system)
    hf = DataHfProvider(data)
    mospaces = MoSpaces(
        hf,
        core_orbitals=test_case.core_orbitals if "cvs" in case else None,
        frozen_core=test_case.frozen_core if "fc" in case else None,
        frozen_virtual=test_case.frozen_virtual if "fv" in case else None,
    )
    mo = MolecularOrbitals(hf, mospaces, symmetry_check_on_import=symmetry_check_on_import)
    return data, mo


def make_molecular_orbitals() -> tuple[CountingHfProvider, MolecularOrbitals]:
    hf = CountingHfProvider(testdata_cache._load_hfdata("h2o_sto3g"))
    mospaces = MoSpaces(hf)  # reads the orbital energies once
    hf.n_fill_orben = 0
    return hf, MolecularOrbitals(hf, mospaces)


class TestCoefficients:
    @pytest.mark.parametrize("symmetry_check", [False, True])
    @pytest.mark.parametrize("system,case", hfdata_cases)
    def test_values(self, system: str, case: str, symmetry_check: bool) -> None:
        # regression against the data dumped from the former implementation
        _, mo = make_case(system, case, symmetry_check)
        ref = testdata_cache.hfimport(system, case)["orbital_coefficients"]
        assert sorted(ref) == sorted(ss + "b" for ss in mo.mospaces.subspaces)
        for space, ref_coefficients in ref.items():
            coefficients = mo.coefficients(space).to_ndarray()
            assert_array_equal(coefficients, ref_coefficients)
            # the spin variants are the two halves of the block diagonal tensor
            alpha = mo.coefficients_alpha(space).to_ndarray()
            beta = mo.coefficients_beta(space).to_ndarray()
            assert_array_equal(np.hstack([alpha, beta]), coefficients)

    def test_lazy(self) -> None:
        hf, mo = make_molecular_orbitals()
        assert hf.n_fill == 0
        mo.coefficients("o1b")
        assert hf.n_fill == 1
        assert hf.n_fill_orben == 0
        for ss in mo.mospaces.subspaces:
            for spin in (None, "a", "b"):
                mo.coefficients(ss + "b", spin)
        assert hf.n_fill == 1

    @pytest.mark.parametrize("space", ["o1", "x1b", "o1o1"])
    def test_invalid_space(self, space: str) -> None:
        _, mo = make_molecular_orbitals()
        with pytest.raises(ValueError):
            mo.coefficients(space)

    def test_invalid_spin(self) -> None:
        _, mo = make_molecular_orbitals()
        with pytest.raises(ValueError):
            mo.coefficients("o1b", spin="c")  # type: ignore

    def test_immutable(self) -> None:
        _, mo = make_molecular_orbitals()
        tensor = mo.coefficients("o1b")
        with pytest.raises(RuntimeError, match="Immutable"):
            tensor.set_from_ndarray(np.zeros(tensor.shape), 1e-14)


class TestEnergies:
    @pytest.mark.parametrize("symmetry_check", [False, True])
    @pytest.mark.parametrize("system,case", hfdata_cases)
    def test_values(self, system: str, case: str, symmetry_check: bool) -> None:
        # regression against the data dumped from the former C++ import
        _, mo = make_case(system, case, symmetry_check)
        ref = testdata_cache.hfimport(system, case)["orbital_energies"]
        assert sorted(ref) == sorted(mo.mospaces.subspaces)
        for space, ref_energies in ref.items():
            assert_array_equal(mo.energies(space).to_ndarray(), ref_energies)

    def test_lazy(self) -> None:
        hf, mo = make_molecular_orbitals()
        assert hf.n_fill_orben == 0
        mo.energies("o1")
        assert hf.n_fill_orben == 1
        assert hf.n_fill == 0
        for ss in mo.mospaces.subspaces:
            mo.energies(ss)
        assert hf.n_fill_orben == 1

    @pytest.mark.parametrize("space", ["o1b", "x1", "o1o1", "o2"])
    def test_invalid_space(self, space: str) -> None:
        _, mo = make_molecular_orbitals()
        with pytest.raises(ValueError):
            mo.energies(space)

    def test_immutable(self) -> None:
        _, mo = make_molecular_orbitals()
        tensor = mo.energies("o1")
        with pytest.raises(RuntimeError, match="Immutable"):
            tensor.set_from_ndarray(np.zeros(tensor.shape), 1e-14)


def test_import_all() -> None:
    hf, mo = make_molecular_orbitals()
    mo.import_all()
    assert (hf.n_fill, hf.n_fill_orben) == (1, 1)
    mo.import_all()
    mo.coefficients("o1b")
    mo.energies("o1")
    assert (hf.n_fill, hf.n_fill_orben) == (1, 1)


def test_timer() -> None:
    _, mo = make_molecular_orbitals()
    assert mo.timer.raw_data == {}
    mo.energies("o1")
    assert set(mo.timer.raw_data) == {"orbital_energies"}
    mo.coefficients("o1b")
    assert set(mo.timer.raw_data) == {"orbital_energies", "orbital_coefficients"}
