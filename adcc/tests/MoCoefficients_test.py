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
import numpy as np
import pytest

from adcc.backends.DataHfProvider import DataHfProvider
from adcc.MoCoefficients import MoCoefficients
from adcc.MoSpaces import MoSpaces

from .testdata_cache import testdata_cache


class CountingHfProvider(DataHfProvider):
    """Counts the calls to fill_orbcoeff_fb."""

    def __init__(self, data):
        super().__init__(data)
        self.n_fill = 0

    def fill_orbcoeff_fb(self, out):
        self.n_fill += 1
        super().fill_orbcoeff_fb(out)


def make_mo_coefficients():
    hf = CountingHfProvider(testdata_cache._load_hfdata("h2o_sto3g"))
    return hf, MoCoefficients(hf, MoSpaces(hf))


class TestMoCoefficients:
    def test_lazy(self):
        hf, mo = make_mo_coefficients()
        assert hf.n_fill == 0
        mo.coefficients("o1b")
        assert hf.n_fill == 1
        for ss in mo.mospaces.subspaces:
            for spin in (None, "a", "b"):
                mo.coefficients(ss + "b", spin)
        assert hf.n_fill == 1

    def test_import_all(self):
        hf, mo = make_mo_coefficients()
        mo.import_all()
        assert hf.n_fill == 1
        mo.import_all()
        mo.coefficients("o1b")
        assert hf.n_fill == 1

    @pytest.mark.parametrize("space", ["o1", "x1b", "o1o1"])
    def test_invalid_space(self, space):
        _, mo = make_mo_coefficients()
        with pytest.raises(ValueError):
            mo.coefficients(space)

    def test_invalid_spin(self):
        _, mo = make_mo_coefficients()
        with pytest.raises(ValueError):
            mo.coefficients("o1b", spin="c")

    def test_immutable(self):
        _, mo = make_mo_coefficients()
        tensor = mo.coefficients("o1b")
        with pytest.raises(RuntimeError, match="Immutable"):
            tensor.set_from_ndarray(np.zeros(tensor.shape), 1e-14)
