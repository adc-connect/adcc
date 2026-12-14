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
from numpy.testing import assert_allclose

import libadcc
from adcc.backends import import_scf_results
from adcc.MoSpaces import MoSpaces

from . import testcases
from .testdata_cache import testdata_cache

test_cases = testcases.get_by_filename("h2o_sto3g", "cn_sto3g")
cases = [(case.file_name, c) for case in test_cases for c in case.cases]


def make_mospaces(system: str, case: str) -> MoSpaces:
    test_case = testcases.get_by_filename(system).pop()
    return MoSpaces(
        testdata_cache._load_hfdata(system),
        core_orbitals=test_case.core_orbitals if "cvs" in case else None,
        frozen_core=test_case.frozen_core if "fc" in case else None,
        frozen_virtual=test_case.frozen_virtual if "fv" in case else None,
    )


def antisymmetrised(fill_chem):
    """Filler of <pq||rs> = (pr|qs) - (ps|qr) on top of a filler of chemists' ERI."""

    def fill(slices, out):
        p, q, r, s = slices
        n_p, n_q, n_r, n_s = out.shape
        prqs = np.empty((n_p, n_r, n_q, n_s))
        fill_chem((p, r, q, s), prqs)
        psqr = np.empty((n_p, n_s, n_q, n_r))
        fill_chem((p, s, q, r), psqr)
        out[:] = np.einsum("prqs->pqrs", prqs) - np.einsum("psqr->pqrs", psqr)

    return fill


def random_filler():
    """Filler of random values without any symmetry."""
    rng = np.random.default_rng(1)

    def fill(slices, out):
        out[:] = rng.standard_normal(out.shape)

    return fill


# Class scoped: the MoSpaces only lives while the tests of one class with one
# (system, case) run (requires parametrize(..., scope="class") for system and case).
@pytest.fixture(scope="class")
def mospaces(system: str, case: str) -> MoSpaces:
    return make_mospaces(system, case)


@pytest.mark.parametrize("symmetry_check", [False, True])
@pytest.mark.parametrize("system,case", cases, scope="class")
class TestImportReferenceData:
    """Import of the stored HF data against the previously dumped reference."""

    def test_fock(self, system: str, case: str, symmetry_check: bool, mospaces: MoSpaces):
        hf = import_scf_results(testdata_cache._load_hfdata(system))
        reference = testdata_cache.hfimport(system, case)["fock"]
        for block, ref in reference.items():
            fock = libadcc.import_fock(
                hf.fill_fock_ff, mospaces, block, hf.conv_tol, symmetry_check
            )
            assert_allclose(fock.to_ndarray(), ref, atol=hf.conv_tol, err_msg=block)

    # Chemists' data: both chemists' routes of import_eri.cc (blocks with two equal
    # subspaces like o1o1v1v1 and all others like o1v1o1v1).
    def test_eri(self, system: str, case: str, symmetry_check: bool, mospaces: MoSpaces):
        self._check_eri(system, case, symmetry_check, mospaces, phys_antisym_filler=False)

    # Antisymmetrised data: the direct import route of import_eri.cc.
    # A separate test instead of a phys_antisym_filler parameter: an additional
    # function scoped parameter makes pytest run these tests in a second pass,
    # which sets up the class scoped mospaces fixture twice per (system, case).
    def test_eri_antisymmetrised(
        self, system: str, case: str, symmetry_check: bool, mospaces: MoSpaces
    ):
        self._check_eri(system, case, symmetry_check, mospaces, phys_antisym_filler=True)

    def _check_eri(self, system, case, symmetry_check, mospaces, phys_antisym_filler):
        hf = import_scf_results(testdata_cache._load_hfdata(system))
        fill = antisymmetrised(hf.fill_eri_ffff) if phys_antisym_filler else hf.fill_eri_ffff
        reference = testdata_cache.hfimport(system, case)["eri"]
        for block, ref in reference.items():
            eri = libadcc.import_eri(
                fill, phys_antisym_filler, mospaces, block, hf.conv_tol, symmetry_check
            )
            assert_allclose(eri.to_ndarray(), ref, atol=hf.conv_tol, err_msg=block)


def import_fock(mospaces, fill, block="o1v1", symmetry_check=False):
    return libadcc.import_fock(fill, mospaces, block, 1e-13, symmetry_check)


def import_eri(mospaces, fill, block="o1o1v1v1", phys_antisym_filler=False, symmetry_check=False):
    return libadcc.import_eri(fill, phys_antisym_filler, mospaces, block, 1e-13, symmetry_check)


@pytest.fixture(scope="class")
def h2o_gen():
    """MoSpaces of the generic h2o_sto3g case and the provider of the stored HF data."""
    hf = import_scf_results(testdata_cache._load_hfdata("h2o_sto3g"))
    return make_mospaces("h2o_sto3g", "gen"), hf


class TestImportErrors:
    @pytest.mark.parametrize("block", ["o1x1", "o1o1v1v1"])
    def test_fock_invalid_space(self, block: str, h2o_gen):
        mospaces, hf = h2o_gen
        with pytest.raises(ValueError, match="Invalid fock space string"):
            import_fock(mospaces, hf.fill_fock_ff, block)

    @pytest.mark.parametrize("block", ["o1o1v1x1", "o1v1"])
    def test_eri_invalid_space(self, block: str, h2o_gen):
        mospaces, hf = h2o_gen
        with pytest.raises(ValueError, match="Invalid ERI space string"):
            import_eri(mospaces, hf.fill_eri_ffff, block)

    @pytest.mark.parametrize("importer", [import_fock, import_eri])
    def test_filler_exception_propagates(self, importer, h2o_gen):
        class FillerError(Exception):
            pass

        def fill(slices, out):
            raise FillerError("raised inside the filler")

        with pytest.raises(FillerError, match="raised inside the filler"):
            importer(h2o_gen[0], fill)

    @pytest.mark.parametrize("importer", [import_fock, import_eri])
    def test_filler_must_return_none(self, importer, h2o_gen):
        def fill(slices, out):
            out[:] = 0.0
            return out

        with pytest.raises(TypeError, match="return None"):
            importer(h2o_gen[0], fill)

    # Random data breaks the symmetry between blocks (e.g. alpha and beta spin of the
    # restricted reference), which the check detects. A broken permutational symmetry
    # inside a single diagonal libtensor block is not detected by libtensor.
    @pytest.mark.parametrize("symmetry_check", [False, True])
    def test_fock_symmetry_check(self, symmetry_check: bool, h2o_gen):
        mospaces = h2o_gen[0]
        if symmetry_check:
            with pytest.raises(RuntimeError, match="Asymmetry"):
                import_fock(mospaces, random_filler(), "o1o1", symmetry_check=True)
        else:
            import_fock(mospaces, random_filler(), "o1o1", symmetry_check=False)

    @pytest.mark.parametrize("symmetry_check", [False, True])
    @pytest.mark.parametrize(
        "block,phys_antisym_filler",
        [("o1o1v1v1", True), ("o1o1v1v1", False), ("o1v1o1v1", False)],
    )
    def test_eri_symmetry_check(
        self, block: str, phys_antisym_filler: bool, symmetry_check: bool, h2o_gen
    ):
        mospaces = h2o_gen[0]
        if symmetry_check:
            with pytest.raises(RuntimeError, match="Asymmetry"):
                import_eri(mospaces, random_filler(), block, phys_antisym_filler, True)
        else:
            import_eri(mospaces, random_filler(), block, phys_antisym_filler, False)
