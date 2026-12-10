## vi: tabstop=4 shiftwidth=4 softtabstop=4 expandtab
## ---------------------------------------------------------------------
##
## Copyright (C) 2019 by the adcc authors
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
import pytest

from adcc import ReferenceState
from adcc.backends import run_hf

from . import testcases

systems = ["cn_sto3g", "cn_ccpvdz"]


# <S^2> of the HF determinant does not depend on the orbital space partitioning
@pytest.mark.parametrize("system", systems)
def test_ssq_reference_state(system):
    testcase: testcases.TestCase = testcases.get_by_filename(system).pop()
    # we need to run the scf calculation since we don't store the <S^2> values
    scfres = run_hf("pyscf", testcase.xyz, testcase.basis, multiplicity=testcase.multiplicity)
    ref_ssq, _ = scfres.spin_square()
    for case in testcase.cases:
        core_orbitals = testcase.core_orbitals if "cvs" in case else None
        frozen_core = testcase.frozen_core if "fc" in case else None
        frozen_virtual = testcase.frozen_virtual if "fv" in case else None
        hf = ReferenceState(
            scfres,
            core_orbitals=core_orbitals,
            frozen_core=frozen_core,
            frozen_virtual=frozen_virtual,
        )
        if "cvs" in case:
            with pytest.raises(NotImplementedError):
                _ = hf.ssq
        else:
            assert hf.ssq == pytest.approx(ref_ssq)
