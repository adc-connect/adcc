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
from itertools import combinations_with_replacement

import pytest
from numpy.testing import assert_array_almost_equal_nulp, assert_equal

from adcc.NParticleOperator import NParticleOperator, OperatorSymmetry

from .testdata_cache import testdata_cache

operator_sym = [
    OperatorSymmetry.HERMITIAN,
    OperatorSymmetry.ANTIHERMITIAN,
    OperatorSymmetry.NOSYMMETRY,
]
op_syms_two_operators = list(combinations_with_replacement(operator_sym, 2))
n_particles = [1, 2]


class TestNParticleOperator:
    #
    # Test operators
    #
    @pytest.mark.parametrize("n_particle_op", n_particles)
    @pytest.mark.parametrize("op_sym", operator_sym, ids=[f"{c.name}" for c in operator_sym])
    def test_copy(self, n_particle_op, op_sym):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        op = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym)
        op.set_random()
        cpy = op.copy()

        assert cpy.blocks == op.blocks
        assert cpy.blocks_nonzero == op.blocks_nonzero
        assert cpy.reference_state == op.reference_state
        assert cpy.mospaces == op.mospaces

        for b in op.blocks:
            assert cpy.is_zero_block(b) == op.is_zero_block(b)
            if not op.is_zero_block(b):
                assert_equal(cpy.block(b).to_ndarray(), op.block(b).to_ndarray())
                assert cpy.block(b) is not op.block(b)

    def test_is_zero_block(self):
        # ensure that non-canonical zero blocks are also marked as zero blocks
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        a = NParticleOperator(ref, n_particle_op=1, symmetry=OperatorSymmetry.HERMITIAN)
        assert a.is_zero_block("o1v1")
        assert a.is_zero_block("v1o1")
        a.set_random()
        assert not a.is_zero_block("v1o1")
        with pytest.raises(ValueError):
            a.is_zero_block("xyz")

    def test_loader(self):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        src = NParticleOperator(ref, n_particle_op=1, symmetry=OperatorSymmetry.HERMITIAN)
        src.set_random()
        calls = 0

        def loader():
            nonlocal calls
            calls += 1
            return src.block("o1v1").copy()

        op = NParticleOperator(ref, n_particle_op=1, symmetry=OperatorSymmetry.HERMITIAN)
        op.set_loader("o1v1", loader)
        # pending: not a zero block, but nothing loaded yet
        assert not op.is_zero_block("o1v1")
        assert not op.is_zero_block("v1o1")
        assert op.blocks_nonzero == ("o1v1",)
        assert not calls
        with pytest.raises(RuntimeError):  # only zero blocks can get a loader
            op.set_loader("o1v1", loader)
        with pytest.raises(TypeError):
            op.set_loader("o1o1", "loader")  # type: ignore

        # copy keeps the pending block without loading it
        cpy = op.copy()
        assert cpy.blocks_nonzero == ("o1v1",)
        assert not calls

        # load on first access only
        assert_equal(op.block("v1o1").to_ndarray(), src.block("v1o1").to_ndarray())
        assert_equal(op.ov.to_ndarray(), src.block("o1v1").to_ndarray())
        assert calls == 1
        # the copy loads on its own
        assert_equal(cpy.block("o1v1").to_ndarray(), src.block("o1v1").to_ndarray())
        assert calls == 2

        # setting the block or a zero block discards the loader
        op = NParticleOperator(ref, n_particle_op=1, symmetry=OperatorSymmetry.HERMITIAN)
        op.set_loader("o1v1", loader)  # pending
        op.set_zero_block("o1v1")  # zero
        assert op.is_zero_block("o1v1")
        op.set_loader("o1v1", loader)  # pending
        op["o1v1"] = src.block("o1v1").copy()  # loaded
        op.block("o1v1")
        assert calls == 2  # no extra call to the loader

        # set_random drops a pending loader instead of loading
        op = NParticleOperator(ref, n_particle_op=1, symmetry=OperatorSymmetry.HERMITIAN)
        op.set_loader("o1v1", loader)
        op.set_random()
        assert calls == 2
        assert not op.is_zero_block("o1v1")

        # evaluate loads pending blocks
        op = NParticleOperator(ref, n_particle_op=1, symmetry=OperatorSymmetry.HERMITIAN)
        op.set_loader("o1v1", loader)
        op.evaluate()
        assert calls == 3

    def test_loader_raises(self):
        # a failing loader is kept and tried again on the next access
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        src = NParticleOperator(ref, n_particle_op=1, symmetry=OperatorSymmetry.HERMITIAN)
        src.set_random()
        fail = True

        def loader():
            if fail:
                raise RuntimeError("load failed")
            return src.block("o1o1").copy()

        op = NParticleOperator(ref, n_particle_op=1, symmetry=OperatorSymmetry.HERMITIAN)
        op.set_loader("o1o1", loader)
        with pytest.raises(RuntimeError):
            op.block("o1o1")
        assert not op.is_zero_block("o1o1")
        fail = False
        assert_equal(op.block("o1o1").to_ndarray(), src.block("o1o1").to_ndarray())

        # an invalid loaded tensor is rejected and the loader is kept
        op.set_loader("o1v1", lambda: None)  # type: ignore
        with pytest.raises(TypeError):
            op.block("o1v1")
        assert not op.is_zero_block("o1v1")
        op.set_zero_block("o1v1")
        op.set_loader("o1v1", lambda: src.block("o1o1").copy())  # wrong shape
        with pytest.raises(ValueError):
            op.block("o1v1")
        assert not op.is_zero_block("o1v1")

    @pytest.mark.parametrize("n_particle_op", n_particles)
    @pytest.mark.parametrize(
        "op_sym",
        op_syms_two_operators,
        ids=[f"{c[0].name}_{c[1].name}" for c in op_syms_two_operators],
    )
    def test_add(self, n_particle_op, op_sym):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        a = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym[0])
        a.set_random()
        b = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym[1])
        b.set_random()

        if (
            op_sym[0] != op_sym[1]
            and op_sym[1] != OperatorSymmetry.NOSYMMETRY
            and op_sym[0] != OperatorSymmetry.NOSYMMETRY
        ):
            with pytest.raises(ValueError):
                ref = a + b
        else:
            assert_array_almost_equal_nulp((a + b).to_ndarray(), a.to_ndarray() + b.to_ndarray())
            assert_array_almost_equal_nulp((b + a).to_ndarray(), a.to_ndarray() + b.to_ndarray())

    @pytest.mark.parametrize("n_particle_op", n_particles)
    @pytest.mark.parametrize(
        "op_sym",
        op_syms_two_operators,
        ids=[f"{c[0].name}_{c[1].name}" for c in op_syms_two_operators],
    )
    def test_iadd(self, n_particle_op, op_sym):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        a = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym[0])
        a.set_random()
        b = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym[1])
        b.set_random()

        ref = a.to_ndarray() + b.to_ndarray()
        if (
            op_sym[0] != op_sym[1]
            and op_sym[1] == OperatorSymmetry.NOSYMMETRY
            or op_sym[0] != op_sym[1]
            and op_sym[1] != OperatorSymmetry.NOSYMMETRY
            and op_sym[0] != OperatorSymmetry.NOSYMMETRY
        ):
            with pytest.raises(ValueError):
                a += b
        else:
            a += b
            assert_array_almost_equal_nulp(a.to_ndarray(), ref)

    @pytest.mark.parametrize("n_particle_op", n_particles)
    @pytest.mark.parametrize(
        "op_sym",
        op_syms_two_operators,
        ids=[f"{c[0].name}_{c[1].name}" for c in op_syms_two_operators],
    )
    def test_sub(self, n_particle_op, op_sym):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        a = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym[0])
        a.set_random()

        b = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym[1])
        b.set_random()

        if (
            op_sym[0] != op_sym[1]
            and op_sym[1] != OperatorSymmetry.NOSYMMETRY
            and op_sym[0] != OperatorSymmetry.NOSYMMETRY
        ):
            with pytest.raises(ValueError):
                ref = a - b
        else:
            assert_array_almost_equal_nulp((a - b).to_ndarray(), a.to_ndarray() - b.to_ndarray())
            assert_array_almost_equal_nulp((b - a).to_ndarray(), b.to_ndarray() - a.to_ndarray())
            assert_array_almost_equal_nulp((a - b).to_ndarray(), (a + (-1 * b)).to_ndarray())
            assert_array_almost_equal_nulp((b - a).to_ndarray(), (b + (-1 * a)).to_ndarray())

    @pytest.mark.parametrize("n_particle_op", n_particles)
    @pytest.mark.parametrize(
        "op_sym",
        op_syms_two_operators,
        ids=[f"{c[0].name}_{c[1].name}" for c in op_syms_two_operators],
    )
    def test_isub(self, n_particle_op, op_sym):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        a = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym[0])
        a.set_random()

        b = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym[1])
        b.set_random()

        ref = a.to_ndarray() - b.to_ndarray()
        if (
            op_sym[0] != op_sym[1]
            and op_sym[1] == OperatorSymmetry.NOSYMMETRY
            or op_sym[0] != op_sym[1]
            and op_sym[1] != OperatorSymmetry.NOSYMMETRY
            and op_sym[0] != OperatorSymmetry.NOSYMMETRY
        ):
            with pytest.raises(ValueError):
                a -= b
        else:
            a -= b
            assert_array_almost_equal_nulp(a.to_ndarray(), ref)

    @pytest.mark.parametrize("n_particle_op", n_particles)
    def test_iadd_isub_zero_nosymmetry(self, n_particle_op):
        # zero blocks of the NOSYMMETRY operator that are non-canonical
        # for the (anti-)hermitian operator have to be filled as well
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        b = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=OperatorSymmetry.HERMITIAN)
        b.set_random()

        a = NParticleOperator(
            ref, n_particle_op=n_particle_op, symmetry=OperatorSymmetry.NOSYMMETRY
        )
        a += b
        assert_array_almost_equal_nulp(a.to_ndarray(), b.to_ndarray())

        a = NParticleOperator(
            ref, n_particle_op=n_particle_op, symmetry=OperatorSymmetry.NOSYMMETRY
        )
        a -= b
        assert_array_almost_equal_nulp(a.to_ndarray(), -b.to_ndarray())

        # and the same for anti-hermitian
        b = NParticleOperator(
            ref, n_particle_op=n_particle_op, symmetry=OperatorSymmetry.ANTIHERMITIAN
        )
        b.set_random()
        a = NParticleOperator(
            ref, n_particle_op=n_particle_op, symmetry=OperatorSymmetry.NOSYMMETRY
        )
        a += b
        assert_array_almost_equal_nulp(a.to_ndarray(), b.to_ndarray())

        a = NParticleOperator(
            ref, n_particle_op=n_particle_op, symmetry=OperatorSymmetry.NOSYMMETRY
        )
        a -= b
        assert_array_almost_equal_nulp(a.to_ndarray(), -b.to_ndarray())

    @pytest.mark.parametrize("n_particle_op", n_particles)
    @pytest.mark.parametrize("op_sym", operator_sym, ids=[f"{c.name}" for c in operator_sym])
    def test_mul(self, n_particle_op, op_sym):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        a = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym)
        a.set_random()
        assert_array_almost_equal_nulp((1.2 * a).to_ndarray(), 1.2 * a.to_ndarray())

    @pytest.mark.parametrize("n_particle_op", n_particles)
    @pytest.mark.parametrize("op_sym", operator_sym, ids=[f"{c.name}" for c in operator_sym])
    def test_rmul(self, n_particle_op, op_sym):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        a = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym)
        a.set_random()
        assert_array_almost_equal_nulp((a * -1.8).to_ndarray(), -1.8 * a.to_ndarray())

    @pytest.mark.parametrize("n_particle_op", n_particles)
    @pytest.mark.parametrize("op_sym", operator_sym, ids=[f"{c.name}" for c in operator_sym])
    def test_imul(self, n_particle_op, op_sym):
        ref = testdata_cache.refstate("h2o_sto3g", "gen")
        a = NParticleOperator(ref, n_particle_op=n_particle_op, symmetry=op_sym)
        a.set_random()

        ref = 12 * a.to_ndarray()
        a *= 12
        assert_array_almost_equal_nulp(a.to_ndarray(), ref)
