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
from functools import partial

import libadcc

from . import block as b
from .backends import HartreeFockProvider, import_scf_results
from .block import split_spaces
from .MoBasis import MoBasis
from .MoSpaces import MoSpaces, SpaceSelectionArg
from .NParticleOperator import OperatorSymmetry
from .OneParticleOperator import OneParticleOperator
from .timings import Timer
from .TwoParticleOperator import TwoParticleOperator
from .typing import Spin

__all__ = ["ReferenceState"]


class ReferenceState:
    """
    The SCF reference state (e.g., Hartree-Fock) on top of which the ground state and the
    excited states are computed.

    Wraps the :class:`HartreeFockProvider` of a host program together with the partitioning
    of its molecular orbitals into the orbital subspaces used by adcc (:class:`MoSpaces`).
    Data is imported from the provider only when it is first accessed and cached afterwards:

    - orbital energies and orbital coefficients, per orbital subspace,
    - the Fock matrix (``fock``, :class:`OneParticleOperator`) and the antisymmetrised
      electron repulsion integrals (``eri``, :class:`TwoParticleOperator`), per canonical
      block. Single blocks are also available as attributes, e.g., ``hf.foo`` or ``hf.oovv``,
    - further operator integrals in the molecular orbital basis, e.g., the electric dipole,
      through ``operators`` (:class:`OperatorIntegrals`).

    Scalar properties of the reference, e.g., ``energy_scf`` or ``spin_multiplicity``, are
    forwarded to the provider.
    """

    def __init__(
        self,
        hfdata: object,
        core_orbitals: SpaceSelectionArg = None,
        frozen_core: SpaceSelectionArg = None,
        frozen_virtual: SpaceSelectionArg = None,
        fock_is_diagonal: bool = True,
        symmetry_check_on_import: bool = False,
        import_all_below_n_orbs: int | None = 10,
    ) -> None:
        """
        Construct a ReferenceState holding information about the employed SCF reference.
        The constructed object is lazy: all data is imported on first access, unless
        the system has fewer than ``import_all_below_n_orbs`` spin orbitals (see below).

        Orbital subspace selection: In order to specify `frozen_core`,
        `core_orbitals` and `frozen_virtual`, adcc allows a range of
        specifications including

           a. A number n: Put n alpha and n beta orbitals into the space.
              For frozen core and core orbitals these are counted from the start
              of the orbital order of the host program (frozen core first,
              core orbitals directly after them), for frozen virtual orbitals
              from the end. This matches "lowest / highest energy" only if the host
              program orders its orbitals by energy.
           b. A range or a list of orbital indices: these orbitals are put into the
              space for both spins. Indices count within one spin, i.e.,
              "[0]" refers to the first alpha and beta orbital.
           c. A tuple of (b), (alpha, beta), if the selection differs between the spins.

        Counts (a) and indices (b, c) cannot be mixed: if one argument selects by index,
        all given arguments must. A tuple of numbers is read as two indices (b), not as
        a pair of counts.

        Parameters
        ----------
        hfdata : object
            Object with Hartree-Fock data (e.g. a pyscf SCF object or any class
            implementing the :py:class:`adcc.HartreeFockProvider` interface).

        core_orbitals : int or collection of int or pair of collections of int, optional
            The orbitals to be put into the core-occupied space. For ways to
            define the core orbitals see the description above.

        frozen_core : int or collection of int or pair of collections of int, optional
            The orbitals to be put into the frozen core space. For ways to
            define the frozen core orbitals see the description above.

        frozen_virtual : int or collection of int or pair of collections of int, optional
            The orbitals to be put into the frozen virtual space. For ways to
            define the frozen virtual orbitals see the description above.

        fock_is_diagonal : bool, optional
            Whether the Fock matrix is diagonal in the MO basis with the orbital energies
            on the diagonal (canonical orbitals). If set, the diagonal of each diagonal
            Fock block (e.g. ``oo``) is checked against the orbtital energies when it is
            imported. Defaults to ``True``.

        symmetry_check_on_import : bool, optional
            Check the symmetry of the imported data. Slows down the import and meant
            debugging the import from a host program.

        import_all_below_n_orbs : int or None, optional
            If the reference has fewer spin orbitals than this, all Fock matrix and ERI
            blocks, as well as the orbital energies and MO coefficients
            are imported on construction: for small systems the memory savings
            from the lazy import are not needed.

        Examples
        --------
        To start a calculation with the 2 lowest alpha and beta orbitals
        in the core occupied space, construct the class as

        >>> ReferenceState(hfdata, core_orbitals=2)

        or

        >>> ReferenceState(hfdata, core_orbitals=range(2))

        or

        >>> ReferenceState(hfdata, core_orbitals=[0, 1])

        or

        >>> ReferenceState(hfdata, core_orbitals=([0, 1], [0, 1]))

        There is no restriction to choose the core occupied orbitals
        from the bottom end of the occupied orbitals. For example
        to select the 2nd and 3rd orbital setup the class as

        >>> ReferenceState(hfdata, core_orbitals=range(1, 3))

        or

        >>> ReferenceState(hfdata, core_orbitals=[1, 2])

        If different orbitals should be placed in the alpha and
        beta orbitals, this can be achieved like so

        >>> ReferenceState(hfdata, core_orbitals=([1, 2], [0, 1]))

        which would place the 2nd and 3rd alpha and the 1st and second
        beta orbital into the core space.
        """
        self._timer = Timer()

        self._provider: HartreeFockProvider = import_scf_results(hfdata)
        self._mospaces = MoSpaces(
            hfdata=self._provider,
            frozen_core=frozen_core,
            frozen_virtual=frozen_virtual,
            core_orbitals=core_orbitals,
        )
        self._mobasis = MoBasis(
            provider=self._provider,
            mospaces=self._mospaces,
            fock_is_diagonal=fock_is_diagonal,
            symmetry_check_on_import=symmetry_check_on_import,
        )

        # setup fock and ERI to lazily load canonical blocks from the provider
        self._fock = OneParticleOperator(spaces=self._mospaces, symmetry=OperatorSymmetry.HERMITIAN)
        for block in self._fock.canonical_blocks:
            self._fock.set_loader(
                block=block,
                loader=partial(
                    _import_fock_block,
                    provider=self._provider,
                    mobasis=self._mobasis,
                    timer=self._timer,
                    symmetry_check_on_import=symmetry_check_on_import,
                    block=block,
                ),
            )
        self._eri = TwoParticleOperator(spaces=self._mospaces, symmetry=OperatorSymmetry.HERMITIAN)
        for block in self._eri.canonical_blocks:
            self._eri.set_loader(
                block=block,
                loader=partial(
                    _import_eri_block,
                    provider=self._provider,
                    mospaces=self._mospaces,
                    timer=self._timer,
                    symmetry_check_on_import=symmetry_check_on_import,
                    block=block,
                ),
            )

        if import_all_below_n_orbs is not None and self._provider.n_orbs < import_all_below_n_orbs:
            self.import_all()

    @property
    def mospaces(self) -> MoSpaces:
        """The partitioning of the molecular orbitals into the orbital subspaces."""
        return self._mospaces

    @property
    def fock_is_diagonal(self) -> bool:
        """
        Whether the fock matrix is diagonal with the orbital energies on the diagonal.
        """
        return self._mobasis.fock_is_diagonal

    @property
    def timer(self) -> Timer:
        """
        Collected timings from the :py:class:`ReferenceState`.
        """
        ret = self._timer.copy()
        ret.attach(self._mobasis.timer, subtree="import")
        return ret

    @property
    def n_alpha(self) -> int:
        """The number of alpha electrons."""
        return sum(self._mospaces.n_orbs_alpha(ss) for ss in self._mospaces.subspaces_occupied)

    @property
    def n_beta(self) -> int:
        """The number of beta electrons."""
        return sum(self._mospaces.n_orbs_beta(ss) for ss in self._mospaces.subspaces_occupied)

    @property
    def fock(self) -> OneParticleOperator:
        """
        The Fock matrix in the MO basis, e.g., ``hf.fock["o1v1"]`` or ``hf.fov``.
        Each canonical block is imported from the host program on first access.
        Non-canonical blocks are not stored, but built from their canonical block.
        """
        return self._fock

    @property
    def eri(self) -> TwoParticleOperator:
        """
        The antisymmetrised electron repulsion integrals in the MO basis in physicists' notation,
        <pq||rs> = <pq|rs> - <pq|sr>, e.g., ``hf.eri["o1o1v1v1"]`` (<ij||ab>) or ``hf.oovv``.
        Each canonical block is imported from the host program on first access.
        Non-canonical blocks are not stored, but built from their canonical block.
        """
        return self._eri

    def __getattr__(self, attr: str) -> libadcc.Tensor:
        # Shorthands for blocks of the Fock matrix (hf.fov) and the ERI (hf.oovv).
        # This silently swallows all typos in static code analysis...
        # But leave it for now since modifying this leads to a lot of code changes.
        is_fock = attr.startswith("f")
        try:
            block = b.__getattr__(attr[1:]) if is_fock else b.__getattr__(attr)
        except AttributeError:
            raise AttributeError(
                f"{self.__class__.__name__!r} object has no attribute {attr!r}.",
                name=attr,
                obj=self,
            ) from None
        # dont catch the op[block] KeyError, since it may trigger a pending loader, which
        # might raise a KeyError for different reasons
        op, name = (self._fock, "fock") if is_fock else (self._eri, "eri")
        if block not in op.blocks:
            raise AttributeError(
                f"{self.__class__.__name__} object has no attribute {attr}: {block} is no "
                f"block of {name}. Available blocks are {op.blocks}",
                name=attr,
                obj=self,
            )
        return op[block]

    def orbital_coefficients(self, space: str, spin: Spin | None = None) -> libadcc.Tensor:
        """
        Orbital coefficients of the orbital subspace ``space`` with the basis functions
        as second axis. The coefficients are imported from the host program on first access.

        Parameters
        ----------
        space : str
            Orbital subspace followed by ``"b"``, e.g. ``"o1b"`` or ``"v1b"``.
        spin : "a" or "b", optional
            Without ``spin``, the coefficients of both spins are returned as a block
            diagonal tensor of shape (n_orbs(subspace), 2 * n_bas)::

                [[C_a,  0 ],
                 [ 0,  C_b]]

            With ``spin``, only the coefficients of that spin are returned, as a tensor
            of shape (n_orbs(subspace), n_bas) whose rows of the other spin are zero::

                spin="a": [[C_a],    spin="b": [[ 0 ],
                           [ 0 ]]               [C_b]]

            ``C_a`` and ``C_b`` are the coefficients of the alpha and beta orbitals of
            ``space``.
        """
        return self._mobasis.coefficients(space=space, spin=spin)

    def orbital_coefficients_alpha(self, space: str) -> libadcc.Tensor:
        """
        Alpha orbital coefficients of an orbital subspace, of shape
        (n_orbs(subspace), n_bas). Same as ``orbital_coefficients(space, spin="a")``.
        """
        return self._mobasis.coefficients_alpha(space=space)

    def orbital_coefficients_beta(self, space: str) -> libadcc.Tensor:
        """
        Beta orbital coefficients of an orbital subspace, of shape
        (n_orbs(subspace), n_bas). Same as ``orbital_coefficients(space, spin="b")``.
        """
        return self._mobasis.coefficients_beta(space=space)

    def orbital_energies(self, space: str) -> libadcc.Tensor:
        """
        Orbital energies of the alpha and beta orbitals of the orbital subspace ``space``,
        e.g., `"o1"`. The orbital energies are imported from the host program on first access.
        """
        return self._mobasis.energies(space=space)

    def import_all(self) -> None:
        """
        Import all Fock matrix and ERI blocks, the MO coefficients and the orbital energies
        from the host program now.
        """
        self._mobasis.import_all()
        self._fock.evaluate()
        self._eri.evaluate()


# Use functions to avoid a dependence of the loader on the reference state!
def _import_fock_block(
    provider: HartreeFockProvider,
    mobasis: MoBasis,
    timer: Timer,
    symmetry_check_on_import: bool,
    block: str,
) -> libadcc.Tensor:
    with timer.record(f"import/fock/{block}"):
        fock = libadcc.import_fock(
            filler=provider.fill_fock_ff,
            mospaces=mobasis.mospaces,
            space=block,
            symmetry_tolerance=provider.conv_tol,
            symmetry_check_on_import=symmetry_check_on_import,
        )
    space1, space2 = split_spaces(block)
    if mobasis.fock_is_diagonal and space1 == space2:
        # verify that the imported Fock matrix is diagonal with the orbital energies
        # on the diagonal
        diff = fock.diagonal() - mobasis.energies(space1)
        # we have to use the generator, since select_n_absmax may return an empty list
        # if all values of the diff are zero
        deviation: float = max(
            (abs(value) for _, value in diff.select_n_absmax(1)),
            default=0.0,
        )
        tolerance = 1e-11
        if deviation > tolerance:
            raise ValueError(
                f"The diagonal of the Fock matrix block {block} deviates by {deviation:.2e}"
                f"(tolerance {tolerance:.2e}) from the orbital energies. "
                "Pass fock_is_diagonal=False if the Fock matrix is not diagonal."
            )
    return fock


def _import_eri_block(
    provider: HartreeFockProvider,
    mospaces: MoSpaces,
    timer: Timer,
    symmetry_check_on_import: bool,
    block: str,
) -> libadcc.Tensor:
    has_phys_asym = provider.has_eri_phys_asym_ffff
    filler = provider.fill_eri_phys_asym_ffff if has_phys_asym else provider.fill_eri_ffff

    with timer.record(f"import/eri/{block}"):
        eri = libadcc.import_eri(
            filler=filler,
            phys_antisym_filler=has_phys_asym,
            mospaces=mospaces,
            space=block,
            symmetry_tolerance=provider.conv_tol,
            symmetry_check_on_import=symmetry_check_on_import,
        )
    provider.flush_cache()
    return eri
