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
import libadcc

from .backends import HartreeFockProvider, import_scf_results
from .MoCoefficients import MoCoefficients
from .MoSpaces import MoSpaces, SpaceSelectionArg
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
            implementing the :py:class:`adcc.HartreeFockProvider` interface.

        core_orbitals : int or collection of int or pair of collections of int, optional
            The orbitals to be put into the core-occupied space. For ways to
            define the core orbitals see the description above.

        frozen_core : int or collection of int or pair of collections of int, optional
            The orbitals to be put into the frozen core space. For ways to
            define the frozen core orbitals see the description above.

        frozen_virtual : int or collection of int or pair of collections of int, optional
            The orbitals to be put into the frozen virtual space. For ways to
            define the frozen virtual orbitals see the description above.

        symmetry_check_on_import : bool, optional
            Check the symmetry of teh imported data. Slows down the import and only meant
            debugging the import from a host program.

        import_all_below_n_orbs : int or None, optional
            If the reference has fewer spin orbitals than this, all Fock matrix and ERI
            blocks are imported on construction: for small systems the memory savings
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
        self._provider: HartreeFockProvider = import_scf_results(hfdata)
        self._mospaces = MoSpaces(
            hfdata=self._provider,
            frozen_core=frozen_core,
            frozen_virtual=frozen_virtual,
            core_orbitals=core_orbitals,
        )
        self._mo_coefficients = MoCoefficients(
            provider=self._provider,
            mospaces=self._mospaces,
            symmetry_check_on_import=symmetry_check_on_import,
        )

    @property
    def mospaces(self) -> MoSpaces:
        """The partitioning of the molecular orbitals into the orbital subspaces."""
        return self._mospaces

    @property
    def n_alpha(self) -> int:
        """The number of alpha electrons."""
        return sum(self._mospaces.n_orbs_alpha(ss) for ss in self._mospaces.subspaces_occupied)

    @property
    def n_beta(self) -> int:
        """The number of beta electrons."""
        return sum(self._mospaces.n_orbs_beta(ss) for ss in self._mospaces.subspaces_occupied)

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
        return self._mo_coefficients.coefficients(space=space, spin=spin)

    def orbital_coefficients_alpha(self, space: str) -> libadcc.Tensor:
        """
        Alpha orbital coefficients of an orbital subspace, of shape
        (n_orbs(subspace), n_bas). Same as ``orbital_coefficients(space, spin="a")``.
        """
        return self._mo_coefficients.coefficients_alpha(space=space)

    def orbital_coefficients_beta(self, space: str) -> libadcc.Tensor:
        """
        Beta orbital coefficients of an orbital subspace, of shape
        (n_orbs(subspace), n_bas). Same as ``orbital_coefficients(space, spin="b")``.
        """
        return self._mo_coefficients.coefficients_beta(space=space)
