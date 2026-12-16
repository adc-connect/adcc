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

import libadcc

from .backends import HartreeFockProvider
from .MoSpaces import MoSpaces
from .timings import Timer
from .typing import Spin


class MoBasis:
    """
    Molecular orbital coefficients per orbital subspace. They are read from the
    Hartree-Fock provider on first access, all subspaces and spin variants at once.
    """

    def __init__(
        self,
        provider: HartreeFockProvider,
        mospaces: MoSpaces,
        fock_is_diagonal: bool = True,
        symmetry_check_on_import: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        provider : HartreeFockProvider
            Provider of the orbital coefficients.
        mospaces : MoSpaces
            Orbital subspaces into which the coefficients are split.
        fock_is_diagonal : bool, optional
            Whether the Fock matrix is diagonal in the MO basis with the orbital energies
            on the diagonal (canonical orbitals). If set, the diagonal of each diagonal
            Fock block (e.g. ``oo``) is checked against the orbtital energies when it is
            imported. Defaults to ``True``.
        symmetry_check_on_import : bool, optional
            Check the symmetry of the coefficients during the import. Slower, only
            meant for debugging. Without the check only the canonical blocks are read.
        """
        self._timer: Timer = Timer()
        self._provider: HartreeFockProvider = provider
        self._mospaces: MoSpaces = mospaces
        self._symmetry_check_on_import: bool = symmetry_check_on_import
        self._fock_is_diagonal: bool = fock_is_diagonal
        # since we import all blocks at once, this could and should become
        # a frozen_dict in the future (but that is 3.15 or a dependency...)
        self._coefficients: dict[tuple[str, Spin | None], libadcc.Tensor] | None = None
        self._energies: dict[str, libadcc.Tensor] | None = None

    @property
    def mospaces(self) -> MoSpaces:
        return self._mospaces

    @property
    def fock_is_diagonal(self) -> bool:
        return self._fock_is_diagonal

    @property
    def timer(self) -> Timer:
        """
        Timings for the import of the MO coefficients from the host program.
        """
        return self._timer

    def coefficients(self, space: str, spin: Spin | None = None) -> libadcc.Tensor:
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
        if not space.endswith("b") or space[:-1] not in self._mospaces.subspaces:
            raise ValueError(
                f"Invalid space {space}. Expected one of the orbital subspaces "
                f"{self._mospaces.subspaces} followed by 'b', e.g., 'o1b'."
            )
        if spin not in (None, "a", "b"):
            raise ValueError(f"Invalid spin {spin}. Expected None, 'a' or 'b'.")
        if self._coefficients is None:
            self._coefficients = self._import_coefficients()
        return self._coefficients[(space, spin)]

    def coefficients_alpha(self, space: str) -> libadcc.Tensor:
        """
        Alpha orbital coefficients of the orbital subspace ``space``.
        Shape: (n_orbs(subspace), n_bas)
        """
        return self.coefficients(space=space, spin="a")

    def coefficients_beta(self, space: str) -> libadcc.Tensor:
        """
        Beta orbital coefficients of the orbital subspace ``space``.
        Shape: (n_orbs(subspace), n_bas)
        """
        return self.coefficients(space=space, spin="b")

    def energies(self, space: str) -> libadcc.Tensor:
        """
        Orbital energies of the alpha and beta orbitals of the orbital subspace ``space``,
        e.g., `"o1"`. The orbital energies are imported from the host program on
        first access.
        """
        if space not in self._mospaces.subspaces:
            raise ValueError(
                f"Invalid space {space}. Expected one of the orbital subspaces "
                f"{self._mospaces.subspaces}."
            )
        if self._energies is None:
            self._energies = self._import_energies()
        return self._energies[space]

    def import_all(self) -> None:
        """
        Import the coefficients of all subspaces now.
        """
        if self._coefficients is None:
            self._coefficients = self._import_coefficients()
        if self._energies is None:
            self._energies = self._import_energies()

    def _import_coefficients(self) -> dict[tuple[str, Spin | None], libadcc.Tensor]:
        """
        Import the orbital coefficients for all subspaces and spins.
        """
        n_bas = self._provider.n_bas
        conv_tol = self._provider.conv_tol
        n_orbs_alpha = self._provider.n_orbs_alpha
        with self._timer.record("orbital_coefficients"):
            # The import has to happen at once to avoid the repeated import of all orbital
            # coefficients through the provider.
            orbcoeff_fb = np.empty((self._provider.n_orbs, n_bas))
            self._provider.fill_orbcoeff_fb(orbcoeff_fb)

            coefficients: dict[tuple[str, Spin | None], libadcc.Tensor] = {}
            for subspace in self._mospaces.subspaces:
                # read all coefficients in a single array for the given subspace
                # orbitals of the subspace in host program order: alpha and beta orbitals
                # are 2 separate ranges.
                hf_indices = np.asarray(self._mospaces.map_index_hf_provider[subspace])
                is_alpha = hf_indices < n_orbs_alpha
                full = np.zeros((hf_indices.size, 2 * n_bas), dtype=np.float64)
                full[is_alpha, :n_bas] = orbcoeff_fb[hf_indices[is_alpha]]
                full[np.invert(is_alpha), n_bas:] = orbcoeff_fb[hf_indices[np.invert(is_alpha)]]

                # NOTE: in comparison to the previous C++ route this import requires more memory,
                # since the 2 views on 'full' are copied to contiguous memory on the C++ boundary.
                # So in comparison to the pure C++ import, which would take orbcoeff_fb as input
                # (not copied), we have a temporary memory overhead of
                # n_orbs(subspace) * n_bas * 8 bytes,
                # where we have to count both spins for the subspace.
                # For v1=5958 (= 2 * 2979) and n_bas=3000 the memory overhead amounts to 143MB.
                # The timings are better than with the original C++ import (measured ~2-3x faster
                # with the symmetry check disabled)
                variants: tuple[tuple[Spin | None, str, np.ndarray], ...] = (
                    (None, "ab", full),
                    ("a", "a", full[:, :n_bas]),
                    ("b", "b", full[:, n_bas:]),
                )
                for spin, blocks, array in variants:
                    sym = libadcc.make_symmetry_orbital_coefficients(
                        self._mospaces, space=subspace + "b", n_bas=n_bas, blocks=blocks
                    )
                    tensor = libadcc.Tensor(sym)
                    tensor.set_from_ndarray(
                        array, conv_tol, symmetry_check=self._symmetry_check_on_import
                    )
                    tensor.set_immutable()
                    coefficients[(subspace + "b", spin)] = tensor
        return coefficients

    def _import_energies(self) -> dict[str, libadcc.Tensor]:
        """Import the orbital energies for all subspaces."""
        with self._timer.record("orbital_energies"):
            orben_f = np.empty(self._provider.n_orbs)
            self._provider.fill_orben_f(orben_f)

            energies: dict[str, libadcc.Tensor] = {}
            for subspace in self._mospaces.subspaces:
                sym = libadcc.make_symmetry_orbital_energies(self._mospaces, space=subspace)
                tensor = libadcc.Tensor(sym)
                tensor.set_from_ndarray(
                    orben_f[self._mospaces.map_index_hf_provider[subspace]],
                    symmetry_tolerance=self._provider.conv_tol,
                    symmetry_check=self._symmetry_check_on_import,
                )
                tensor.set_immutable()
                energies[subspace] = tensor
        return energies
