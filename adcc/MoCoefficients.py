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
from .typing import Spin


class MoCoefficients:
    """
    Molecular orbital coefficients per orbital subspace. They are read from the
    Hartree-Fock provider on first access, all subspaces and spin variants at once.
    """

    def __init__(
        self,
        provider: HartreeFockProvider,
        mospaces: MoSpaces,
        symmetry_check_on_import: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        provider : HartreeFockProvider
            Provider of the orbital coefficients.
        mospaces : MoSpaces
            Orbital subspaces into which the coefficients are split.
        symmetry_check_on_import : bool, optional
            Check the symmetry of the coefficients during the import. Slower, only
            meant for debugging. Without the check only the canonical blocks are read.
        """
        self._provider: HartreeFockProvider = provider
        self._mospaces: MoSpaces = mospaces
        self._symmetry_check_on_import: bool = symmetry_check_on_import
        # since we import all blocks at once, this could and should become
        # a frozen_dict in the future (but that is 3.15 or a dependency...)
        self._coefficients: dict[tuple[str, Spin | None], libadcc.Tensor] | None = None

    @property
    def mospaces(self) -> MoSpaces:
        return self._mospaces

    def coefficients(self, space: str, spin: Spin | None = None) -> libadcc.Tensor:
        """
        Orbital coefficients of the orbital subspace ``space`` with the basis functions
        as second axis.

        Parameters
        ----------
        space : str
            Orbitla subspace followed by ``"b"``, e.g. ``"o1b"`` or ``"v1b"``.
        spin : "a" or "b", optional
            Without ``spin`` the coefficients of both spins of shape
            (n_orbs(subspace), 2 * n_bas) are returned. With ``spin`` only the coefficients
            of that spin, of shape (n_orbs(subspace), n_bas) are returned.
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

    def _import_coefficients(self) -> dict[tuple[str, Spin | None], libadcc.Tensor]:
        """
        Import the orbital coefficients for all subspaces and spins.
        """
        # The import has to happen at once to avoid the repeated import of all orbital
        # coefficients through the provider.
        n_bas = self._provider.n_bas
        orbcoeff_fb = np.empty((self._provider.n_orbs, n_bas))
        self._provider.fill_orbcoeff_fb(orbcoeff_fb)

        coefficients: dict[tuple[str, Spin | None], libadcc.Tensor] = {}
        for subspace in self._mospaces.subspaces:
            # read all coefficients in a single array for the given subspace
            # orbitals of the subspace in host program order: alpha and beta orbitals
            # are 2 separate ranges.
            hf_indices = np.asarray(self._mospaces.map_index_hf_provider[subspace])
            is_alpha = hf_indices < self._provider.n_orbs_alpha
            full = np.zeros((hf_indices.size, 2 * n_bas), dtype=np.float64)
            full[is_alpha, :n_bas] = orbcoeff_fb[hf_indices[is_alpha]]
            full[np.invert(is_alpha), n_bas:] = orbcoeff_fb[hf_indices[np.invert(is_alpha)]]

            # NOTE: in comparison to the previous C++ route this uses slightly more memory,
            # since the 2 views are copied to contigous memory on the C++ boundary.
            # So in comparison to the pure C++ import, which would take orbcoeff_fb as input
            # (not copied), we have a memory overhead of subspace * n_bas * 8 bytes.
            # This is neglibible! (~300MB for 3000 basis functions)
            # Timings even better than with the C++ import (~2x speedup measured,
            # when the symmetry check is disabled)
            variants: tuple[tuple[Spin | None, str, np.ndarray], ...] = (
                (None, "ab", full),
                ("a", "a", full[:, :n_bas]),
                ("b", "b", full[:, n_bas:]),
            )
            for spin, blocks, array in variants:
                sym = libadcc.make_symmetry_orbital_coefficients(
                    self._mospaces, subspace + "b", self._provider.n_bas, blocks
                )
                tensor = libadcc.Tensor(sym)
                tensor.set_from_ndarray(
                    array, self._provider.conv_tol, symmetry_check=self._symmetry_check_on_import
                )
                tensor.set_immutable()
                coefficients[(subspace + "b", spin)] = tensor
        return coefficients
