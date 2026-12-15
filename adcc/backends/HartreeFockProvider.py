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
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..typing import Array1D, Array2D, Array4D, Environment, GaugeOrigin, Slices2D, Slices4D

if TYPE_CHECKING:
    from ..ElectronicStates import EnergyCorrection
    from .OperatorIntegralProvider import OperatorIntegralProvider


class HartreeFockProvider(ABC):
    """
    Abstract class defining the interface for passing data from the host program to adcc.
    All abstract methods and properties need to be implemented.
    """

    @property
    @abstractmethod
    def n_orbs_alpha(self) -> int:
        """Number of molecular orbitals of alpha spin."""

    @property
    def n_orbs(self) -> int:
        """Total number of spin orbitals."""
        return 2 * self.n_orbs_alpha

    @property
    @abstractmethod
    def n_bas(self) -> int:
        """Number of spatial one-particle basis functions."""

    @property
    @abstractmethod
    def restricted(self) -> bool:
        """Whether the reference is a restricted SCF calculation."""

    @property
    @abstractmethod
    def conv_tol(self) -> float:
        """SCF convergence tolerance."""

    @property
    @abstractmethod
    def backend(self) -> str:
        """Short string identifying the host program."""

    @property
    @abstractmethod
    def energy_scf(self) -> float:
        """The converged SCF energy."""

    @property
    def nuclear_repulsion_energy(self) -> float:
        """
        The nuclear repulsion energy, optional.

        Raises
        ------
        NotImplementedError
            If the nuclear repulsion energy is not provided by the backend.
        """
        raise NotImplementedError(
            f"Nuclear repulsion energy not implemented for the {self.backend} backend."
        )

    @property
    @abstractmethod
    def spin_multiplicity(self) -> int:
        """The spin multiplicity of the SCF reference."""

    @property
    @abstractmethod
    def operator_integral_provider(self) -> "OperatorIntegralProvider":
        """Provider object for operator integrals (dipole, multipoles, ...)."""

    @abstractmethod
    def nuclear_multipole(self, order: int, gauge_origin: GaugeOrigin = "origin") -> Array1D:
        """
        The nuclear contribution to the multipole moment of the given `order`.
        `order=0` returns the total nuclear charge, `order=1` the nuclear dipole moment.
        """

    @property
    def environment(self) -> Environment | None:
        """Identifier of the embedding environment model, if any."""
        return None

    @property
    def excitation_energy_corrections(self) -> "dict[str, EnergyCorrection]":
        """Perturbative excitation energy corrections offered by this backend."""
        return {}

    @abstractmethod
    def fill_eri_ffff(self, slices: Slices4D, out: Array4D) -> None:
        """
        Fill the passed numpy array `out` with a part of the electron-repulsion
        integral tensor in the molecular orbital basis. The indexing convention is the
        chemist's notation, i.e. the index tuple `(i,j,k,l)` refers to the integral
        :math:`(ij|kl)`. The block to store is specified by the provided tuple of
        ranges `slices`, which gives the range of indices to place into the buffer
        along each of the axis. The index counting is done in spin orbitals,
        so the full range in each axis is `range(0, n_orbs)`.
        Not called if :attr:`has_eri_phys_asym_ffff` is `True`.
        """

    def fill_eri_phys_asym_ffff(self, slices: Slices4D, out: Array4D) -> None:
        """
        Fill the passed numpy array `out` with a part of the **antisymmetrised**
        electron-repulsion integral tensor in the molecular orbital basis.
        The indexing convention is the physicist's notation, i.e.
        the index tuple `(i,j,k,l)` refers to the integral :math:`\\langle ij||kl \\rangle`.
        The block to store is specified by the provided tuple of ranges `slices`,
        which gives the range of indices to place into the buffer along each of the axis.
        The index counting is done in spin orbitals, so the full range in each axis
        is `range(0, n_orbs)`.
        Optional: only called if :attr:`has_eri_phys_asym_ffff` is `True`.
        """
        raise NotImplementedError(
            "fill_eri_phys_asym_ffff needs to be implemented if has_eri_phys_asym_ffff is True."
        )

    @property
    def has_eri_phys_asym_ffff(self) -> bool:
        """
        Whether :meth:`fill_eri_phys_asym_ffff` is implemented and should be used
        instead of :meth:`fill_eri_ffff`.
        """
        return False

    @abstractmethod
    def fill_fock_ff(self, slices: Slices2D, out: Array2D) -> None:
        """
        Fill the passed numpy array `out` with a part of the Fock matrix in the
        molecular orbital basis. The block to store is specified by the provided
        tuple of ranges `slices`, which gives the range of indices to place into
        the buffer along each of the axis. The index counting is done in spin orbitals,
        so the full range in each axis is `range(0, n_orbs)`.
        The implementation should not assume that the alpha-beta and beta-alpha blocks
        are not accessed even though they are zero by spin symmetry.
        """

    @abstractmethod
    def fill_occupation_f(self, out: Array1D) -> None:
        """
        Fill `out` of size `(n_orbs,)` with the occupation number for each SCF orbital.
        """

    @abstractmethod
    def fill_orben_f(self, out: Array1D) -> None:
        """
        Fill `out` of size `(n_orbs,)` with the orbital energy for each SCF orbital.
        """

    @abstractmethod
    def fill_orbcoeff_fb(self, out: Array2D) -> None:
        """
        Fill `out` of size `(n_orbs, n_basis)` with the SCF orbital coefficients,
        i.e. the transform from the one-particle basis to the molecular orbitals.
        """

    def flush_cache(self) -> None:
        """
        Called by adcc after importing each ERI block, so the provider can free temporary data
        it no longer needs to answer further `fill_*` calls (e.g. intermediates of the
        AO -> MO transformation of the ERI). The default implementation does nothing.
        """
