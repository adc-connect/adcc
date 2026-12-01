from abc import ABC, abstractmethod

from ..typing import Array1D, Array2D, Array4D, Slices2D, Slices4D


class HartreeFockProvider(ABC):
    """
    Abstract class defining the interface for passing data from the host program to adcc.
    All abstract methods and properties need to be implemented.
    """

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
        Not called if :meth:`has_eri_phys_asym_ffff` returns `True`.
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
        is `range(0, 2 * n_orbs_alpha)`.
        Optional: only called if :meth:`has_eri_phys_asym_ffff` returns `True`.
        """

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
    def fill_orbcoeff_fb(self, out: Array2D) -> None:
        """
        Fill `out` of size `(n_orbs, n_basis)` with the SCF orbital coefficients,
        i.e. the transform from the one-particle basis to the molecular orbitals.
        """
