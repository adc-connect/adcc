//
// Copyright (C) 2019 by the adcc authors
//
// This file is part of adcc.
//
// adcc is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published
// by the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// adcc is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with adcc. If not, see <http://www.gnu.org/licenses/>.
//

#include "MoSpaces.hh"
#include "ConstSpan.hh"
#include "MoSpaces/construct_blocks.hh"
#include "MoSpaces/setup_point_group_table.hh"
#include "exceptions.hh"
#include <algorithm>
#include <cmath>

namespace libadcc {
namespace lt = libtensor;

namespace {

/**
 * Build a list of indices from 0 to n_orbs and "sort" it according
 * to the occupation and energy. An other words by using the indices
 * in the sorted vector for access the higher-occupied orbitals sort
 * first and the lower energy ones. Alpha and beta blocks are sorted
 * separately.
 */
std::vector<size_t> sorted_moidcs(ConstSpan<scalar_type> occupation_f,
                                  ConstSpan<scalar_type> orben_f) {
  // Build sort indices
  std::vector<size_t> sortidx(occupation_f.size());
  for (size_t i = 0; i < occupation_f.size(); ++i) sortidx[i] = i;

  auto comparator = [&occupation_f, &orben_f](size_t l, size_t r) {
    if (occupation_f[l] != occupation_f[r]) {
      return occupation_f[l] > occupation_f[r];
    } else {
      return orben_f[l] < orben_f[r];
    }
  };

  const ssize_t n_orbs_alpha = static_cast<ssize_t>(occupation_f.size() / 2);
  std::sort(sortidx.begin(), sortidx.begin() + n_orbs_alpha, comparator);
  std::sort(sortidx.begin() + n_orbs_alpha, sortidx.end(), comparator);
  return sortidx;
}

/* The index of the given element in the vector. Throws if the element is not in the
 * vector. */
size_t index_in(const std::string& elem, const std::vector<std::string>& vector) {
  for (size_t i = 0; i < vector.size(); ++i) {
    if (vector[i] == elem) return i;
  }
  throw std::out_of_range("Element " + elem + " not found.");
}

/** Pretty names of the orbital subspaces. The subspaces are counted from the HOMO-LUMO
 * gap toward the core orbitals (for occupied) and outer virtual orbitals. */
const std::map<std::string, std::string>& subspace_names() {
  static const std::map<std::string, std::string> names{
        {"v2", "frozen virtual orbitals"},    //
        {"v1", "active virtual orbitals"},    //
        {"o1", "valence-occupied orbitals"},  //
        {"o2", "core-occupied orbitals"},     //
        {"o3", "frozen occupied orbitals"},   //
        // General names:
        {"f", "molecular orbitals"},
  };
  return names;
}

/* Number of orbitals for the full fock space */
struct OrbitalCounts {
  size_t total;
  size_t alpha;
};

OrbitalCounts count_orbitals(ConstSpan<scalar_type> occupation_f,
                             ConstSpan<scalar_type> orben_f) {
  const size_t n_orbs_f = occupation_f.size();
  if (orben_f.size() != n_orbs_f) {
    throw dimension_mismatch("Occupation (" + std::to_string(n_orbs_f) +
                             ") and orbital energies (" + std::to_string(orben_f.size()) +
                             ") differ in length.");
  }
  if (n_orbs_f % 2 != 0) {
    throw invalid_argument(
          "Number of orbitals " + std::to_string(n_orbs_f) +
          " is odd. Has to be even since we have to have the same number "
          "of alpha and beta orbitals.");
  }
  return {n_orbs_f, n_orbs_f / 2};
}

/** Number of alpha and beta electrons */
struct ElectronCounts {
  size_t alpha;
  size_t beta;
};

/** Check the occupation and orbital energies of the full fock space (equal and even
 *  length, occupations zero or one, at least one alpha and one beta electron) and count
 *  the electrons. */
ElectronCounts count_electrons(ConstSpan<scalar_type> occupation_f,
                               OrbitalCounts n_orbs) {
  ElectronCounts n_elec{0, 0};
  for (size_t i = 0; i < n_orbs.total; ++i) {
    if (std::fabs(occupation_f[i] - 1.0) < 1e-12) {
      (i < n_orbs.alpha ? n_elec.alpha : n_elec.beta) += 1;
    } else if (std::fabs(occupation_f[i]) > 1e-12) {
      throw invalid_argument("Occupation value " + std::to_string(occupation_f[i]) +
                             " for orbital " + std::to_string(i) +
                             " is invalid, since neither zero nor one.");
    }
  }
  if (n_elec.alpha == 0 || n_elec.beta == 0) {
    throw invalid_argument(
          "The HF data passed to adcc is not valid: Need at "
          "least 1 alpha and 1 beta electron");
  }
  return n_elec;
}

struct OrbitalCountsPerSubspace {
  std::map<std::string, size_t> alpha{
        {"o1", 0}, {"o2", 0}, {"o3", 0}, {"v1", 0}, {"v2", 0}};
  std::map<std::string, size_t> beta{
        {"o1", 0}, {"o2", 0}, {"o3", 0}, {"v1", 0}, {"v2", 0}};
};

/** Spin ('a' or 'b') of the orbital with host-program index imo */
bool is_alpha_orbital(size_t imo, size_t n_orbs_alpha) { return imo < n_orbs_alpha; }

/** Number of orbitals for both spins in each of the subspaces o1, o2, o3, v1 and v2
 *  (zero for empty subspaces). Orbitals not yet distributed ("f") are not counted. */
OrbitalCountsPerSubspace count_per_subspace(const std::vector<std::string>& subspace_of,
                                            size_t n_orbs_alpha) {
  OrbitalCountsPerSubspace counts;
  for (size_t imo = 0; imo < subspace_of.size(); ++imo) {
    if (subspace_of[imo] == "f") continue;
    (is_alpha_orbital(imo, n_orbs_alpha) ? counts.alpha
                                         : counts.beta)[subspace_of[imo]] += 1;
  }
  return counts;
}

/** Put the selected orbitals into a subspace. Checks that an orbital is not distributed
 *  twice and that an equal number of alphas and betas is selected. */
void assign_selected(const std::string& subspace, const std::vector<size_t>& indices,
                     size_t n_orbs_alpha, std::vector<std::string>& subspace_of) {
  for (size_t imo : indices) {
    if (imo >= subspace_of.size()) {
      throw invalid_argument("Orbital index " + std::to_string(imo) +
                             " overshoots range of valid indices. Check the index list "
                             "used to specify the " +
                             subspace_names().at(subspace) + ".");
    }

    if (subspace_of[imo] != "f") {
      throw invalid_argument(
            "In orbital to subspace distribution, the MO with index " +
            std::to_string(imo) + " is already distributed to subspace " +
            subspace_of[imo] + " (" + subspace_names().at(subspace_of[imo]) +
            "), but should be distributed again to " + subspace + " (" +
            subspace_names().at(subspace) +
            "). Please check that the orbital index lists core_orbitals, "
            "frozen_core_orbitals, frozen_virtuals contain no repeated indices and "
            "are "
            "disjoint from each other.");
    }
    subspace_of[imo] = subspace;
  }
  const auto counts = count_per_subspace(subspace_of, n_orbs_alpha);
  if (counts.alpha.at(subspace) != counts.beta.at(subspace)) {
    throw invalid_argument(
          "An unequal number of alpha and beta orbitals has been selected for the "
          "orbital subspace " +
          subspace + " (" + subspace_names().at(subspace) +
          "). Please check the passed lists of orbital indices (core_orbitals, "
          "frozen_core_orbitals and frozen_virtuals) to make sure that in each of "
          "them "
          "the same number of alpha and beta orbitals is selected.");
  }
}

/** Distribute the orbitals into the subspaces: the selected ones into o2 (core), o3
 *  (frozen core) and v2 (frozen virtual), the remaining ones by occupation and energy
 *  into o1 and v1. Returns the subspace of each orbital (host-program ordering). */
std::vector<std::string> distribute_orbitals(
      ConstSpan<scalar_type> occupation_f, ConstSpan<scalar_type> orben_f,
      size_t n_orbs_alpha, ElectronCounts n_elec,
      const std::vector<size_t>& core_orbitals,
      const std::vector<size_t>& frozen_core_orbitals,
      const std::vector<size_t>& frozen_virtuals) {

  // assign the orbitals to the pre defined o2, o3 and v2 subspaces
  std::vector<std::string> subspace_of(occupation_f.size(), "f");
  assign_selected("o2", core_orbitals, n_orbs_alpha, subspace_of);
  assign_selected("o3", frozen_core_orbitals, n_orbs_alpha, subspace_of);
  assign_selected("v2", frozen_virtuals, n_orbs_alpha, subspace_of);

  // Check we have not already distributed too many electrons
  auto counts               = count_per_subspace(subspace_of, n_orbs_alpha);
  const size_t n_alpha_done = counts.alpha.at("o2") + counts.alpha.at("o3");
  const size_t n_beta_done  = counts.beta.at("o2") + counts.beta.at("o3");
  if (n_elec.alpha <= n_alpha_done) {
    throw invalid_argument(
          "Too many orbitals selected to be " + subspace_names().at("o2") +
          " (space o2) or " + subspace_names().at("o3") +
          " (space o3). Their total number is " + std::to_string(n_alpha_done) +
          ", but the number of alpha electrons is only " + std::to_string(n_elec.alpha) +
          ", leaving no active alpha electrons. Reduce the number of orbitals you have "
          "selected for frozen core or to be core-occupied (for CVS).");
  }
  if (n_elec.beta <= n_beta_done) {
    throw invalid_argument(
          "Too many orbitals selected to be " + subspace_names().at("o2") +
          " (space o2) or " + subspace_names().at("o3") +
          " (space o3). Their total number is " + std::to_string(n_beta_done) +
          ", but the number of beta electrons is only " + std::to_string(n_elec.beta) +
          ", leaving no active beta electrons. Reduce the number of orbitals you have "
          "selected for frozen core or to be core-occupied (for CVS).");
  }

  // Put the remaining electrons into the remaining orbitals: orbitals marked as occupied
  // first and ascending in energy (o1), the rest into v1.
  size_t n_alphas_todo = n_elec.alpha - n_alpha_done;
  size_t n_betas_todo  = n_elec.beta - n_beta_done;
  for (size_t imo : sorted_moidcs(occupation_f, orben_f)) {
    if (subspace_of[imo] != "f") continue;  // Already distributed

    size_t& n_todo = is_alpha_orbital(imo, n_orbs_alpha) ? n_alphas_todo : n_betas_todo;
    if (n_todo > 0) {
      subspace_of[imo] = "o1";
      n_todo -= 1;
    } else {
      subspace_of[imo] = "v1";
    }
  }

  counts = count_per_subspace(subspace_of, n_orbs_alpha);
  if (n_alphas_todo > 0 || counts.alpha.at("v1") == 0) {
    throw invalid_argument(
          "Too many orbitals selected to be " + subspace_names().at("v2") +
          "(space v2), such that (a) not enough orbitals remain to accompany all "
          "electrons or (b) the active virtual space v1 is empty. Currently " +
          std::to_string(n_alphas_todo) +
          " electrons remain to be distributed. Reduce the number "
          "of orbitals you have selected for frozen virtual space.");
  }
  if (n_betas_todo > 0 || counts.beta.at("v1") == 0) {
    throw invalid_argument(
          "Too many orbitals selected to be " + subspace_names().at("v2") +
          "(space v2), such that (a) not enough orbitals remain to accompany all "
          "electrons or (b) the active virtual space v1 is empty. Currently " +
          std::to_string(n_betas_todo) +
          " electrons remain to be distributed. Reduce the number "
          "of orbitals you have selected for frozen virtual space.");
  }
  return subspace_of;
}

/** Orbital order used in adcc. Sorts the host-program indices according to the hierarchy
 *    1. Spin: 'a' before 'b'
 *    2. Orbital subspace: o3 < o2 < o1 < v1 < v2
 *    3. Irrep: by position in irreps
 *    4. Energy: by MO energy
 *  and returns the mapping adcc index -> host-program index. */
std::vector<size_t> adcc_order(const std::vector<std::string>& subspace_of,
                               const std::vector<std::string>& irrep_of,
                               ConstSpan<scalar_type> orben_f, size_t n_orbs_alpha,
                               const std::vector<std::string>& irreps) {

  const std::vector<std::string> ordered_subspaces{"o3", "o2", "o1", "v1", "v2"};
  auto comparator = [&subspace_of, &irrep_of, &orben_f, n_orbs_alpha, &ordered_subspaces,
                     &irreps](size_t i, size_t j) {
    const char spin_i = is_alpha_orbital(i, n_orbs_alpha) ? 'a' : 'b';
    const char spin_j = is_alpha_orbital(j, n_orbs_alpha) ? 'a' : 'b';
    if (spin_i != spin_j) {
      return spin_i < spin_j;  // 'a' sorts before 'b'
    }
    if (subspace_of[i] != subspace_of[j]) {
      return index_in(subspace_of[i], ordered_subspaces) <
             index_in(subspace_of[j], ordered_subspaces);
    }
    if (irrep_of[i] != irrep_of[j]) {
      return index_in(irrep_of[i], irreps) < index_in(irrep_of[j], irreps);
    }
    return orben_f[i] < orben_f[j];
  };

  std::vector<size_t> adcc_to_hf(subspace_of.size());
  for (size_t i = 0; i < adcc_to_hf.size(); ++i) adcc_to_hf[i] = i;
  std::sort(adcc_to_hf.begin(), adcc_to_hf.end(), comparator);
  return adcc_to_hf;
}

/** Block structure of one orbital space */
struct BlockLayout {
  std::vector<size_t> starts;       //!< Index (inside the space) where each block starts
  std::vector<char> spins;          //!< Spin of each block
  std::vector<std::string> irreps;  //!< Irrep of each block
};

/** Split an orbital space into blocks. A block starts wherever spin, subspace or irrep
 *  change, and blocks are refined to be at most max_block_size orbitals long.
 *
 *  \param hf_indices  Host-program indices of the orbitals of the space, in adcc order
 *  \param subspace_of Subspace of each orbital (host-program ordering)
 *  \param irrep_of    Irrep of each orbital (host-program ordering)
 */
BlockLayout split_into_blocks(const std::vector<size_t>& hf_indices,
                              const std::vector<std::string>& subspace_of,
                              const std::vector<std::string>& irrep_of,
                              size_t n_orbs_alpha, size_t max_block_size) {
  // The indices where a block definitely has to start.
  std::vector<size_t> block_starts;
  std::string old_irrep    = "";
  char old_spin            = '?';
  std::string old_subspace = "";
  for (size_t iss = 0; iss < hf_indices.size(); ++iss) {
    const size_t ihf = hf_indices[iss];
    const char spin  = is_alpha_orbital(ihf, n_orbs_alpha) ? 'a' : 'b';
    if (spin != old_spin || irrep_of[ihf] != old_irrep ||
        subspace_of[ihf] != old_subspace) {
      block_starts.push_back(iss);
      old_irrep    = irrep_of[ihf];
      old_spin     = spin;
      old_subspace = subspace_of[ihf];
    }
  }

  BlockLayout layout;
  layout.starts = construct_blocks(block_starts, hf_indices.size(), max_block_size);
  for (size_t start : layout.starts) {
    layout.spins.push_back(is_alpha_orbital(hf_indices[start], n_orbs_alpha) ? 'a' : 'b');
    layout.irreps.push_back(irrep_of[hf_indices[start]]);
  }
  return layout;
}

/** Consistency checks of the orbital distribution (we do not want to loose orbitals or
 *  electrons). Failing checks indicate a bug in MoSpaces, not invalid input. */
void check_distribution(const MoSpaces& mo, const std::vector<std::string>& subspace_of,
                        ElectronCounts n_elec, const std::vector<size_t>& core_orbitals,
                        const std::vector<size_t>& frozen_core_orbitals,
                        const std::vector<size_t>& frozen_virtuals) {
  for (size_t imo = 0; imo < subspace_of.size(); ++imo) {
    if (subspace_of[imo] == "f") {
      throw runtime_error("Internal error: MO index " + std::to_string(imo) +
                          " not distributed.");
    }
  }
  if (mo.n_orbs_alpha("o2") + mo.n_orbs_beta("o2") != core_orbitals.size()) {
    throw runtime_error(
          "Internal error: Number of orbitals in o2 and number of desired "
          "core-occupied "
          "orbitals does not agree.");
  }
  if (mo.n_orbs_alpha("o3") + mo.n_orbs_beta("o3") != frozen_core_orbitals.size()) {
    throw runtime_error(
          "Internal error: Number of orbitals in o3 and number of desired frozen core "
          "orbitals does not agree.");
  }
  if (mo.n_orbs_alpha("v2") + mo.n_orbs_beta("v2") != frozen_virtuals.size()) {
    throw runtime_error(
          "Internal error: Number of orbitals in v2 and number of desired frozen "
          "virtuals does not agree.");
  }
  if (mo.n_orbs_alpha("o1") + mo.n_orbs_alpha("o2") + mo.n_orbs_alpha("o3") !=
      n_elec.alpha) {
    throw runtime_error(
          "Internal error: Number of alpha orbitals in o1, o2, o3 does not agree with "
          "number of alpha electrons.");
  }
  if (mo.n_orbs_beta("o1") + mo.n_orbs_beta("o2") + mo.n_orbs_beta("o3") != n_elec.beta) {
    throw runtime_error(
          "Internal error: Number of beta orbitals in o1, o2, o3 does not agree with "
          "number of beta electrons.");
  }
  if (mo.n_orbs_alpha("o1") + mo.n_orbs_alpha("o2") + mo.n_orbs_alpha("o3") +
            mo.n_orbs_alpha("v1") + mo.n_orbs_alpha("v2") !=
      mo.n_orbs_alpha("f")) {
    throw runtime_error(
          "Internal error: Total number of alpha orbitals does not agree with number "
          "of alpha orbitals.");
  }
  if (mo.n_orbs_beta("o1") + mo.n_orbs_beta("o2") + mo.n_orbs_beta("o3") +
            mo.n_orbs_beta("v1") + mo.n_orbs_beta("v2") !=
      mo.n_orbs_beta("f")) {
    throw runtime_error(
          "Internal error: Total number of beta orbitals in o1, o2, o3 does not agree "
          "with number of beta orbitals.");
  }
  for (const std::string& space : mo.subspaces) {
    if (mo.map_index_hf_provider.at(space).size() != mo.n_orbs(space)) {
      throw runtime_error(
            "Internal error: map_index_sub_to_full size and n_orbs disagrees.");
    }
  }
}

}  // namespace

MoSpaces::MoSpaces(ConstSpan<scalar_type> occupation_f, ConstSpan<scalar_type> orben_f,
                   bool restricted, std::shared_ptr<const AdcMemory> adcmem_ptr,
                   std::vector<size_t> core_orbitals,
                   std::vector<size_t> frozen_core_orbitals,
                   std::vector<size_t> frozen_virtuals)
      : point_group{},
        irreps{},
        restricted{restricted},
        subspaces_occupied{},
        subspaces_virtual{},
        subspaces{},
        map_index_hf_provider{},
        map_block_start{},
        map_block_irrep{},
        map_block_spin{},
        m_adcmem_ptr{adcmem_ptr},
        m_libtensor_irrep_labels{},
        m_n_orbs_alpha{},
        m_n_orbs_beta{},
        m_map_subspace_name{}

{
  const OrbitalCounts n_orbs  = count_orbitals(occupation_f, orben_f);
  const ElectronCounts n_elec = count_electrons(occupation_f, n_orbs);

  //
  // Point group setup
  //
  point_group = "C1";  // TODO Later get this from the hf object or so.

  // Setup the required point group symmetry table inside libtensor
  m_libtensor_irrep_labels =
        setup_point_group_table(lt::product_table_container::get_instance(), point_group);
  irreps.resize(m_libtensor_irrep_labels.size());
  for (size_t i = 0; i < m_libtensor_irrep_labels.size(); ++i) {
    irreps[i] = m_libtensor_irrep_labels[i];
  }
  if (point_group != "C1") {
    throw not_implemented_error("Only point_group == C1 is implemented");
  }
  const std::vector<std::string> irrep_of(n_orbs.total, irreps[0]);  // C1 only

  //
  // Distribute the orbitals into subspaces. Per-orbital data is kept in the
  // host-program ordering.
  //
  m_map_subspace_name = subspace_names();
  const std::vector<std::string> subspace_of =
        distribute_orbitals(occupation_f, orben_f, n_orbs.alpha, n_elec, core_orbitals,
                            frozen_core_orbitals, frozen_virtuals);

  const auto counts   = count_per_subspace(subspace_of, n_orbs.alpha);
  m_n_orbs_alpha      = std::move(counts.alpha);
  m_n_orbs_beta       = std::move(counts.beta);
  m_n_orbs_alpha["f"] = n_orbs.alpha;
  m_n_orbs_beta["f"]  = n_orbs.alpha;

  // Build subspaces_occupied, subspaces_virtual and subspaces
  subspaces_occupied.push_back("o1");
  if (m_n_orbs_alpha["o2"] > 0) subspaces_occupied.push_back("o2");
  if (m_n_orbs_alpha["o3"] > 0) subspaces_occupied.push_back("o3");
  subspaces_virtual.push_back("v1");
  if (m_n_orbs_alpha["v2"] > 0) subspaces_virtual.push_back("v2");
  for (const auto& s : subspaces_occupied) subspaces.push_back(s);
  for (const auto& s : subspaces_virtual) subspaces.push_back(s);

  //
  // Orbital reordering (construct orbital order used in adcc)
  //
  map_index_hf_provider["f"] =
        adcc_order(subspace_of, irrep_of, orben_f, n_orbs.alpha, irreps);
  // TODO Unsure whether inverses of map_index_hf_provider should be constructed
  //      and stored as well

  // Host-program indices of each subspace, in adcc order
  for (const std::string& space : subspaces) {
    for (size_t ihf : map_index_hf_provider["f"]) {
      if (subspace_of[ihf] == space) map_index_hf_provider[space].push_back(ihf);
    }
  }

  //
  // Space splittings (split spaces f, oN and vN into blocks)
  //
  std::vector<std::string> spaces{"f"};
  spaces.insert(spaces.end(), subspaces.begin(), subspaces.end());
  for (const std::string& space : spaces) {
    const BlockLayout blocks =
          split_into_blocks(map_index_hf_provider[space], subspace_of, irrep_of,
                            n_orbs.alpha, adcmem_ptr->max_block_size());
    map_block_start[space] = blocks.starts;
    map_block_spin[space]  = blocks.spins;
    map_block_irrep[space] = blocks.irreps;
  }

  check_distribution(*this, subspace_of, n_elec, core_orbitals, frozen_core_orbitals,
                     frozen_virtuals);
}

size_t MoSpaces::libtensor_irrep_index(std::string irrep) const {
  for (auto& kv : m_libtensor_irrep_labels) {
    if (kv.second == irrep) return kv.first;
  }
  return static_cast<size_t>(-1);
}

}  // namespace libadcc
