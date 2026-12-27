// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/legalize_core.hpp"
#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ieco/eco_session.hpp"

#ifndef DREAMPLACE_BEGIN_NAMESPACE
#define DREAMPLACE_BEGIN_NAMESPACE namespace dreamplace_k_reorder_test {
#define DREAMPLACE_END_NAMESPACE }
#endif
#include "../src/ops/k_reorder/src/compute_independent_rows.h"

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_libecc_legalize failed: " + msg);
}

void writeText(const fs::path& p, const std::string& content) {
  std::ofstream out(p);
  check(static_cast<bool>(out), "failed to write " + p.string());
  out << content;
}

const char* kTechLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
MANUFACTURINGGRID 0.005 ;

SITE core
  CLASS CORE ;
  SYMMETRY Y ;
  SIZE 0.200 BY 1.000 ;
END core

LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
END M1

END LIBRARY
)LEF";

const char* kCellLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;

MACRO BUFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.400 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.250 0.400 0.350 0.600 ;
    END
  END Y
END BUFX1

MACRO BUFX2
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.800 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.650 0.400 0.750 0.600 ;
    END
  END Y
END BUFX2

MACRO BUFX4
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 1.200 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 1.050 0.400 1.150 0.600 ;
    END
  END Y
END BUFX4

MACRO SRAM_MACRO
  CLASS BLOCK ;
  ORIGIN 0 0 ;
  SIZE 4.000 BY 3.000 ;
  SYMMETRY X Y R90 ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.100 0.400 0.200 0.600 ;
    END
  END A
END SRAM_MACRO

END LIBRARY
)LEF";

std::string buildMessyDef() {
  std::ostringstream os;
  os << "VERSION 5.8 ;\n"
     << "DIVIDERCHAR \"/\" ;\n"
     << "BUSBITCHARS \"[]\" ;\n"
     << "DESIGN legalize_test ;\n"
     << "UNITS DISTANCE MICRONS 1000 ;\n"
     << "DIEAREA ( 0 0 ) ( 30000 12000 ) ;\n\n";

  for (int r = 0; r < 8; ++r) {
    os << "ROW ROW_" << r << " core 1000 " << (1000 + r * 1000) << " "
       << ((r % 2 == 0) ? "N" : "FS") << " DO 120 BY 1 STEP 200 0 ;\n";
  }
  os << "\nBLOCKAGES 1 ;\n"
     << "  - PLACEMENT\n"
     << "    RECT ( 20000 5000 ) ( 22000 7000 ) ;\n"
     << "END BLOCKAGES\n\n";

  // 1 fixed macro + 1 protected cell + 60 messy cells + 1 blockage-overlapping cell = 63 components
  os << "COMPONENTS 63 ;\n";
  os << "  - u_macro SRAM_MACRO + FIXED ( 10000 2000 ) N + HALO 400 400 400 400 ;\n";
  os << "  - u_prot BUFX1 + PLACED ( 1400 1000 ) N ;\n";
  for (int i = 0; i < 60; ++i) {
    const char* master = (i % 3 == 0) ? "BUFX2" : "BUFX1";
    const int x = 2000 + (i % 12) * 350 + (i % 2) * 73;
    const int y = 1000 + (i / 12) * 1000 + (i == 5 ? 123 : 0);
    if (i == 7) {
      os << "  - u_c" << i << " " << master << " + UNPLACED ;\n";
    } else {
      const char* orient = (i == 9) ? "FS" : "N";
      os << "  - u_c" << i << " " << master << " + PLACED ( " << x << " " << y << " ) " << orient
         << " ;\n";
    }
  }
  os << "  - u_in_blk BUFX1 + PLACED ( 20400 5000 ) N ;\n";
  os << "END COMPONENTS\n\nEND DESIGN\n";
  return os.str();
}

void testClockBufferSites(ieco::DesignView& dv, ieco::MasterId master) {
  using ecc_placeopt::legalizer::IncrementalAbacus;
  IncrementalAbacus ab;
  check(ab.init(dv), "clock buffer fixture");
  const auto hash = dv.computeStructureHash();
  const auto pending = ab.pendingInsts();
  const auto util = ab.averageSubrowUtilization();
  ieco::EcoTransaction tx(dv);
  ab.beginTx();
  // A two-site cell fits both gaps. Near the corner the density window
  // contains fewer than 67 available sites, versus 90 at the interior gap.
  constexpr double limit = 0.03;
  constexpr ieco::PointDbu corner{24600, 8000}, inside{15800, 8000};
  check(ab.localDensityAt(corner.x, corner.y, 3000) == 0.0 &&
            ab.localDensityAt(inside.x, inside.y, 3000) == 0.0,
        "empty windows before clock insertion");
  check(ab.bufferSiteCandidates(inside.x, inside.y, 0, 4000, limit).empty() &&
            ab.bufferSiteCandidates(inside.x, inside.y, 401, 4000, limit).empty(),
        "reject invalid buffer widths");
  const auto leaf = dv.createInst("clk_leaf", master, corner);
  const std::array sites{corner, inside};
  check(!ab.insertBufferAtSite(leaf, std::span(sites).first(1), limit),
        "reject a slot exceeding the density limit only after insertion");
  check(ab.verifyLegal() && ab.pendingInsts() == pending &&
            ab.averageSubrowUtilization() == util,
        "failed site must roll back the subrow and pending moves");
  check(ab.insertBufferAtSite(leaf, sites, limit), "retry at the interior gap");
  check(dv.instLocation(leaf) == corner, "do not flush site trials to DesignView");
  ab.applyPendingToDb();
  check(dv.instLocation(leaf) == inside, "only the successful site should be flushed");

  // The nearest point in this gap has a crowded window, but the far end
  // of the same gap has a feasible one.
  const auto alternatives = ab.bufferSiteCandidates(16200, 8000, 400, 4800, 0.01);
  check(std::find(alternatives.begin(), alternatives.end(), ieco::PointDbu{16200, 8000}) ==
            alternatives.end(), "filter the dense site before ranking");
  check(std::find(alternatives.begin(), alternatives.end(), ieco::PointDbu{19400, 8000}) !=
            alternatives.end(), "retain another site in the same gap");
  for (const auto& site : alternatives) {
    check(ab.localDensityAt(site.x, site.y, 3000) <= 0.01, "all candidates pass the precheck");
  }

  // A wider window in row 6 can accommodate both buffers while the leaf's
  // narrower edge window would overflow. Check the prior leaf explicitly.
  const std::array near_leaf{ieco::PointDbu{17400, 6000}};
  const auto driver = dv.createInst("clk_driver", master, near_leaf.front());
  const std::array prior{leaf};
  ab.beginTx();
  check(ab.insertBufferAtSite(driver, near_leaf, limit), "driver alone should pass");
  check(ab.localDensityAt(inside.x, inside.y, 3000) > limit, "leaf would exceed the limit");
  ab.rollbackTx();
  const auto prior_pending = ab.pendingInsts();
  check(!ab.insertBufferAtSite(driver, near_leaf, limit, prior),
        "second stage must preserve the first stage's density");
  check(ab.pendingInsts() == prior_pending && ab.localDensityAt(inside.x, inside.y, 3000) <= limit,
        "second stage rollback must restore the leaf");
  ab.rollbackTx();
  tx.rollback();
  check(ab.verifyLegal() && ab.averageSubrowUtilization() == util &&
            ab.pendingInsts() == pending && dv.computeStructureHash() == hash,
        "parent rollback restores clock edits and placement");
}

struct MockDpDbA413 {
  int num_sites_y = 24;
  int num_nets = 60;
  int num_movable_nodes = 200;
  std::vector<int> flat_net2pin_start_map;
  std::vector<int> flat_net2pin_map;
  std::vector<int> pin2node_map;
  std::vector<double> y;
  std::vector<std::pair<int, int>> star_pairs;
  bool active_net(int net_id) const { return (net_id % 7) != 0; }
  int pos2site_y(double py) const { return static_cast<int>(py); }
  bool has_star_pairs() const { return !star_pairs.empty(); }
  template <typename Fn>
  void any_star_pair_neighbor(int n1, int limit, Fn&& fn) const {
    for (const auto& [a, b] : star_pairs) {
      if (a == n1 && b < limit && fn(b)) return;
      if (b == n1 && a < limit && fn(a)) return;
    }
  }
};

}  // namespace

int main() {
  using namespace ecc_placeopt::legalizer;

  const fs::path work_dir =
      fs::temp_directory_path() / ("ecc_libecc_legalize_" + std::to_string(getpid()));
  fs::create_directories(work_dir);

  try {
    const fs::path tech_lef = work_dir / "tech.lef";
    const fs::path cell_lef = work_dir / "cells.lef";
    const fs::path def_path = work_dir / "design.def";
    writeText(tech_lef, kTechLef);
    writeText(cell_lef, kCellLef);
    writeText(def_path, buildMessyDef());

    check(ecc_placeopt_native::initConfig({}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
    check(ecc_placeopt_native::readDef(def_path), "readDef failed");

    ieco::EcoSession session;
    auto& dv = session.design();
    check(dv.attachFromCurrentIdm(), "attachFromCurrentIdm failed");

    // 1. Pre-legalization checkPlacement MUST detect every single violation category!
    const auto pre_chk = checkPlacement(dv);
    check(!pre_chk.legal(), "messy placement must be reported illegal");
    check(pre_chk.unplaced_count >= 1, "expected unplaced violation");
    check(pre_chk.off_row_count >= 1, "expected off-row violation");
    check(pre_chk.off_site_count >= 1, "expected off-site violation");
    check(pre_chk.wrong_orient_count >= 1, "expected wrong-orient violation");
    check(pre_chk.blockage_overlap_count >= 1, "expected blockage/macro overlap violation");
    check(pre_chk.overlap_count >= 1, "expected cell overlap violation");

    // 2. Full-chip legalization with single-sided right_pad_sites=1 and protected u_prot
    const ieco::InstId u_prot = dv.findInst("u_prot");
    const ieco::PointDbu prot_loc_before = dv.instLocation(u_prot);
    std::vector<ieco::InstId> prot_list = {u_prot};
    LegalizeOptions lopts;
    lopts.right_pad_sites = 1;
    lopts.verify_after = true;
    const auto lres = legalizeRepairPlacement(dv, prot_list, lopts);
    check(lres.ok && lres.check.legal(), "legalizeRepairPlacement failed: " + lres.message);
    check(dv.instLocation(u_prot) == prot_loc_before, "protected cell must not move");

    // 3. IncrementalAbacus synchronized with nested ieco::EcoTransaction (insert/resize/move/remove + rollback)
    IncrementalAbacus abacus;
    check(abacus.init(dv, prot_list, /*right_pad_sites=*/1), "IncrementalAbacus init failed");
    check(abacus.verifyLegal(), "IncrementalAbacus initial verifyLegal failed");

    const uint64_t hash_before_tx = dv.computeStructureHash();
    const ieco::MasterId m_buf1 = dv.findMaster("BUFX1");
    const ieco::MasterId m_buf4 = dv.findMaster("BUFX4");
    const ieco::InstId c0 = dv.findInst("u_c0");

    {
      ieco::EcoTransaction tx(dv);
      abacus.beginTx();

      std::vector<ieco::InstId> new_bufs;
      for (int k = 0; k < 3; ++k) {
        const ieco::InstId b = dv.createInst("eco_b" + std::to_string(k), m_buf1, {11000, 3000});
        check(b != ieco::kInvalidId, "createInst failed");
        check(abacus.insertCell(b, 11000, 3000), "abacus.insertCell failed");
        new_bufs.push_back(b);
      }
      check(dv.replaceMaster(c0, m_buf4), "replaceMaster BUFX4 failed");
      check(abacus.resizeCell(c0, 1200), "abacus.resizeCell failed");
      check(abacus.moveCell(new_bufs[0], 20800, 5500), "abacus.moveCell failed");
      check(abacus.removeCell(new_bufs[1]), "abacus.removeCell failed");
      check(dv.destroyInst(new_bufs[1]), "destroyInst failed");

      abacus.applyPendingToDb();
      check(abacus.verifyLegal(), "abacus.verifyLegal failed after ECO edits");
      check(checkPlacement(dv).legal(), "checkPlacement failed after IncrementalAbacus edits");

      abacus.rollbackTx();
      tx.rollback();
    }

    check(abacus.verifyLegal(), "abacus.verifyLegal failed after rollback");
    check(dv.computeStructureHash() == hash_before_tx,
          "DesignView hash must match exactly after synchronized rollback");
    check(checkPlacement(dv).legal(), "checkPlacement failed after rollback");

    // 4. Density & buffer-site feasibility + legalCellPos single-cell snap
    const double avg_u = abacus.averageSubrowUtilization();
    const double p95_u = abacus.quantileSubrowUtilization(0.95);
    check(avg_u > 0.0 && avg_u < 1.0 && p95_u >= avg_u, "utilization metrics out of range");
    const auto feas = abacus.queryBufferSite(11000, 3000, 400, 6000, 0.92);
    check(feas.place_buf_ok, "queryBufferSite should find whitespace near macro");
    testClockBufferSites(dv, m_buf1);

    const ieco::InstId c1 = dv.findInst("u_c1");
    const auto snapped = legalCellPos(dv, c1, {11000, 3000}, 8);
    check(snapped.has_value(), "legalCellPos should find legal position");
    {
      ieco::EcoTransaction tx(dv);
      dv.moveInst(c1, snapped->first, snapped->second, ieco::PlacementStatus::kPlaced);
      check(checkPlacement(dv).legal(), "legalCellPos result must satisfy checkPlacement");
      tx.rollback();
    }

    // 5. Wave 2A-Part2 Rank #1: 120+ randomized legal & illegal insert/resize/move/delete/
    //    commit/rollback + nested transactions verifying 100% bit-exact parity of
    //    verifyTouchedSubrows() == verifyLegal() AND movableAreaUm2() == computeMovableStdCellAreaUm2().
    {
      const std::array<ieco::MasterId, 3> masters = {
          dv.findMaster("INVX1"), dv.findMaster("BUFX1"), dv.findMaster("BUFX4")};
      for (unsigned pad_sites : {1u, 0u}) {
        IncrementalAbacus rand_ab;
        check(rand_ab.init(dv, prot_list, pad_sites), "rand_ab init failed");
        auto checkExactParity = [&](const std::string& ctx) {
          const bool full_ok = rand_ab.verifyLegal();
          const bool fast_ok = rand_ab.verifyTouchedSubrows();
          check(fast_ok == full_ok,
                "verifyTouchedSubrows mismatch vs verifyLegal at " + ctx +
                    " (fast=" + std::to_string(fast_ok) + ", full=" + std::to_string(full_ok) + ")");
          if (full_ok) {
            const double ref_um2 = ecc_placeopt::analysis::computeMovableStdCellAreaUm2(dv);
            const double inc_um2 = rand_ab.movableAreaUm2();
            check(std::abs(inc_um2 - ref_um2) < 1e-9,
                  "movableAreaUm2 drift at " + ctx + " (inc=" + std::to_string(inc_um2) +
                      ", ref=" + std::to_string(ref_um2) + ")");
          }
        };
        checkExactParity("init_pad" + std::to_string(pad_sites));

        std::mt19937 rng(42u + pad_sites * 17u);
        std::vector<ieco::InstId> live_pool = {
            dv.findInst("u_c0"), dv.findInst("u_c1"), dv.findInst("u_c2"), dv.findInst("u_c3")};
        int seq_id = 0;
        int illegal_seen = 0;
        int legal_seen = 0;
        for (int iter = 0; iter < 120; ++iter) {
          const bool nested = (iter % 4 == 0);
          const bool force_illegal = (iter % 15 == 14);
          const bool do_commit = (!force_illegal && (iter % 5 == 0));

          ieco::EcoTransaction outer_tx(dv);
          rand_ab.beginTx();
          std::vector<ieco::InstId> added_outer;

          if (force_illegal) {
            // Trigger an explicit illegal state (unaligned width resize -> overflow_failed_ = true)
            const ieco::InstId target = live_pool[rng() % live_pool.size()];
            const bool r_ok = rand_ab.resizeCell(target, 333);  // not a multiple of site_w=200!
            check(!r_ok, "expected unaligned resizeCell to fail");
            check(!rand_ab.verifyTouchedSubrows() && !rand_ab.verifyLegal(),
                  "both verifiers must return false on illegal overflow_failed_ state");
            ++illegal_seen;
          } else {
            const int n_ops = 1 + static_cast<int>(rng() % 3);
            for (int op = 0; op < n_ops; ++op) {
              const int kind = static_cast<int>(rng() % 4);
              if (kind == 0) {
                const ieco::MasterId m = masters[rng() % masters.size()];
                const int tx_x = 1000 + static_cast<int>(rng() % 20000);
                const int tx_y = 1000 + static_cast<int>(rng() % 8000);
                const ieco::InstId nb =
                    dv.createInst("rnd_b_" + std::to_string(pad_sites) + "_" + std::to_string(seq_id++),
                                  m, {tx_x, tx_y});
                if (nb != ieco::kInvalidId && rand_ab.insertCell(nb, tx_x, tx_y)) {
                  added_outer.push_back(nb);
                }
              } else if (kind == 1 && !live_pool.empty()) {
                const ieco::InstId tgt = live_pool[rng() % live_pool.size()];
                const ieco::MasterId nm = masters[rng() % masters.size()];
                if (dv.isInstAlive(tgt) && dv.replaceMaster(tgt, nm)) {
                  (void)rand_ab.resizeCell(tgt, dv.masterSize(nm).w);
                }
              } else if (kind == 2 && !live_pool.empty()) {
                const ieco::InstId tgt = live_pool[rng() % live_pool.size()];
                const int tx_x = 1000 + static_cast<int>(rng() % 20000);
                const int tx_y = 1000 + static_cast<int>(rng() % 8000);
                if (dv.isInstAlive(tgt)) (void)rand_ab.moveCell(tgt, tx_x, tx_y);
              } else if (kind == 3 && !added_outer.empty()) {
                const ieco::InstId victim = added_outer.back();
                added_outer.pop_back();
                (void)rand_ab.removeCell(victim);
                (void)dv.destroyInst(victim);
              }
            }
            if (nested) {
              ieco::EcoTransaction inner_tx(dv);
              rand_ab.beginTx();
              const ieco::InstId tgt = live_pool[rng() % live_pool.size()];
              const ieco::MasterId nm = masters[rng() % masters.size()];
              if (dv.isInstAlive(tgt) && dv.replaceMaster(tgt, nm)) {
                (void)rand_ab.resizeCell(tgt, dv.masterSize(nm).w);
              }
              checkExactParity("nested_inner_" + std::to_string(iter));
              if (iter % 8 == 0) {
                rand_ab.commitTx();
                inner_tx.commit();
              } else {
                rand_ab.rollbackTx();
                inner_tx.rollback();
              }
            }
            rand_ab.applyPendingToDb();
            const bool v_fast = rand_ab.verifyTouchedSubrows();
            const bool v_full = rand_ab.verifyLegal();
            check(v_fast == v_full, "outer parity mismatch at iter " + std::to_string(iter));
            if (v_full) {
              ++legal_seen;
              const double ref_um2 = ecc_placeopt::analysis::computeMovableStdCellAreaUm2(dv);
              const double inc_um2 = rand_ab.movableAreaUm2();
              check(std::abs(inc_um2 - ref_um2) < 1e-9,
                    "movableAreaUm2 mismatch at iter " + std::to_string(iter));
            } else {
              ++illegal_seen;
            }
          }

          if (do_commit && rand_ab.verifyTouchedSubrows()) {
            rand_ab.commitTx();
            outer_tx.commit();
            for (ieco::InstId nb : added_outer) {
              if (dv.isInstAlive(nb)) live_pool.push_back(nb);
            }
          } else {
            rand_ab.rollbackTx();
            outer_tx.rollback();
          }
          checkExactParity("post_iter_" + std::to_string(iter));
        }
        check(legal_seen >= 80 && illegal_seen >= 8,
              "randomized parity test must exercise both legal and illegal states");
      }
    }

    session.flushAllAndDetach();
    check(!dv.isAttached(), "must be detached");

    // 6. 20,000-cell microbenchmark: verifyTouchedSubrows() MUST be >50x faster than verifyLegal()
    //    with exact legal/illegal parity and <1e-9 movableAreaUm2() parity.
    {
      constexpr int kBenchRows = 100;
      constexpr int kCellsPerRow = 200;  // 20,000 movable stdcells
      constexpr int kSitesPerRow = 1000;
      std::ostringstream bdef;
      bdef << "VERSION 5.8 ;\n"
           << "DIVIDERCHAR \"/\" ;\n"
           << "BUSBITCHARS \"[]\" ;\n"
           << "DESIGN bench20k ;\n"
           << "UNITS DISTANCE MICRONS 1000 ;\n"
           << "DIEAREA ( 0 0 ) ( " << (kSitesPerRow * 200 + 2000) << " "
           << (kBenchRows * 1000 + 2000) << " ) ;\n";
      for (int r = 0; r < kBenchRows; ++r) {
        bdef << "ROW R" << r << " core 1000 " << (1000 + r * 1000)
             << ((r % 2 == 0) ? " N" : " FS") << " DO " << kSitesPerRow
             << " BY 1 STEP 200 0 ;\n";
      }
      bdef << "COMPONENTS " << (kBenchRows * kCellsPerRow) << " ;\n";
      for (int r = 0; r < kBenchRows; ++r) {
        const int y = 1000 + r * 1000;
        const char* ori = (r % 2 == 0) ? "N" : "FS";
        for (int c = 0; c < kCellsPerRow; ++c) {
          const int x = 1000 + c * 800;  // 4 sites pitch, BUFX1 = 2 sites wide (50% util)
          bdef << "  - u_" << r << "_" << c << " BUFX1 + PLACED ( " << x << " " << y << " ) "
               << ori << " ;\n";
        }
      }
      bdef << "END COMPONENTS\nNETS 0 ;\nEND NETS\nEND DESIGN\n";
      const fs::path bench_def = work_dir / "bench20k.def";
      writeText(bench_def, bdef.str());

      check(ecc_placeopt_native::initConfig({}), "bench initConfig failed");
      check(ecc_placeopt_native::initTechLef(tech_lef), "bench initTechLef failed");
      check(ecc_placeopt_native::initLef({cell_lef}), "bench initLef failed");
      check(ecc_placeopt_native::readDef(bench_def), "bench readDef failed");

      ieco::EcoSession bsess;
      auto& bdv = bsess.design();
      check(bdv.attachFromCurrentIdm(), "bench attach failed");

      IncrementalAbacus bab;
      check(bab.init(bdv, {}, /*right_pad_sites=*/0), "bench IncrementalAbacus init failed");
      check(std::abs(bab.movableAreaUm2() -
                     ecc_placeopt::analysis::computeMovableStdCellAreaUm2(bdv)) < 1e-9,
            "bench20k initial movableAreaUm2 mismatch");

      const ieco::InstId mid_inst = bdv.findInst("u_50_100");
      const ieco::MasterId bm_buf4 = bdv.findMaster("BUFX4");
      check(mid_inst != ieco::kInvalidId && bm_buf4 != ieco::kInvalidId, "bench inst lookup failed");

      ieco::EcoTransaction btx(bdv);
      bab.beginTx();
      check(bdv.replaceMaster(mid_inst, bm_buf4), "bench replaceMaster failed");
      check(bab.resizeCell(mid_inst, 1200), "bench resizeCell failed");
      bab.applyPendingToDb();
      check(bab.verifyTouchedSubrows() && bab.verifyLegal(), "bench20k legality check failed");
      check(std::abs(bab.movableAreaUm2() -
                     ecc_placeopt::analysis::computeMovableStdCellAreaUm2(bdv)) < 1e-9,
            "bench20k post-resize movableAreaUm2 mismatch");

      constexpr int kBenchIters = 200;
      volatile int sink = 0;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBenchIters; ++i) {
        sink += bab.verifyLegal() ? 1 : 0;
      }
      const auto t1 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBenchIters; ++i) {
        sink += bab.verifyTouchedSubrows() ? 1 : 0;
      }
      const auto t2 = std::chrono::steady_clock::now();
      check(sink == 2 * kBenchIters, "bench20k verify results unexpected");

      const double full_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchIters;
      const double fast_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / kBenchIters;
      const double speedup = full_us / std::max(fast_us, 1e-6);
      std::cout << "  bench20k: verifyLegal=" << full_us << " us, verifyTouchedSubrows="
                << fast_us << " us (speedup=" << speedup << "x)\n";
      check(speedup > 50.0, "expected >50x speedup on 20K-cell chip, got " + std::to_string(speedup) + "x");

      bab.rollbackTx();
      btx.rollback();
      check(std::abs(bab.movableAreaUm2() -
                     ecc_placeopt::analysis::computeMovableStdCellAreaUm2(bdv)) < 1e-9,
            "bench20k post-rollback movableAreaUm2 mismatch");

      // 6b. Regression test for sticky base_legal_ = false:
      //     Outside-tx mutation -> rolled-back trials -> unverified commit -> verified commit ->
      //     nested depth-2 trials must recover base_legal_ = true and stay on the O(|touched|)
      //     fast path (zero extra full-chip verifyLegal() scans), while an illegal base keeps
      //     base_legal_ == false and never reports a false positive.
      {
        const ieco::InstId m2 = bdv.findInst("u_51_100");
        const ieco::MasterId bm_buf1 = bdv.findMaster("BUFX1");
        check(m2 != ieco::kInvalidId && bm_buf1 != ieco::kInvalidId,
              "bench20k sticky-base lookup failed");
        check(bab.baseLegal(), "bench20k must start with baseLegal() == true");

        // (a) Outside-tx mutation clears base_legal_.
        check(bab.resizeCell(mid_inst, 1200), "outside-tx resizeCell failed");
        check(!bab.baseLegal(), "outside-tx mutation must clear baseLegal()");

        // (b) First trial checks base ONCE on beginTx(), then verifyTouchedSubrows() takes the
        //     O(|touched|) fast path; subsequent rolled-back trials do 0 full scans!
        const uint64_t full_before_rb = bab.fullVerifyCount();
        for (int t = 0; t < 10; ++t) {
          bab.beginTx();
          check(bab.resizeCell(m2, 1200), "trial resizeCell failed");
          check(bab.verifyTouchedSubrows(), "trial verifyTouchedSubrows failed");
          bab.rollbackTx();
        }
        check(bab.baseLegal(), "legal base must remain baseLegal() == true after rollbacks");
        check(bab.fullVerifyCount() == full_before_rb + 1u,
              "10 rolled-back trials after outside-tx edit must run at most 1 full verifyLegal()");

        // (c) Unverified commit clears base_legal_, and a verified commit restores base_legal_ = true.
        bab.beginTx();
        check(bab.resizeCell(mid_inst, 400), "unverified commit resizeCell failed");
        bab.commitTx();  // intentionally unverified
        check(!bab.baseLegal(), "unverified outer commit must clear baseLegal()");

        const uint64_t full_before_commit = bab.fullVerifyCount();
        bab.beginTx();
        check(bab.resizeCell(m2, 1200), "verified commit resizeCell failed");
        check(bab.verifyTouchedSubrows(), "verified commit verifyTouchedSubrows failed");
        bab.commitTx();
        check(bab.baseLegal(), "verified outer commit must restore baseLegal() == true");
        check(bab.fullVerifyCount() == full_before_commit + 1u,
              "re-verifying base on beginTx + verified commit must take only 1 full scan");

        // (d) Nested outer-wave tx + inner trials (as in Post-GR runGuardedGrWave -> ConeOpt)
        //     must run 100% on the O(|touched|) fast path with 0 full scans and >50x speedup!
        const uint64_t full_before_nested = bab.fullVerifyCount();
        bab.beginTx();  // outer wave tx (depth 1)
        bab.beginTx();  // inner trial tx (depth 2)
        check(bab.resizeCell(mid_inst, 1200), "nested resizeCell failed");
        check(bab.verifyTouchedSubrows(), "nested verifyTouchedSubrows failed");
        const auto tn0 = std::chrono::steady_clock::now();
        int nested_ok = 0;
        for (int i = 0; i < kBenchIters; ++i) {
          nested_ok += bab.verifyTouchedSubrows() ? 1 : 0;
        }
        const auto tn1 = std::chrono::steady_clock::now();
        check(nested_ok == kBenchIters, "nested verifyTouchedSubrows results unexpected");
        check(bab.fullVerifyCount() == full_before_nested,
              "nested verifyTouchedSubrows after recovery must execute 0 full verifyLegal() scans");
        const double nested_fast_us =
            std::chrono::duration<double, std::micro>(tn1 - tn0).count() / kBenchIters;
        const double nested_speedup = full_us / std::max(nested_fast_us, 1e-6);
        std::cout << "  bench20k post-recovery nested: verifyTouchedSubrows=" << nested_fast_us
                  << " us (speedup=" << nested_speedup << "x, full_scans=0)\n";
        check(nested_speedup > 50.0,
              "post-recovery nested verifyTouchedSubrows must remain >50x faster than verifyLegal");
        bab.rollbackTx();  // pop depth 2
        bab.rollbackTx();  // pop depth 1
        check(bab.baseLegal(), "baseLegal() must stay true after nested rollback");

        // (e) Illegal base (overflow_failed_ outside tx) must stay baseLegal() == false and
        //     never report true from verifyTouchedSubrows().
        check(!bab.resizeCell(mid_inst, (kSitesPerRow + 10) * 200),
              "oversized outside-tx resize must trigger overflow failure");
        check(!bab.baseLegal(), "illegal overflow base must have baseLegal() == false");
        bab.beginTx();
        check(!bab.verifyTouchedSubrows() && !bab.verifyLegal(),
              "illegal base must fail both verifyTouchedSubrows and verifyLegal");
        bab.rollbackTx();
        check(!bab.baseLegal(), "illegal base must stay baseLegal() == false after rollback");
      }

      bsess.flushAllAndDetach();
    }

    // 7. Data-race-free parallel compute_row_conflict_graph determinism across 1 vs 8 threads
    {
      MockDpDbA413 db;
      db.y.resize(static_cast<size_t>(db.num_movable_nodes));
      for (int i = 0; i < db.num_movable_nodes; ++i) {
        db.y[static_cast<size_t>(i)] = static_cast<double>(i % db.num_sites_y);
      }
      db.flat_net2pin_start_map.push_back(0);
      int pid = 0;
      for (int n = 0; n < db.num_nets; ++n) {
        const int deg = (n == 5) ? 40 : (2 + (n % 5));
        for (int k = 0; k < deg; ++k) {
          db.flat_net2pin_map.push_back(pid);
          db.pin2node_map.push_back((n * 3 + k * 5) % db.num_movable_nodes);
          ++pid;
        }
        db.flat_net2pin_start_map.push_back(pid);
      }
      db.star_pairs = {{1, 18}, {3, 19}, {7, 22}, {4, 15}};
      std::vector<std::vector<int>> dummy_r2n;
      std::vector<unsigned char> adj1, adj8;
      std::vector<std::vector<int>> g1, g8;
      dreamplace_k_reorder_test::compute_row_conflict_graph(db, dummy_r2n, adj1, g1, 1);
      dreamplace_k_reorder_test::compute_row_conflict_graph(db, dummy_r2n, adj8, g8, 8);
      check(adj1 == adj8 && g1 == g8,
            "1-thread and 8-thread compute_row_conflict_graph must match bit-for-bit");
      for (int r1 = 0; r1 < db.num_sites_y; ++r1) {
        for (int r2 = 0; r2 < db.num_sites_y; ++r2) {
          check(adj8[static_cast<size_t>(r1 * db.num_sites_y + r2)] ==
                    adj8[static_cast<size_t>(r2 * db.num_sites_y + r1)],
                "adjacency matrix must be symmetric");
        }
      }
      check(adj8[static_cast<size_t>(1 * db.num_sites_y + 18)] == 1 &&
                adj8[static_cast<size_t>(3 * db.num_sites_y + 19)] == 1,
            "star-pair row conflicts must be recorded");
    }

    // 8. Semantic ICG Liberty equivalence (posedge vs negedge with identical
    //    pin names CK/E/ECK), kGlobalRouting preservation across SpatialHFN, and strict weak
    //    ordering for 2ps quantized slack bucketing.
    {
      // Verify strict weak ordering on a chain of 1ps-spaced slacks:
      std::vector<float> chain_slacks = {-10.0e-12f, -9.0e-12f, -8.0e-12f, -7.0e-12f,
                                         -6.0e-12f, -5.0e-12f};
      auto bucketOf = [](float s) -> int64_t {
        return std::isfinite(s) ? static_cast<int64_t>(std::floor(static_cast<double>(s) / 2e-12))
                                : std::numeric_limits<int64_t>::max();
      };
      auto cmp = [&](size_t a, size_t b) {
        const int64_t ba = bucketOf(chain_slacks[a]);
        const int64_t bb = bucketOf(chain_slacks[b]);
        if (ba != bb) return ba < bb;
        return a < b;
      };
      for (size_t i = 0; i < chain_slacks.size(); ++i) {
        check(!cmp(i, i), "comparator must be irreflexive");
        for (size_t j = 0; j < chain_slacks.size(); ++j) {
          if (cmp(i, j)) check(!cmp(j, i), "comparator must be asymmetric");
          for (size_t k = 0; k < chain_slacks.size(); ++k) {
            if (cmp(i, j) && cmp(j, k)) check(cmp(i, k), "comparator must be transitive");
          }
        }
      }

      if (ieco::TimingView::isOpenStaAvailable()) {
        const char* kIcgLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END BUFX1
MACRO BUFX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.05 0.4 1.15 0.6 ; END END Y
END BUFX4
MACRO ICG_POS_X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END CK
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END E
  PIN ECK DIRECTION OUTPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END ECK
END ICG_POS_X1
MACRO ICG_POS_X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END CK
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END E
  PIN ECK DIRECTION OUTPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 1.45 0.4 1.55 0.6 ; END END ECK
END ICG_POS_X4
MACRO ICG_NEG_X8
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END CK
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END E
  PIN ECK DIRECTION OUTPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 1.45 0.4 1.55 0.6 ; END END ECK
END ICG_NEG_X8
END LIBRARY
)LEF";
        const char* kIcgLib = R"LIB(library (icg_a4_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, pf);
  pulling_resistance_unit : "1kohm";
  lu_table_template (t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.20");
    index_2 ("0.001, 0.10");
  }
  cell (BUFX1) {
    area : 0.4;
    pin (A) { direction : input; capacitance : 0.005; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.05; max_transition : 0.3;
      timing () {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise (t2x2) { values ("0.02, 0.06", "0.04, 0.09"); }
        rise_transition (t2x2) { values ("0.02, 0.08", "0.04, 0.12"); }
        cell_fall (t2x2) { values ("0.02, 0.06", "0.04, 0.09"); }
        fall_transition (t2x2) { values ("0.02, 0.08", "0.04, 0.12"); }
      }
    }
  }
  cell (BUFX4) {
    area : 1.2;
    pin (A) { direction : input; capacitance : 0.012; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.30; max_transition : 0.3;
      timing () {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise (t2x2) { values ("0.015, 0.03", "0.025, 0.045"); }
        rise_transition (t2x2) { values ("0.015, 0.035", "0.025, 0.055"); }
        cell_fall (t2x2) { values ("0.015, 0.03", "0.025, 0.045"); }
        fall_transition (t2x2) { values ("0.015, 0.035", "0.025, 0.055"); }
      }
    }
  }
  cell (ICG_POS_X1) {
    area : 0.8;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    latch (IQ, IQN) { enable : "!CK"; data_in : "E"; }
    pin (CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.005; }
    pin (E) { direction : input; clock_gate_enable_pin : true; capacitance : 0.004; }
    pin (ECK) {
      direction : output; function : "CK & IQ"; clock_gate_out_pin : true; max_capacitance : 0.02; max_transition : 0.25;
      timing () {
        related_pin : "CK"; timing_sense : positive_unate;
        cell_rise (t2x2) { values ("0.04, 0.20", "0.06, 0.25"); }
        rise_transition (t2x2) { values ("0.03, 0.35", "0.05, 0.45"); }
        cell_fall (t2x2) { values ("0.04, 0.20", "0.06, 0.25"); }
        fall_transition (t2x2) { values ("0.03, 0.35", "0.05, 0.45"); }
      }
    }
  }
  cell (ICG_POS_X4) {
    area : 1.6;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    latch (IQ, IQN) { enable : "!CK"; data_in : "E"; }
    pin (CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.010; }
    pin (E) { direction : input; clock_gate_enable_pin : true; capacitance : 0.005; }
    pin (ECK) {
      direction : output; function : "CK & IQ"; clock_gate_out_pin : true; max_capacitance : 0.20; max_transition : 0.25;
      timing () {
        related_pin : "CK"; timing_sense : positive_unate;
        cell_rise (t2x2) { values ("0.03, 0.07", "0.04, 0.09"); }
        rise_transition (t2x2) { values ("0.02, 0.08", "0.03, 0.11"); }
        cell_fall (t2x2) { values ("0.03, 0.07", "0.04, 0.09"); }
        fall_transition (t2x2) { values ("0.02, 0.08", "0.03, 0.11"); }
      }
    }
  }
  cell (ICG_NEG_X8) {
    area : 1.6;
    clock_gating_integrated_cell : latch_negedge_precontrol;
    latch (IQ, IQN) { enable : "CK"; data_in : "E"; }
    pin (CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.012; }
    pin (E) { direction : input; clock_gate_enable_pin : true; capacitance : 0.005; }
    pin (ECK) {
      direction : output; function : "CK | !IQ"; clock_gate_out_pin : true; max_capacitance : 0.80; max_transition : 0.25;
      timing () {
        related_pin : "CK"; timing_sense : positive_unate;
        cell_rise (t2x2) { values ("0.02, 0.04", "0.03, 0.06"); }
        rise_transition (t2x2) { values ("0.015, 0.04", "0.025, 0.06"); }
        cell_fall (t2x2) { values ("0.02, 0.04", "0.03, 0.06"); }
        fall_transition (t2x2) { values ("0.015, 0.04", "0.025, 0.06"); }
      }
    }
  }
}
)LIB";
        std::ostringstream idef;
        idef << "VERSION 5.8 ;\nDIVIDERCHAR \"/\" ;\nBUSBITCHARS \"[]\" ;\n"
             << "DESIGN icg_a4_top ;\nUNITS DISTANCE MICRONS 1000 ;\n"
             << "DIEAREA ( 0 0 ) ( 20000 10000 ) ;\n";
        for (int r = 0; r < 6; ++r) {
          idef << "ROW R" << r << " core 1000 " << (1000 + r * 1000)
               << ((r % 2 == 0) ? " N" : " FS") << " DO 80 BY 1 STEP 200 0 ;\n";
        }
        idef << "COMPONENTS 9 ;\n"
             << "  - u_icg ICG_POS_X1 + PLACED ( 2000 2000 ) N ;\n";
        for (int k = 0; k < 8; ++k) {
          idef << "  - u_ld" << k << " BUFX1 + PLACED ( " << (4000 + k * 1400)
               << " 3000 ) FS ;\n";
        }
        idef << "END COMPONENTS\nPINS 2 ;\n"
             << "  - clk + NET n_clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\n"
             << "  - en + NET n_en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;\n"
             << "END PINS\nNETS 3 ;\n"
             << "  - n_clk ( PIN clk ) ( u_icg CK ) ;\n"
             << "  - n_en ( PIN en ) ( u_icg E ) ;\n"
             << "  - n_gclk ( u_icg ECK )";
        for (int k = 0; k < 8; ++k) idef << " ( u_ld" << k << " A )";
        idef << " ;\nEND NETS\nEND DESIGN\n";

        const fs::path icg_lef = work_dir / "icg_cells.lef";
        const fs::path icg_lib = work_dir / "icg_a4.lib";
        const fs::path icg_sdc = work_dir / "icg_a4.sdc";
        const fs::path icg_def = work_dir / "icg_a4.def";
        writeText(icg_lef, kIcgLef);
        writeText(icg_lib, kIcgLib);
        writeText(icg_sdc, "set_max_transition 0.25 [current_design]\n");
        writeText(icg_def, idef.str());

        check(ecc_placeopt_native::initConfig({}), "icg initConfig failed");
        check(ecc_placeopt_native::initTechLef(tech_lef), "icg initTechLef failed");
        check(ecc_placeopt_native::initLef({icg_lef}), "icg initLef failed");
        check(ecc_placeopt_native::readDef(icg_def), "icg readDef failed");

        ieco::EcoSession isess;
        check(isess.design().attachFromCurrentIdm(), "icg attach design failed");
        ieco::OpenStaAttachConfig ocfg;
        ocfg.max_lib_paths = {icg_lib.string()};
        ocfg.sdc_path = icg_sdc.string();
        ocfg.top_module_name = "icg_a4_top";
        check(isess.timing().attachFromOpenSta(ocfg), "icg attach OpenSTA failed");

        ecc_placeopt::analysis::ParasiticEstimator ipe(isess.design(), isess.timing());
        ipe.estimateAllPlacementRc(/*include_clocks=*/false);
        isess.timing().updateIncremental();
        // Simulate active kGlobalRouting source to verify preservation across SpatialHFN.
        ipe.setSource(ecc_placeopt::analysis::ParasiticsSrc::kGlobalRouting);

        ecc_placeopt::opt::SpatialHfnOptions hopts;
        hopts.min_drv_sinks = 4;
        hopts.max_utilization = 0.90;
        const auto hres = ecc_placeopt::opt::runSpatialHfnSynthesis(isess, ipe, hopts);
        const ieco::InstId icg_id = isess.design().findInst("u_icg");
        check(icg_id != ieco::kInvalidId, "u_icg missing");
        const std::string_view chosen_master =
            isess.design().masterName(isess.design().instMaster(icg_id));
        check(chosen_master == "ICG_POS_X4",
              std::string("posedge ICG must upsize to ICG_POS_X4 (never negedge ICG_NEG_X8), got ") +
                  std::string(chosen_master));
        check(hres.icg_upsized == 1u, "SpatialHfnResult::icg_upsized must report 1");
        check(ipe.source() == ecc_placeopt::analysis::ParasiticsSrc::kGlobalRouting,
              "SpatialHFN must not clobber kGlobalRouting source to kPlacement");
        isess.flushAllAndDetach();
      }
    }

    fs::remove_all(work_dir);
    std::cout << "test_libecc_legalize PASSED (avg_util=" << avg_u << ", p95=" << p95_u << ")\n";
    return 0;
  } catch (...) {
    fs::remove_all(work_dir);
    throw;
  }
}
