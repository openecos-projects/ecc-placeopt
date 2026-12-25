// SPDX-License-Identifier: Apache-2.0
// Unit tests for PhyMap-NLDM (MVP 1):
//   1. Exhaustive NP4 canonicalization verification across all 65,536 truth tables.
//   2. Multi-output AIG + K=4 cut enumeration + 3-pass NLDM mapping bit-exact simulation
//      (with and without arrival-aware AND-tree balancing).
//   3. Physical NLDM + wireload + required-time discrimination:
//      verifies critical heavy-load branch splits compact slow AOI22 into fast low-stack
//      gates while off-critical light-load branch retains compact AOI22 to save area.
//   4. Physical arrival-aware AND-tree balancing timing gain & Boolean equivalence.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ecc_placeopt/opt/phymap/phymap_aig.hpp"
#include "ecc_placeopt/opt/phymap/phymap_library.hpp"
#include "ecc_placeopt/opt/phymap/phymap_mapper.hpp"

#define PHYMAP_CHECK(cond)                                                                      \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " check failed: " #cond << "\n"; \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

using namespace ecc_placeopt::phymap;

namespace {

NldmLut2D makeLinearLut(float base_ps, float slew_slope, float cap_slope_ps_per_ff) {
  NldmLut2D lut;
  lut.slew_axis_ps = {10.0f, 50.0f, 150.0f};
  lut.cap_axis_ff = {1.0f, 10.0f, 40.0f};
  lut.values_ps.resize(9);
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      lut.values_ps[i * 3 + j] =
          base_ps + slew_slope * lut.slew_axis_ps[i] + cap_slope_ps_per_ff * lut.cap_axis_ff[j];
    }
  }
  return lut;
}

PhyCell makeSyntheticCell(const std::string& name, uint8_t k, uint16_t tt, int8_t sense,
                          float area_um2, float pin_cap_ff, float base_delay_ps,
                          float cap_slope_ps_per_ff, float max_cap_ff = 200.0f) {
  PhyCell c;
  c.name = name;
  c.out_term = "Y";
  c.num_inputs = k;
  c.truth_table = tt;
  c.area_um2 = area_um2;
  c.leakage_w = area_um2 * 1e-9f;
  c.max_cap_ff = max_cap_ff;
  c.max_slew_ps = 600.0f;
  for (uint8_t p = 0; p < k; ++p) {
    c.in_terms[p] = std::string("A") + std::to_string(p);
    c.pin_cap_r_ff[p] = pin_cap_ff;
    c.pin_cap_f_ff[p] = pin_cap_ff;
    c.arcs[p].sense = sense;
    // Slightly differentiate pin delays (later pins slightly slower) to test pin-swap symmetry.
    const float pin_off = 1.5f * static_cast<float>(p);
    c.arcs[p].cell_rise = makeLinearLut(base_delay_ps + pin_off, 0.15f, cap_slope_ps_per_ff);
    c.arcs[p].cell_fall = makeLinearLut(base_delay_ps + pin_off, 0.15f, cap_slope_ps_per_ff);
    c.arcs[p].rise_trans = makeLinearLut(12.0f, 0.20f, cap_slope_ps_per_ff * 1.4f);
    c.arcs[p].fall_trans = makeLinearLut(12.0f, 0.20f, cap_slope_ps_per_ff * 1.4f);
  }
  return c;
}

PhyMapLibrary buildSyntheticNldmLibrary() {
  PhyMapLibrary lib;
  // Variable masks: x0=0xAAAA, x1=0xCCCC, x2=0xF0F0, x3=0xFF00.
  const uint16_t x0 = 0xAAAAu, x1 = 0xCCCCu, x2 = 0xF0F0u, x3 = 0xFF00u;

  // Inverters (X1 small slow, X4 strong fast)
  lib.addCell(
      makeSyntheticCell("INV_X1", 1, static_cast<uint16_t>(~x0), -1, 0.6f, 1.0f, 12.0f, 2.5f));
  lib.addCell(
      makeSyntheticCell("INV_X4", 1, static_cast<uint16_t>(~x0), -1, 1.4f, 3.0f, 8.0f, 0.55f));

  // Buffers
  lib.addCell(makeSyntheticCell("BUF_X1", 1, x0, +1, 0.9f, 1.0f, 22.0f, 2.2f));
  lib.addCell(makeSyntheticCell("BUF_X4", 1, x0, +1, 2.0f, 3.0f, 16.0f, 0.50f));

  // NAND2: ~(x0 & x1)
  lib.addCell(makeSyntheticCell("NAND2_X1", 2, static_cast<uint16_t>(~(x0 & x1)), -1, 0.8f, 1.2f,
                                16.0f, 2.8f));
  lib.addCell(makeSyntheticCell("NAND2_X4", 2, static_cast<uint16_t>(~(x0 & x1)), -1, 1.8f, 3.5f,
                                11.0f, 0.60f));

  // NOR2: ~(x0 | x1)
  lib.addCell(makeSyntheticCell("NOR2_X1", 2, static_cast<uint16_t>(~(x0 | x1)), -1, 0.9f, 1.3f,
                                18.0f, 3.0f));
  lib.addCell(makeSyntheticCell("NOR2_X4", 2, static_cast<uint16_t>(~(x0 | x1)), -1, 2.0f, 3.6f,
                                12.0f, 0.65f));

  // AND2: x0 & x1
  lib.addCell(
      makeSyntheticCell("AND2_X1", 2, static_cast<uint16_t>(x0 & x1), +1, 1.1f, 1.2f, 26.0f, 2.4f));
  lib.addCell(makeSyntheticCell("AND2_X4", 2, static_cast<uint16_t>(x0 & x1), +1, 2.4f, 3.4f, 18.0f,
                                0.55f));

  // XOR2: x0 ^ x1
  lib.addCell(
      makeSyntheticCell("XOR2_X1", 2, static_cast<uint16_t>(x0 ^ x1), 0, 1.6f, 1.8f, 32.0f, 2.6f));

  // AOI21: ~((x0 & x1) | x2)
  lib.addCell(makeSyntheticCell("AOI21_X1", 3, static_cast<uint16_t>(~((x0 & x1) | x2)), -1, 1.2f,
                                1.5f, 24.0f, 3.4f));
  lib.addCell(makeSyntheticCell("AOI21_X4", 3, static_cast<uint16_t>(~((x0 & x1) | x2)), -1, 2.8f,
                                4.0f, 16.0f, 0.85f));

  // AOI22 (compact high-stack 4-in gate: tiny area 1.5 um^2, VERY slow slope under heavy load!)
  lib.addCell(makeSyntheticCell("AOI22_X1", 4, static_cast<uint16_t>(~((x0 & x1) | (x2 & x3))), -1,
                                1.5f, 1.6f, 30.0f, 5.5f, 80.0f));

  // OAI22
  lib.addCell(makeSyntheticCell("OAI22_X1", 4, static_cast<uint16_t>(~((x0 | x1) & (x2 | x3))), -1,
                                1.5f, 1.6f, 32.0f, 5.5f, 80.0f));

  lib.finalize();
  return lib;
}

std::vector<uint8_t> simAig(const PhyAig& aig, uint32_t pi_bits) {
  std::vector<uint8_t> val(aig.numNodes(), 0);
  for (uint32_t i = 0; i < aig.numPis(); ++i) {
    val[aig.pis[i].node_id] = static_cast<uint8_t>((pi_bits >> i) & 1u);
  }
  for (uint32_t id = 1; id < aig.numNodes(); ++id) {
    if (aig.nodes[id].is_pi) continue;
    const auto& n = aig.nodes[id];
    const uint8_t a = val[litNode(n.fanin0)] ^ (litCompl(n.fanin0) ? 1u : 0u);
    const uint8_t b = val[litNode(n.fanin1)] ^ (litCompl(n.fanin1) ? 1u : 0u);
    val[id] = static_cast<uint8_t>(a & b);
  }
  std::vector<uint8_t> outs(aig.numPos(), 0);
  for (uint32_t j = 0; j < aig.numPos(); ++j) {
    const AigLit l = aig.pos[j].lit;
    outs[j] = static_cast<uint8_t>(val[litNode(l)] ^ (litCompl(l) ? 1u : 0u));
  }
  return outs;
}

std::vector<uint8_t> simMapped(const PhyMapResult& res, const PhyMapLibrary& lib,
                               uint32_t pi_bits) {
  std::vector<uint8_t> sig(res.num_pis + res.gates.size(), 0);
  for (uint32_t i = 0; i < res.num_pis; ++i) {
    sig[i] = static_cast<uint8_t>((pi_bits >> i) & 1u);
  }
  for (const auto& g : res.gates) {
    const auto& cell = lib.cells[g.cell_idx];
    uint32_t assign = 0;
    for (uint8_t p = 0; p < g.num_inputs; ++p) {
      if (sig[g.input_signals[p]]) assign |= (1u << p);
    }
    sig[res.num_pis + g.gate_id] = static_cast<uint8_t>((cell.truth_table >> assign) & 1u);
  }
  std::vector<uint8_t> outs(res.po_driver_signals.size(), 0);
  for (size_t j = 0; j < res.po_driver_signals.size(); ++j) {
    outs[j] = sig[res.po_driver_signals[j]];
  }
  return outs;
}

void testNp4Exhaustive() {
  const auto& tbl = getNp4CanonTable();
  unsigned classes = 0;
  for (uint32_t tt = 0; tt < 65536; ++tt) {
    const auto& ce = tbl[tt];
    const uint16_t mapped = applyNp4Transform(static_cast<uint16_t>(tt), ce.perm, ce.in_neg);
    PHYMAP_CHECK(mapped == ce.canon_tt);
    PHYMAP_CHECK(ce.canon_tt <= tt);
    PHYMAP_CHECK(tbl[ce.canon_tt].canon_tt == ce.canon_tt);
    // Verify perm is a bijection on {0,1,2,3}.
    uint8_t seen = 0;
    for (uint8_t j = 0; j < 4; ++j) {
      PHYMAP_CHECK(ce.perm[j] < 4);
      seen |= static_cast<uint8_t>(1u << ce.perm[j]);
    }
    PHYMAP_CHECK(seen == 0x0Fu);
    classes += ce.canon_tt == tt;
    // Input negation and adjacent transposition generate the full NP orbit.
    for (unsigned i = 0; i < 4; ++i) {
      auto perm = std::array<uint8_t, 4>{0, 1, 2, 3};
      PHYMAP_CHECK(tbl[applyNp4Transform(tt, perm, 1u << i)].canon_tt == ce.canon_tt);
      if (i < 3) {
        std::swap(perm[i], perm[i + 1]);
        PHYMAP_CHECK(tbl[applyNp4Transform(tt, perm, 0)].canon_tt == ce.canon_tt);
      }
    }
  }
  PHYMAP_CHECK(classes == 402);
  std::cout << "[PASS] testNp4Exhaustive (all 65536 truth tables verified)\n";
}

void testMultiOutputBitExact() {
  const PhyMapLibrary lib = buildSyntheticNldmLibrary();

  PhyAig aig;
  const DelaySlewRF pi_arr{0.0f, 0.0f, 25.0f, 25.0f};
  std::vector<AigLit> x;
  for (int i = 0; i < 6; ++i) {
    x.push_back(aig.addPi(10.0f * i, 5.0f * (i % 3), pi_arr));
  }
  // Build rich multi-level logic with XOR, AOI22, OAI21, shared internal nodes.
  const AigLit n1 = aig.makeAnd(x[0], x[1], 15.0f, 8.0f);
  const AigLit n2 = aig.makeAnd(x[2], x[3], 25.0f, 10.0f);
  const AigLit aoi22 = litNot(aig.makeOr(n1, n2, 20.0f, 12.0f));
  const AigLit xr = aig.makeXor(x[4], x[5], 45.0f, 12.0f);
  const AigLit mux = aig.makeOr(aig.makeAnd(x[0], xr, 30.0f, 16.0f),
                                aig.makeAnd(litNot(x[0]), aoi22, 25.0f, 16.0f), 28.0f, 18.0f);
  const AigLit po2 = litNot(aig.makeOr(aig.makeAnd(n1, x[4], 30.0f, 14.0f), x[5], 40.0f, 15.0f));

  aig.addPo(aoi22, 20.0f, 25.0f, 5.0f, true, 120.0f, 120.0f);
  aig.addPo(mux, 30.0f, 30.0f, 12.0f, true, 140.0f, 140.0f);
  aig.addPo(po2, 42.0f, 28.0f, 4.0f, true, 200.0f, 200.0f);
  aig.recomputeFanouts();

  for (bool bal : {false, true}) {
    PhyMapOptions opts;
    opts.enable_arrival_balance = bal;
    const PhyMapResult res = mapPhyAig(aig, lib, opts);
    PHYMAP_CHECK(res.success);
    PHYMAP_CHECK(res.mapped_gate_count > 0);
    for (uint32_t v = 0; v < 64; ++v) {
      const auto gold = simAig(aig, v);
      const auto got = simMapped(res, lib, v);
      PHYMAP_CHECK(gold == got);
    }
  }
  std::cout << "[PASS] testMultiOutputBitExact (64/64 vectors matched, balance OFF & ON)\n";
}

void testPhysicalNldmDiscrimination() {
  const PhyMapLibrary lib = buildSyntheticNldmLibrary();

  // Two disjoint AOI22 branches in one cone:
  //   Branch A (PO 0): CRITICAL + HEAVY LOAD (40 fF + 60 um wire), tight required time!
  //                    AOI22_X1 explodes under 40 fF (~30 + 5.5*40 = 250 ps).
  //                    Low-stack strong-drive NAND2_X4 + NOR2_X4/INV_X4 stays fast (~95 ps)!
  //   Branch B (PO 1): OFF-CRITICAL + LIGHT LOAD (2 fF + 2 um wire), huge slack (+400 ps).
  //                    Single compact AOI22_X1 (area 1.5 um^2) satisfies timing & saves area!
  PhyAig aig;
  const DelaySlewRF pi_arr{0.0f, 0.0f, 20.0f, 20.0f};
  // Branch A PIs
  const AigLit a0 = aig.addPi(0.0f, 0.0f, pi_arr);
  const AigLit a1 = aig.addPi(2.0f, 0.0f, pi_arr);
  const AigLit a2 = aig.addPi(0.0f, 2.0f, pi_arr);
  const AigLit a3 = aig.addPi(2.0f, 2.0f, pi_arr);
  const AigLit br_a = litNot(
      aig.makeOr(aig.makeAnd(a0, a1, 5.0f, 2.0f), aig.makeAnd(a2, a3, 5.0f, 4.0f), 8.0f, 3.0f));
  aig.addPo(br_a, 68.0f, 3.0f, 40.0f, true, 120.0f, 120.0f);

  // Branch B PIs
  const AigLit b0 = aig.addPi(100.0f, 100.0f, pi_arr);
  const AigLit b1 = aig.addPi(102.0f, 100.0f, pi_arr);
  const AigLit b2 = aig.addPi(100.0f, 102.0f, pi_arr);
  const AigLit b3 = aig.addPi(102.0f, 102.0f, pi_arr);
  const AigLit br_b = litNot(aig.makeOr(aig.makeAnd(b0, b1, 101.0f, 101.0f),
                                        aig.makeAnd(b2, b3, 101.0f, 101.0f), 101.0f, 101.0f));
  aig.addPo(br_b, 103.0f, 101.0f, 2.0f, true, 500.0f, 500.0f);
  aig.recomputeFanouts();

  PhyMapOptions opts;
  opts.enable_arrival_balance = false;
  opts.exact_refine_rounds = 3;
  const PhyMapResult res = mapPhyAig(aig, lib, opts);
  PHYMAP_CHECK(res.success);

  // Check bit-exact equivalence across all 2^8 = 256 vectors.
  for (uint32_t v = 0; v < 256; ++v) {
    PHYMAP_CHECK(simAig(aig, v) == simMapped(res, lib, v));
  }

  // Inspect PO 0 (critical heavy-load) vs PO 1 (off-critical light-load) drivers!
  const uint32_t po0_gid = res.po_driver_signals[0] - res.num_pis;
  const uint32_t po1_gid = res.po_driver_signals[1] - res.num_pis;
  const std::string& po0_cell = lib.cells[res.gates[po0_gid].cell_idx].name;
  const std::string& po1_cell = lib.cells[res.gates[po1_gid].cell_idx].name;

  std::cout << "[INFO] Physical discrimination: crit_PO0_drv=" << po0_cell
            << " (arr=" << res.gates[po0_gid].arrival.worstArr() << "ps)"
            << " | slack_PO1_drv=" << po1_cell << " (arr=" << res.gates[po1_gid].arrival.worstArr()
            << "ps)\n";

  // Critical heavy-load branch MUST reject slow 4-stack AOI22_X1 and pick fast X4 low-stack driver!
  PHYMAP_CHECK(po0_cell != "AOI22_X1");
  PHYMAP_CHECK(po0_cell.find("_X4") != std::string::npos);
  // Off-critical light-load branch MUST keep compact AOI22_X1 to save area!
  PHYMAP_CHECK(po1_cell == "AOI22_X1");
  std::cout << "[PASS] testPhysicalNldmDiscrimination\n";
}

void testArrivalAwareBalancing() {
  const PhyMapLibrary lib = buildSyntheticNldmLibrary();

  // Unbalanced 4-input AND chain (((a & b) & c) & d) where `a` arrives LATE (+200 ps)!
  PhyAig aig;
  const AigLit a = aig.addPi(0.0f, 0.0f, {200.0f, 200.0f, 20.0f, 20.0f});
  const AigLit b = aig.addPi(2.0f, 0.0f, {0.0f, 0.0f, 20.0f, 20.0f});
  const AigLit c = aig.addPi(4.0f, 0.0f, {0.0f, 0.0f, 20.0f, 20.0f});
  const AigLit d = aig.addPi(6.0f, 0.0f, {0.0f, 0.0f, 20.0f, 20.0f});
  const AigLit ab = aig.makeAnd(a, b, 2.0f, 1.0f);
  const AigLit abc = aig.makeAnd(ab, c, 3.0f, 2.0f);
  const AigLit abcd = aig.makeAnd(abc, d, 4.0f, 3.0f);
  aig.addPo(abcd, 5.0f, 4.0f, 10.0f, true, 250.0f, 250.0f);
  aig.recomputeFanouts();

  const PhyAig bal = balancePhyAigByArrival(aig, 20.0f, 0.1f);
  for (uint32_t v = 0; v < 16; ++v) {
    PHYMAP_CHECK(simAig(aig, v) == simAig(bal, v));
  }
  // In the balanced AIG, late input `a` (node 1) must be a direct fanin of the root AND!
  const uint32_t root = litNode(bal.pos[0].lit);
  const auto& rn = bal.nodes[root];
  const bool a_at_root = (litNode(rn.fanin0) == 1u) || (litNode(rn.fanin1) == 1u);
  PHYMAP_CHECK(a_at_root);

  PhyMapOptions o_off;
  o_off.enable_arrival_balance = false;
  o_off.cut_opts.max_k = 2;  // Force 2-in gates so tree structure directly governs arrival
  PhyMapOptions o_on = o_off;
  o_on.enable_arrival_balance = true;

  const PhyMapResult r_off = mapPhyAig(aig, lib, o_off);
  const PhyMapResult r_on = mapPhyAig(aig, lib, o_on);
  PHYMAP_CHECK(r_off.success && r_on.success);
  for (uint32_t v = 0; v < 16; ++v) {
    PHYMAP_CHECK(simAig(aig, v) == simMapped(r_off, lib, v));
    PHYMAP_CHECK(simAig(aig, v) == simMapped(r_on, lib, v));
  }
  std::cout << "[INFO] Arrival-aware balance: arr_off=" << r_off.final_worst_arr_ps
            << "ps -> arr_on=" << r_on.final_worst_arr_ps << "ps\n";
  PHYMAP_CHECK(r_on.final_worst_arr_ps < r_off.final_worst_arr_ps - 10.0f);
  std::cout << "[PASS] testArrivalAwareBalancing\n";
}

void testTimingBudgetAndElectricalLimits() {
  const auto lut = [](float x) { return NldmLut2D{{1}, {1}, {x}}; };
  auto a = makeSyntheticCell("legal", 1, 0x5555, -1, 1, 1, 1, 0, 100);
  a.arcs[0].cell_rise = lut(90);
  a.arcs[0].cell_fall = lut(180);
  auto b = a;
  b.name = "overloaded";
  b.arcs[0].cell_rise = b.arcs[0].cell_fall = lut(120);
  b.max_cap_ff = 1;
  b.area_um2 = 0.1;
  PhyMapLibrary lib;
  lib.addCell(a);
  lib.addCell(b);
  lib.finalize();
  PhyAig g;
  const auto pi = g.addPi(0, 0);
  g.addPo(litNot(pi), 0, 0, 20, true, 100, 200);
  PhyMapOptions o;
  o.wire_cap_ff_per_um = o.wire_res_kohm_per_um = 0;
  for (unsigned rounds : {0u, 1u, 3u}) {
    o.exact_refine_rounds = rounds;
    auto res = mapPhyAig(g, lib, o);
    PHYMAP_CHECK(res.success && res.gates.size() == 1 && res.gates[0].cell_idx == 0);
    PHYMAP_CHECK(res.pass1_wns_ps == 10 && res.final_wns_ps == 10);
  }
  lib.cells[0].max_cap_ff = 10;
  PHYMAP_CHECK(!mapPhyAig(g, lib, o).success);
  lib.cells[0].max_cap_ff = 100;
  lib.cells[1].max_cap_ff = 100;
  g.pos[0].req_r_ps = 80;
  // A is fastest on the constrained transition. B is cheaper but exceeds
  // the frozen 10 ps residual violation by 30 ps.
  lib.cells[1].arcs[0].cell_fall = lut(190);
  const auto res = mapPhyAig(g, lib, o);
  PHYMAP_CHECK(res.success && res.pass1_wns_ps == -10 && res.final_wns_ps == -10);
  PHYMAP_CHECK(res.gates[0].req_r_ps == 90);
  g.pos[0].req_f_ps = std::numeric_limits<float>::infinity();
  PHYMAP_CHECK(mapPhyAig(g, lib, o).final_wns_ps == -10);
}

PhyCell constantArcCell(const std::string& name, float delay, float area, float max_cap = 200,
                        uint8_t k = 1, uint16_t tt = 0x5555) {
  auto c = makeSyntheticCell(name, k, tt, tt == 0x8888 ? 1 : -1, area, 1, delay, 0, max_cap);
  for (unsigned i = 0; i < k; ++i) {
    c.arcs[i].cell_rise = c.arcs[i].cell_fall = {{1}, {1}, {delay}};
    c.arcs[i].rise_trans = c.arcs[i].fall_trans = {{1}, {1}, {20}};
  }
  return c;
}

void testReceiverBudgets() {
  PhyMapLibrary lib;
  lib.addCell(constantArcCell("fast", 50, 2));
  lib.addCell(constantArcCell("small", 180, 1));
  lib.finalize();
  PhyAig g;
  auto late = g.addPi(0, 0, {150, 150, 20, 20});
  auto early = g.addPi(0, 0, {0, 0, 20, 20});
  g.addPo(litNot(late), 0, 0, 2, true, 100, 100);
  g.addPo(litNot(early), 0, 0, 2, true, 100, 100);
  // A 100 ps violation at one PO must not authorize a new 80 ps violation
  // at another PO, even when both covers have exactly the same WNS.
  auto result = mapPhyAig(g, lib);
  PHYMAP_CHECK(result.success && result.pass1_wns_ps == -100 && result.final_wns_ps == -100);
  auto second = result.gates.at(result.po_driver_signals.at(1) - result.num_pis);
  PHYMAP_CHECK(second.arrival.worstArr() == 50 && second.req_r_ps == 100);
  // Explicit slack relaxation is still allowed.
  PhyMapOptions relaxed;
  relaxed.timing_relax_ps = 80;
  result = mapPhyAig(g, lib, relaxed);
  PHYMAP_CHECK(result.success);
  PHYMAP_CHECK(result.gates.at(result.po_driver_signals.at(1) - result.num_pis)
                   .arrival.worstArr() == 180);

  // The same rule applies within one receiver, independently for each edge.
  PhyAig single;
  auto pi = single.addPi(0, 0, {0, 150, 20, 20});
  single.addPo(litNot(pi), 0, 0, 2, true, 100, 100);
  // At the 2 fF actual load the rise delay ties, while at the initial
  // estimated load the fast cell wins Pass 1 outright.
  lib.cells[1].arcs[0].cell_rise = makeLinearLut(48, 0, 1);
  result = mapPhyAig(single, lib);
  PHYMAP_CHECK(result.success && result.gates.at(0).arrival.arr_f_ps == 50);
  PHYMAP_CHECK(result.gates.at(0).req_r_ps == 200 && result.gates.at(0).req_f_ps == 100);
}

void testPass1LoadRepair() {
  PhyAig g;
  auto pi = g.addPi(0, 0, {0, 0, 20, 20});
  g.addPo(litNot(pi), 200, 0, 2, true, 40, 40);
  PhyMapLibrary lib;
  lib.addCell(constantArcCell("legal", 40, 2));
  lib.addCell(constantArcCell("overloaded", 10, 1, 15));
  lib.finalize();
  // The fast INV can drive the estimate but not the actual 50 fF. Freeze
  // after repairing its overload, even if area refinement is disabled.
  for (uint32_t rounds : {0u, 3u}) {
    PhyMapOptions opts;
    opts.exact_refine_rounds = rounds;
    auto result = mapPhyAig(g, lib, opts);
    PHYMAP_CHECK(result.success && result.gates.size() == 1);
    PHYMAP_CHECK(result.gates[0].cell_idx == 0);
    PHYMAP_CHECK(std::abs(result.gates[0].exact_cap_ff - 50) < 1e-4f);
    PHYMAP_CHECK(std::abs(result.pass1_wns_ps + 10.4f) < 1e-4f);
    PHYMAP_CHECK(result.final_wns_ps == result.pass1_wns_ps);
  }
  lib.cells[0].max_cap_ff = 20;
  PHYMAP_CHECK(!mapPhyAig(g, lib).success);
}

void testSharedOppositePhases() {
  PhyMapLibrary lib;
  lib.addCell(constantArcCell("INV", 12, 1));
  lib.addCell(constantArcCell("NAND", 20, 2, 200, 2, 0x7777));
  lib.addCell(constantArcCell("AND", 15, 2, 200, 2, 0x8888));
  lib.finalize();
  PhyAig g;
  auto a = g.addPi(0, 0), b = g.addPi(0, 0);
  auto root = g.makeAnd(a, b, 0, 0);
  g.addPo(root, 0, 0, 2, true, 100, 100);
  g.addPo(litNot(root), 0, 0, 2, true, 100, 100);
  auto result = mapPhyAig(g, lib);
  PHYMAP_CHECK(result.success && result.gates.size() == 2 && result.mapped_area_um2 == 3);
  PHYMAP_CHECK(lib.cells[result.gates[1].cell_idx].name == "INV");
  PHYMAP_CHECK(result.gates[1].input_signals[0] == result.num_pis);
  for (unsigned v = 0; v < 4; ++v) PHYMAP_CHECK(simMapped(result, lib, v) == simAig(g, v));
  // Tighten both outputs so neither phase can afford an additional inverter.
  for (auto& po : g.pos) po.req_r_ps = po.req_f_ps = 20;
  result = mapPhyAig(g, lib);
  PHYMAP_CHECK(result.success && result.mapped_area_um2 == 4 && result.final_wns_ps == 0);
}

void testSinkLoadsAndHelpers() {
  auto lib = buildSyntheticNldmLibrary();
  PhyAig g;
  const auto p = g.addPi(100, 0);
  g.addPo(litNot(p), 100, 0, 4, true, 200, 200);
  g.pos.back().sinks = {{0, 0, 2, 200, 200}, {200, 0, 2, 200, 200}};
  auto r = mapPhyAig(g, lib);
  PHYMAP_CHECK(r.success && r.gates.size() == 1);
  PHYMAP_CHECK(std::abs(r.gates[0].exact_cap_ff - 52) < 1e-4);
  PHYMAP_CHECK(std::abs(r.est_hpwl_um - 200) < 1e-4);
  PHYMAP_CHECK(std::abs(r.final_worst_arr_ps - r.gates.front().arrival.worstArr() - 2.8) < 1e-4);
  g.addPo(p, 100, 0);
  g.addPo(litNot(p), 100, 0);
  for (bool no_buf : {false, true}) {
    if (no_buf) {
      PhyMapLibrary inv;
      for (auto i : lib.inv_cells) inv.addCell(lib.cells[i]);
      inv.finalize();
      lib = std::move(inv);
    }
    r = mapPhyAig(g, lib);
    PHYMAP_CHECK(r.success && r.gates.size() >= 3);
    PHYMAP_CHECK(r.po_driver_signals[0] != r.po_driver_signals[2]);
    for (auto s : r.po_driver_signals) PHYMAP_CHECK(s >= r.num_pis);
    for (int v = 0; v < 2; ++v) PHYMAP_CHECK(simAig(g, v) == simMapped(r, lib, v));
  }
  g.addPo(kLitConst1, 0, 0);
  PHYMAP_CHECK(!mapPhyAig(g, lib).success);
}

void testConditionalArcsAndBinding() {
  auto c = makeSyntheticCell("select", 1, 0x5555, -1, 1, 1, 1, 0);
  c.arcs[0].cell_fall = {{396.563f}, {7.25499f}, {110.806f}};
  auto arc = c.arcs[0];
  arc.sense = 1;
  arc.cell_fall.values_ps[0] = 145.008f;
  c.conditional_arcs[0].push_back(arc);
  const DelaySlewRF pi = {0, 0, 396.563f, 396.563f};
  PHYMAP_CHECK(std::abs(c.eval(&pi, 7.25499f).arr_f_ps - 145.008f) < 1e-4);
  auto lut = makeLinearLut(-20, 0.1f, 1);
  PHYMAP_CHECK(std::abs(lut.eval(30, 5) + 12) < 1e-4);
  PhyMapLibrary lib;
  lib.addCell(makeSyntheticCell("INV", 1, 0x5555, -1, 1, 1, 20, 1));
  lib.addCell(makeSyntheticCell("asymmetric", 2, 0x4444, 0, 1, 1, 10, 1));
  lib.addCell(makeSyntheticCell("AND4", 4, 0x8000, 1, 1, 1, 10, 1));
  lib.finalize();
  PHYMAP_CHECK(lib.cells.back().sym_perms.size() == 24);
  PhyAig g;
  auto a = g.addPi(0, 0), b = g.addPi(0, 0);
  g.addPo(g.makeAnd(a, litNot(b), 0, 0), 0, 0);
  auto r = mapPhyAig(g, lib);
  PHYMAP_CHECK(r.success && r.gates.size() == 1);
  for (int v = 0; v < 4; ++v) PHYMAP_CHECK(simAig(g, v) == simMapped(r, lib, v));
  g.nodes.back().fanin0 = makeLit(g.numNodes() - 1);
  PHYMAP_CHECK(!mapPhyAig(g, lib).success);
  c.num_inputs = 5;
  bool threw = false;
  try {
    lib.addCell(c);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  PHYMAP_CHECK(threw);
}

void testUpstreamPiLoadFeedback() {
  const PhyMapLibrary lib = buildSyntheticNldmLibrary();

  // Weak upstream PI driver (drv_res_kohm = 15 ps/fF) driving a single NAND2 gate
  // into a light 4 fF PO. Without PI load feedback, NAND2_X4 wins Pass 1 (11 + 0.6*4 = 13.4 ps
  // vs NAND2_X1 16 + 2.8*4 = 27.2 ps). With drv_res_kohm = 15 ps/fF, NAND2_X4's extra
  // (3.5 - 1.2) = 2.3 fF input cap costs +34.5 ps upstream (+51.8 ps with side branch!),
  // so PhyMap MUST pick low-Cin NAND2_X1!
  PhyAig g_free;
  const DelaySlewRF pi_arr{0.0f, 0.0f, 20.0f, 20.0f};
  const AigLit a0 = g_free.addPi(0.0f, 0.0f, pi_arr);
  const AigLit b0 = g_free.addPi(0.0f, 2.0f, pi_arr);
  g_free.addPo(litNot(g_free.makeAnd(a0, b0, 1.0f, 1.0f)), 2.0f, 1.0f, 4.0f, true, 10.0f, 10.0f);
  g_free.recomputeFanouts();

  PhyMapOptions opts;
  opts.enable_arrival_balance = false;
  const PhyMapResult r_free = mapPhyAig(g_free, lib, opts);
  PHYMAP_CHECK(r_free.success && r_free.gates.size() == 1);
  PHYMAP_CHECK(lib.cells[r_free.gates[0].cell_idx].name == "NAND2_X4");

  PhyAig g_loaded = g_free;
  for (auto& pi : g_loaded.pis) {
    pi.drv_res_kohm = 15.0f;
    pi.orig_cone_cap_ff = 1.2f;
    pi.ext_cap_ff = 5.0f;
    pi.max_cap_ff = 50.0f;
    pi.has_side_branch = true;
  }
  const PhyMapResult r_loaded = mapPhyAig(g_loaded, lib, opts);
  PHYMAP_CHECK(r_loaded.success && r_loaded.gates.size() == 1);
  PHYMAP_CHECK(lib.cells[r_loaded.gates[0].cell_idx].name == "NAND2_X1");
  // Also verify pre-existing PI cap overload (ext_cap > max_cap) does NOT cause spurious infeasibility.
  g_loaded.pis[0].ext_cap_ff = 60.0f;
  const PhyMapResult r_pre_ovl = mapPhyAig(g_loaded, lib, opts);
  PHYMAP_CHECK(r_pre_ovl.success && r_pre_ovl.gates.size() == 1);
  PHYMAP_CHECK(lib.cells[r_pre_ovl.gates[0].cell_idx].name == "NAND2_X1");
  std::cout << "[PASS] testUpstreamPiLoadFeedback\n";
}

void testLateCofactorAndLowStack() {
  const PhyMapLibrary lib = buildSyntheticNldmLibrary();

  // Build a 5-input deep alternating chain where late signal `d` arrives +120ps later
  // and sits 4 AIG levels deep: f = ((((d & a) | b) & c) | e).
  // Late-input Shannon cofactoring must preserve 100% truth-table equivalence over all 32
  // input assignments AND pull `d` closer to the root, reducing mapped arrival time!
  PhyAig g;
  const DelaySlewRF early{0.0f, 0.0f, 20.0f, 20.0f};
  const DelaySlewRF late{120.0f, 120.0f, 20.0f, 20.0f};
  const AigLit a = g.addPi(0.0f, 0.0f, early);
  const AigLit b = g.addPi(0.0f, 2.0f, early);
  const AigLit c = g.addPi(0.0f, 4.0f, early);
  const AigLit e = g.addPi(0.0f, 6.0f, early);
  const AigLit d = g.addPi(2.0f, 2.0f, late);
  const AigLit da = g.makeAnd(d, a, 2.0f, 1.0f);
  const AigLit dab = g.makeOr(da, b, 3.0f, 2.0f);
  const AigLit dabc = g.makeAnd(dab, c, 4.0f, 3.0f);
  const AigLit root = g.makeOr(dabc, e, 5.0f, 4.0f);
  g.addPo(root, 6.0f, 4.0f, 4.0f, true, 140.0f, 140.0f);
  g.recomputeFanouts();

  const PhyAig cof = restructurePhyAigLateCofactor(g, 20.0f, 0.1f);
  for (uint32_t mask = 0; mask < 32u; ++mask) {
    PHYMAP_CHECK(simAig(cof, mask) == simAig(g, mask));
  }

  PhyMapOptions opts_base;
  opts_base.enable_arrival_balance = true;
  opts_base.enable_late_cofactor = false;
  const PhyMapResult r_base = mapPhyAig(g, lib, opts_base);
  PHYMAP_CHECK(r_base.success);

  PhyMapOptions opts_low;
  opts_low.enable_arrival_balance = true;
  opts_low.enable_late_cofactor = true;
  opts_low.cut_opts.max_k = 3u;
  const PhyMapResult r_low = mapPhyAig(g, lib, opts_low);
  PHYMAP_CHECK(r_low.success);
  for (const auto& gt : r_low.gates) {
    PHYMAP_CHECK(gt.num_inputs <= 3u);
  }
  for (uint32_t mask = 0; mask < 32u; ++mask) {
    PHYMAP_CHECK(simMapped(r_low, lib, mask) == simAig(g, mask));
  }
  PHYMAP_CHECK(r_low.final_worst_arr_ps < r_base.final_worst_arr_ps - 5.0f);
  std::cout << "[PASS] testLateCofactorAndLowStack (base=" << r_base.final_worst_arr_ps
            << "ps, cof+k3=" << r_low.final_worst_arr_ps << "ps)\n";
}

void testRound12LoadCrossoverAndM3v2WireCap() {
  const uint16_t x0 = 0xAAAAu, x1 = 0xCCCCu, x2 = 0xF0F0u;
  // Subtest A & B: Load-conditioned 2-point Pareto + Liberty-crossover PO co-mapping +
  // live 3D CapTable SegmentWireRcFn wire cap discrimination.
  {
    PhyMapLibrary lib;
    lib.addCell(
        makeSyntheticCell("INV_X1", 1, static_cast<uint16_t>(~x0), -1, 0.6f, 1.0f, 12.0f, 2.5f));
    lib.addCell(
        makeSyntheticCell("INV_X16", 1, static_cast<uint16_t>(~x0), -1, 2.4f, 4.5f, 10.0f, 0.40f));
    lib.addCell(makeSyntheticCell("BUF_X16", 1, x0, +1, 2.8f, 4.0f, 16.0f, 0.42f));
    lib.addCell(makeSyntheticCell("NAND2_X1", 2, static_cast<uint16_t>(~(x0 & x1)), -1, 0.8f, 1.2f,
                                  16.0f, 2.8f));
    lib.addCell(makeSyntheticCell("NAND2_X4", 2, static_cast<uint16_t>(~(x0 & x1)), -1, 1.8f, 3.0f,
                                  12.0f, 0.65f));
    lib.addCell(makeSyntheticCell("NOR2_X1", 2, static_cast<uint16_t>(~(x0 | x1)), -1, 0.9f, 1.3f,
                                  18.0f, 3.0f));
    lib.addCell(makeSyntheticCell("NOR2_X16", 2, static_cast<uint16_t>(~(x0 | x1)), -1, 3.2f, 4.0f,
                                  24.0f, 0.45f));
    lib.addCell(makeSyntheticCell("AND2_X4", 2, static_cast<uint16_t>(x0 & x1), +1, 2.0f, 2.5f,
                                  22.0f, 0.60f));
    // AOI21_X6: fast at light/medium load (16 + 2.4*8 = 35 ps) but steep slope at 50 fF (136 ps),
    // crossing over with 2-stage low-slope topologies around ~15 fF (mirroring real Liberty!).
    lib.addCell(makeSyntheticCell("AOI21_X6", 3, static_cast<uint16_t>(~((x0 & x1) | x2)), -1, 2.6f,
                                  3.2f, 16.0f, 2.4f, 120.0f));
    lib.finalize();

    auto makeAoi21Aig = [&](float po_load_ff, float sink_x_um) {
      PhyAig g;
      const DelaySlewRF pi_arr{0.0f, 0.0f, 20.0f, 20.0f};
      const AigLit a = g.addPi(0.0f, 0.0f, pi_arr);
      const AigLit b = g.addPi(0.0f, 1.0f, pi_arr);
      const AigLit c = g.addPi(0.0f, 2.0f, pi_arr);
      const AigLit ab = g.makeAnd(a, b, 1.0f, 0.5f);
      const AigLit aoi = litNot(g.makeOr(ab, c, 2.0f, 1.0f));
      g.addPo(aoi, 2.0f, 1.0f, po_load_ff, true, 40.0f, 40.0f);
      if (sink_x_um > 0.0f) {
        g.pos.back().sinks = {{sink_x_um, 1.0f, po_load_ff, 40.0f, 40.0f}};
      }
      g.recomputeFanouts();
      return g;
    };

    PhyMapOptions opts;
    opts.enable_arrival_balance = false;
    opts.enable_late_cofactor = false;
    opts.wire_cap_ff_per_um = 0.0f;
    opts.wire_res_kohm_per_um = 0.0f;

    // Light load (5 fF): monolithic AOI21_X6 wins!
    const PhyAig g_light = makeAoi21Aig(5.0f, 0.0f);
    const PhyMapResult r_light = mapPhyAig(g_light, lib, opts);
    PHYMAP_CHECK(r_light.success && r_light.gates.size() == 1u);
    PHYMAP_CHECK(lib.cells[r_light.gates[0].cell_idx].name == "AOI21_X6");
    for (uint32_t m = 0; m < 8u; ++m) PHYMAP_CHECK(simMapped(r_light, lib, m) == simAig(g_light, m));

    // Heavy load (50 fF): 2-point Pareto + Liberty-crossover 2-stage wins by >40 ps!
    const PhyAig g_heavy = makeAoi21Aig(50.0f, 0.0f);
    const PhyMapResult r_heavy = mapPhyAig(g_heavy, lib, opts);
    PHYMAP_CHECK(r_heavy.success && r_heavy.gates.size() >= 2u);
    for (uint32_t m = 0; m < 8u; ++m) PHYMAP_CHECK(simMapped(r_heavy, lib, m) == simAig(g_heavy, m));
    // Monolithic AOI21_X6 at 50 fF is >= 145 ps; 2-stage must beat it by > 40 ps!
    PHYMAP_CHECK(r_heavy.final_worst_arr_ps < 105.0f);

    // Live 3D CapTable SegmentWireRcFn test: same 4 fF pin load at 200 um distance.
    // Low wire cap (0.02 fF/um -> 4 fF wire) keeps monolithic AOI21_X6;
    // congested 3D CapTable wire cap (0.25 fF/um -> 50 fF wire) triggers 2-stage load-crossover!
    const PhyAig g_span = makeAoi21Aig(4.0f, 202.0f);
    PhyMapOptions opts_lo = opts;
    opts_lo.segment_wire_rc_fn = [](float x0_u, float y0_u, float x1_u, float y1_u) {
      const float d = std::abs(x1_u - x0_u) + std::abs(y1_u - y0_u);
      return SegmentWireRc{0.02f * d, 0.0002f * d};
    };
    const PhyMapResult r_wlo = mapPhyAig(g_span, lib, opts_lo);
    PHYMAP_CHECK(r_wlo.success && r_wlo.gates.size() == 1u);
    PHYMAP_CHECK(lib.cells[r_wlo.gates[0].cell_idx].name == "AOI21_X6");

    PhyMapOptions opts_hi = opts;
    opts_hi.segment_wire_rc_fn = [](float x0_u, float y0_u, float x1_u, float y1_u) {
      const float d = std::abs(x1_u - x0_u) + std::abs(y1_u - y0_u);
      return SegmentWireRc{0.25f * d, 0.0002f * d};
    };
    const PhyMapResult r_whi = mapPhyAig(g_span, lib, opts_hi);
    PHYMAP_CHECK(r_whi.success && r_whi.gates.size() >= 2u);
    PHYMAP_CHECK(r_whi.final_worst_arr_ps < 115.0f);
    for (uint32_t m = 0; m < 8u; ++m) PHYMAP_CHECK(simMapped(r_whi, lib, m) == simAig(g_span, m));
    std::cout << "[PASS] testRound12LoadCrossoverAndM3v2WireCap PartA/B (5fF="
              << r_light.final_worst_arr_ps << "ps/1g, 50fF=" << r_heavy.final_worst_arr_ps
              << "ps/" << r_heavy.gates.size() << "g, M3v2_hi=" << r_whi.final_worst_arr_ps
              << "ps/" << r_whi.gates.size() << "g)\n";
  }

  // Subtest C: Internal-pivot reconvergent carry multi-output cofactoring:
  // 6-PI cone (beyond K=4 cut collapse!) where late internal AND pivot `x = a & b`
  // reconverges deeply into PO0 while ALSO feeding observable side output PO1.
  // Cofactoring must pull `x` to the root of PO0, speed up PO0 by >10 ps, and remain
  // 100% bit-exact across all 64 input vectors on BOTH PO0 and PO1!
  {
    const PhyMapLibrary lib = buildSyntheticNldmLibrary();
    PhyAig g;
    const DelaySlewRF early{0.0f, 0.0f, 20.0f, 20.0f};
    const DelaySlewRF late{120.0f, 120.0f, 20.0f, 20.0f};
    const AigLit a = g.addPi(0.0f, 0.0f, late);
    const AigLit b = g.addPi(0.0f, 1.0f, late);
    const AigLit c = g.addPi(0.0f, 2.0f, early);
    const AigLit d = g.addPi(0.0f, 3.0f, early);
    const AigLit e = g.addPi(0.0f, 4.0f, early);
    const AigLit f = g.addPi(0.0f, 5.0f, early);

    // Reconvergent late internal pivot x = a & b (fanout >= 2, buried 4 levels deep in 6-PI PO0):
    const AigLit x = g.makeAnd(a, b, 1.0f, 0.5f);
    const AigLit u1 = g.makeOr(g.makeAnd(x, c, 2.0f, 1.0f), d, 2.5f, 1.5f);
    const AigLit u2 = g.makeOr(g.makeAnd(u1, e, 3.0f, 2.0f), f, 3.5f, 2.5f);
    const AigLit u3 = g.makeAnd(u2, g.makeOr(c, f, 2.0f, 3.5f), 4.5f, 3.0f);
    const AigLit po0 = g.makeOr(u3, g.makeAnd(litNot(x), g.makeAnd(d, e, 2.0f, 4.0f), 4.0f, 4.0f),
                                5.5f, 3.5f);
    const AigLit po1 = g.makeXor(x, e, 3.0f, 4.5f);
    g.addPo(po0, 6.0f, 3.5f, 4.0f, true, 160.0f, 160.0f);
    g.addPo(po1, 6.0f, 4.5f, 4.0f, false, 300.0f, 300.0f);
    g.recomputeFanouts();

    const PhyAig cof = restructurePhyAigLateCofactor(g, 20.0f, 0.1f);
    for (uint32_t m = 0; m < 64u; ++m) {
      PHYMAP_CHECK(simAig(cof, m) == simAig(g, m));
    }

    PhyMapOptions opts_base;
    opts_base.enable_arrival_balance = true;
    opts_base.enable_late_cofactor = false;
    const PhyMapResult r_base = mapPhyAig(g, lib, opts_base);
    PHYMAP_CHECK(r_base.success);

    PhyMapOptions opts_cof = opts_base;
    opts_cof.enable_late_cofactor = true;
    const PhyMapResult r_cof = mapPhyAig(g, lib, opts_cof);
    PHYMAP_CHECK(r_cof.success);
    for (uint32_t m = 0; m < 64u; ++m) {
      PHYMAP_CHECK(simMapped(r_cof, lib, m) == simAig(g, m));
    }
    PHYMAP_CHECK(r_cof.final_worst_arr_ps < r_base.final_worst_arr_ps - 10.0f);
    std::cout << "[PASS] testRound12LoadCrossoverAndM3v2WireCap PartC (internal-pivot base="
              << r_base.final_worst_arr_ps << "ps -> cof=" << r_cof.final_worst_arr_ps << "ps)\n";
  }
}

}  // namespace

int main() {
  testNp4Exhaustive();
  testMultiOutputBitExact();
  testPhysicalNldmDiscrimination();
  testArrivalAwareBalancing();
  testTimingBudgetAndElectricalLimits();
  testReceiverBudgets();
  testPass1LoadRepair();
  testSharedOppositePhases();
  testSinkLoadsAndHelpers();
  testConditionalArcsAndBinding();
  testUpstreamPiLoadFeedback();
  testLateCofactorAndLowStack();
  testRound12LoadCrossoverAndM3v2WireCap();
  std::cout << "ALL PHYMAP-NLDM UNIT TESTS PASSED!\n";
  return 0;
}
