// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/remove_buffers.hpp"

#include <string_view>
#include <vector>

#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {

RemoveBuffersResult removeRedundantBuffers(ieco::EcoSession& session,
                                           legalizer::IncrementalAbacus* abacus,
                                           const RemoveBuffersOptions& opts) {
  RemoveBuffersResult res;
  auto& dv = session.design();
  auto& tv = session.timing();
  if (!dv.isAttached() || !tv.isAttached()) return res;
  if (opts.allowed_insts && opts.allowed_insts->empty()) return res;
  auto allowed = [&](ieco::InstId id) {
    return !opts.allowed_insts || opts.allowed_insts->count(id) != 0;
  };

  // Snapshot alive instance IDs first so removals do not disturb iteration
  const uint32_t ni = dv.numInstSlots();
  std::vector<ieco::InstId> candidates;
  candidates.reserve(opts.allowed_insts ? opts.allowed_insts->size() : dv.aliveInstCount());
  for (ieco::InstId iid = 0; iid < ni; ++iid) {
    if (!allowed(iid) || !dv.isInstAlive(iid)) continue;
    const ieco::MasterId mid = dv.instMaster(iid);
    if (!tv.isMasterBuffer(mid)) continue;
    candidates.push_back(iid);
  }

  for (ieco::InstId iid : candidates) {
    if (opts.max_removals > 0 && res.removed_count >= opts.max_removals) break;
    if (!dv.isInstAlive(iid)) continue;
    if (dv.isInstFixed(iid) ||
        (opts.respect_dont_touch && (dv.isInstDontTouch(iid) || dv.isInstProtected(iid)))) {
      ++res.skipped_protected;
      continue;
    }

    bool touches_clock = false;
    bool touches_dont_touch_net = false;
    bool touches_io = false;
    for (ieco::PinId p : dv.instPins(iid)) {
      if (!dv.isPinAlive(p)) continue;
      const ieco::NetId nid = dv.pinNet(p);
      if (nid == ieco::kInvalidId || !dv.isNetAlive(nid)) continue;
      if (dv.isClockNet(nid) || tv.isClockNet(nid) || tv.isClockPin(p)) touches_clock = true;
      if (opts.respect_dont_touch && dv.isDontTouchNet(nid)) touches_dont_touch_net = true;
      for (ieco::PinId np : dv.netPins(nid)) {
        if (dv.isPinAlive(np) && dv.pinIsIoPort(np)) touches_io = true;
      }
    }
    if (opts.skip_clock_nets && touches_clock) {
      ++res.skipped_clock;
      continue;
    }
    if (touches_dont_touch_net) {
      ++res.skipped_protected;
      continue;
    }
    if (opts.skip_io_connected && touches_io) {
      ++res.skipped_io;
      continue;
    }

    if (dv.removeBuffer(iid)) {
      if (abacus && abacus->active()) {
        abacus->removeCell(iid);
      }
      ++res.removed_count;
    }
  }

  // Optionally strip back-to-back single-fanout `abc_*` INV -> INV pairs inserted by
  // ABC `buffer -c` on barycenter coordinates (leaves spatial `midhfn_*` INV trees untouched!).
  if (opts.remove_abc_inv_pairs) {
    auto instSafeForInvPair = [&](ieco::InstId iid, ieco::NetId& out_in_net,
                                  ieco::NetId& out_out_net) -> bool {
      out_in_net = ieco::kInvalidId;
      out_out_net = ieco::kInvalidId;
      if (!allowed(iid) || !dv.isInstAlive(iid) || dv.isInstFixed(iid)) return false;
      if (opts.respect_dont_touch && (dv.isInstDontTouch(iid) || dv.isInstProtected(iid))) {
        return false;
      }
      if (!tv.isMasterInverter(dv.instMaster(iid))) return false;
      const std::string_view nm = dv.instName(iid);
      if (nm.rfind("abc_", 0) != 0) return false;
      int in_cnt = 0, out_cnt = 0;
      for (ieco::PinId p : dv.instPins(iid)) {
        if (!dv.isPinAlive(p)) continue;
        const ieco::NetId nid = dv.pinNet(p);
        if (nid == ieco::kInvalidId || !dv.isNetAlive(nid)) return false;
        if (opts.skip_clock_nets && (dv.isClockNet(nid) || tv.isClockNet(nid) || tv.isClockPin(p))) {
          return false;
        }
        if (opts.respect_dont_touch && dv.isDontTouchNet(nid)) return false;
        if (opts.skip_io_connected) {
          for (ieco::PinId np : dv.netPins(nid)) {
            if (dv.isPinAlive(np) && dv.pinIsIoPort(np)) return false;
          }
        }
        if (dv.pinDir(p) == ieco::PinDir::kInput) {
          out_in_net = nid;
          ++in_cnt;
        } else if (dv.pinDir(p) == ieco::PinDir::kOutput) {
          out_out_net = nid;
          ++out_cnt;
        }
      }
      return in_cnt == 1 && out_cnt == 1 && out_in_net != out_out_net;
    };

    const uint32_t cur_ni = dv.numInstSlots();
    for (ieco::InstId inv1 = 0; inv1 < cur_ni; ++inv1) {
      if (opts.max_removals > 0 && res.removed_count >= opts.max_removals) break;
      ieco::NetId in1 = ieco::kInvalidId, mid_net = ieco::kInvalidId;
      if (!instSafeForInvPair(inv1, in1, mid_net)) continue;
      // Only collapse when mid_net drives EXCLUSIVELY a single `abc_*` inverter inv2!
      const auto mid_pins = dv.netPins(mid_net);
      ieco::InstId inv2 = ieco::kInvalidId;
      uint32_t load_cnt = 0;
      for (ieco::PinId mp : mid_pins) {
        if (!dv.isPinAlive(mp)) continue;
        if (dv.pinIsIoPort(mp)) {
          load_cnt = 999u;
          break;
        }
        const ieco::InstId mi = dv.pinInst(mp);
        if (mi == inv1 && dv.pinDir(mp) == ieco::PinDir::kOutput) continue;
        ++load_cnt;
        inv2 = mi;
      }
      if (load_cnt != 1u || inv2 == ieco::kInvalidId || inv2 == inv1) continue;
      ieco::NetId in2 = ieco::kInvalidId, out2 = ieco::kInvalidId;
      if (!instSafeForInvPair(inv2, in2, out2) || in2 != mid_net || out2 == in1) continue;

      ieco::EcoTransaction pair_tx(dv);
      if (dv.removeBuffer(inv2) && dv.removeBuffer(inv1)) {
        pair_tx.commit();
        if (abacus && abacus->active()) {
          abacus->removeCell(inv2);
          abacus->removeCell(inv1);
        }
        ++res.removed_inv_pairs;
        res.removed_count += 2u;
      } else {
        pair_tx.rollback();
      }
    }
  }

  if (res.removed_count > 0) {
    if (abacus && abacus->active()) abacus->applyPendingToDb();
    tv.updateIncremental();
  }
  return res;
}

}  // namespace ecc_placeopt::opt
