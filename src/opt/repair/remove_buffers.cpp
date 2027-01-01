// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/remove_buffers.hpp"

#include <vector>

#include "ecc_placeopt/opt/repair/clock_protection.hpp"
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
    if (!detail::canSafelyRemoveRepeater(dv, tv, iid, /*require_buffer=*/true,
                                          /*require_inverter=*/false, opts.skip_clock_nets,
                                          opts.respect_dont_touch, opts.skip_io_connected)) {
      // Preserve cleanup statistics without rescanning successful candidates.
      if (dv.isInstFixed(iid) ||
          (opts.respect_dont_touch && (dv.isInstDontTouch(iid) || dv.isInstProtected(iid)))) {
        ++res.skipped_protected;
      } else if (opts.skip_clock_nets && detail::isProtectedClockComb(dv, tv, iid)) {
        ++res.skipped_clock;
      } else {
        bool touches_dont_touch = false, touches_io = false;
        for (auto pin : dv.instPins(iid)) {
          if (!dv.isPinAlive(pin)) continue;
          const auto net = dv.pinNet(pin);
          if (!dv.isNetAlive(net)) continue;
          if (opts.respect_dont_touch && dv.isDontTouchNet(net)) touches_dont_touch = true;
          if (opts.skip_io_connected && detail::hasIoPort(dv, dv.netPins(net))) touches_io = true;
        }
        if (touches_dont_touch) ++res.skipped_protected;
        else if (touches_io) ++res.skipped_io;
      }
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
      return allowed(iid) && dv.isInstAlive(iid) && dv.instName(iid).starts_with("abc_") &&
             detail::canSafelyRemoveRepeater(dv, tv, iid, /*require_buffer=*/false,
                                             /*require_inverter=*/true, opts.skip_clock_nets,
                                             opts.respect_dont_touch, opts.skip_io_connected,
                                             nullptr, &out_in_net, &out_out_net);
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

      if (detail::hasIoPort(dv, dv.netPins(in1)) && detail::hasIoPort(dv, dv.netPins(out2))) {
        continue;
      }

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
