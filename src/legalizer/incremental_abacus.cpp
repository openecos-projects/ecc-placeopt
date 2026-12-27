// SPDX-License-Identifier: MIT
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_set>

namespace ecc_placeopt::legalizer {

namespace {

constexpr double kInfCost = std::numeric_limits<double>::infinity();

int clampSiteX(double q_over_e, int sx_min, int sx_max, int sw) {
  const long long raw = std::llround(q_over_e);
  const long long lo = static_cast<long long>(sx_min);
  const long long hi = static_cast<long long>(sx_max - sw);
  return static_cast<int>(std::clamp(raw, lo, std::max(lo, hi)));
}

}  // namespace

bool IncrementalAbacus::init(ieco::DesignView& design,
                             std::span<const ieco::InstId> protected_instances,
                             unsigned right_pad_sites) {
  active_ = false;
  design_ = nullptr;
  site_name_.clear();
  right_pad_sites_ = 0;
  subrows_.clear();
  row_to_subrows_.clear();
  cells_.clear();
  inst_to_id_.clear();
  tx_stack_.clear();
  pending_cells_.clear();
  overflow_failed_ = false;
  locked_movable_area_dbu2_ = 0;
  tracked_movable_area_dbu2_ = 0;
  base_legal_ = false;
  base_illegal_known_ = false;
  base_illegal_seq_ = 0;
  mutation_seq_ = 1;
  verified_seq_ = 0;
  full_verify_count_ = 0;
  total_moved_cells_ = 0;
  max_disp_dbu_ = 0.0;

  if (!design.isAttached() || design.hasRegions()) {
    return false;
  }

  const auto& rows = design.rows();
  if (rows.empty()) {
    return false;
  }

  const int site_w = rows[0].site_w;
  const int site_h = rows[0].site_h;
  const std::string primary_site = rows[0].site_name;
  if (site_w <= 0 || site_h <= 0) {
    return false;
  }

  int base_x = rows[0].origin_x;
  int base_y = rows[0].origin_y;
  int max_y = base_y;
  for (const auto& row : rows) {
    if (row.site_w != site_w || row.site_h != site_h || !row.horizontal ||
        row.site_count <= 0 ||
        (row.site_count > 1 && row.step_x > 0 && row.step_x != site_w) ||
        ieco::isRightAngleOrient(row.orient)) {
      return false;
    }
    base_x = std::min(base_x, row.origin_x);
    base_y = std::min(base_y, row.origin_y);
    max_y = std::max(max_y, row.origin_y);
  }

  long long max_right_ll = 0;
  std::map<int, ieco::Orient> orient_of_y;
  for (const auto& row : rows) {
    const long long ox = row.origin_x;
    const long long oy = row.origin_y;
    const long long right = ox + static_cast<long long>(row.site_count) * site_w;
    if (right > INT_MAX || oy + site_h > INT_MAX ||
        (ox - base_x) % site_w != 0 || (oy - base_y) % site_h != 0) {
      return false;
    }
    max_right_ll = std::max(max_right_ll, right - base_x);
    const auto [it, ins] = orient_of_y.emplace(row.origin_y, row.orient);
    if (!ins && it->second != row.orient) {
      return false;
    }
  }

  const long long height =
      static_cast<long long>(max_y) - static_cast<long long>(base_y) + site_h;
  if (max_right_ll <= 0 || max_right_ll > INT_MAX || height <= 0 || height > INT_MAX) {
    return false;
  }

  const int num_rows = static_cast<int>(height / site_h);
  const int max_sites = static_cast<int>(max_right_ll / site_w);
  const int core_xh = base_x + max_sites * site_w;
  const int core_yh = base_y + num_rows * site_h;

  const std::unordered_set<ieco::InstId> protected_set(protected_instances.begin(),
                                                       protected_instances.end());

  using SInterval = std::pair<int, int>;
  std::vector<std::vector<SInterval>> row_segs(num_rows);
  for (const auto& row : rows) {
    const int rid = (row.origin_y - base_y) / site_h;
    const int sx0 = (row.origin_x - base_x) / site_w;
    const int sx1 = sx0 + row.site_count;
    row_segs[rid].emplace_back(sx0, sx1);
  }

  std::vector<std::vector<SInterval>> row_obs(num_rows);
  auto addObstacle = [&](int x_min, int y_min, int x_max, int y_max) {
    const int y0 = std::max(y_min, base_y);
    const int y1 = std::min(y_max, core_yh);
    if (y1 <= y0) return;
    const int x0 = std::max(x_min, base_x);
    const int x1 = std::min(x_max, core_xh);
    if (x1 <= x0) return;
    const int rid_lo = std::clamp((y0 - base_y) / site_h, 0, num_rows - 1);
    const int rid_hi = std::clamp((y1 - base_y - 1) / site_h, 0, num_rows - 1);
    const int sx0 = std::max(0, static_cast<int>(std::floor(double(x0 - base_x) / site_w)));
    const int sx1 =
        std::min(max_sites, static_cast<int>(std::ceil(double(x1 - base_x) / site_w)));
    if (sx1 <= sx0) return;
    for (int r = rid_lo; r <= rid_hi; ++r) {
      row_obs[r].emplace_back(sx0, sx1);
    }
  };

  // Placement blockages are subtracted directly as row obstacles.
  for (const auto& blk : design.placementBlockages()) {
    if (blk.valid()) {
      addObstacle(blk.xl, blk.yl, blk.xh, blk.yh);
    }
  }

  std::vector<ieco::InstId> movable_insts;
  movable_insts.reserve(design.aliveInstCount());
  const uint32_t nslots = design.numInstSlots();
  for (ieco::InstId iid = 0; iid < nslots; ++iid) {
    if (!design.isInstAlive(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    const bool is_phys_only = design.isMasterFiller(mid) || design.isMasterEndcap(mid) ||
                              design.isMasterWelltap(mid);
    const bool is_locked = design.isInstFixed(iid) || design.isInstDontTouch(iid) ||
                           design.isMasterBlock(mid) || design.isMasterPad(mid) ||
                           protected_set.contains(iid) || is_phys_only;
    if (is_locked) {
      if (!design.isInstFixed(iid) && design.isMasterCore(mid) && !is_phys_only) {
        locked_movable_area_dbu2_ += static_cast<int64_t>(design.masterSize(mid).area());
      }
      if (design.isInstPlaced(iid)) {
        const auto bb = design.instBBox(iid);
        const auto halo = design.instHalo(iid);
        addObstacle(bb.xl - halo.left, bb.yl - halo.bottom, bb.xh + halo.right,
                    bb.yh + halo.top);
      }
      continue;
    }
    const auto sz = design.masterSize(mid);
    if (!design.isMasterCore(mid) || sz.h != site_h || sz.w <= 0 || sz.w % site_w != 0) {
      return false;
    }
    const auto msite = design.masterSiteName(mid);
    if (!primary_site.empty() && !msite.empty() && msite != primary_site) {
      return false;
    }
    movable_insts.push_back(iid);
  }

  // Build free subrows = merged row segments minus merged obstacles.
  row_to_subrows_.assign(num_rows, {});
  for (int r = 0; r < num_rows; ++r) {
    auto& segs = row_segs[r];
    if (segs.empty()) continue;
    const int y_dbu = base_y + r * site_h;
    const auto oit = orient_of_y.find(y_dbu);
    if (oit == orient_of_y.end()) continue;
    std::sort(segs.begin(), segs.end());
    std::vector<SInterval> merged_segs;
    for (const auto& iv : segs) {
      if (merged_segs.empty() || iv.first > merged_segs.back().second) {
        merged_segs.push_back(iv);
      } else {
        merged_segs.back().second = std::max(merged_segs.back().second, iv.second);
      }
    }
    auto& obs = row_obs[r];
    std::sort(obs.begin(), obs.end());
    std::vector<SInterval> merged_obs;
    for (const auto& iv : obs) {
      if (merged_obs.empty() || iv.first > merged_obs.back().second) {
        merged_obs.push_back(iv);
      } else {
        merged_obs.back().second = std::max(merged_obs.back().second, iv.second);
      }
    }

    for (const auto& seg : merged_segs) {
      int cur = seg.first;
      for (const auto& ob : merged_obs) {
        if (ob.second <= cur) continue;
        if (ob.first >= seg.second) break;
        if (ob.first > cur) {
          Subrow sr;
          sr.id = static_cast<int>(subrows_.size());
          sr.row_idx = r;
          sr.y_dbu = y_dbu;
          sr.orient = oit->second;
          sr.sx_min = cur;
          sr.sx_max = ob.first;
          row_to_subrows_[r].push_back(sr.id);
          subrows_.push_back(std::move(sr));
        }
        cur = std::max(cur, ob.second);
      }
      if (cur < seg.second) {
        Subrow sr;
        sr.id = static_cast<int>(subrows_.size());
        sr.row_idx = r;
        sr.y_dbu = y_dbu;
        sr.orient = oit->second;
        sr.sx_min = cur;
        sr.sx_max = seg.second;
        row_to_subrows_[r].push_back(sr.id);
        subrows_.push_back(std::move(sr));
      }
    }
  }
  if (subrows_.empty()) {
    return false;
  }

  design_ = &design;
  site_name_ = primary_site;
  site_w_ = site_w;
  site_h_ = site_h;
  base_x_ = base_x;
  base_y_ = base_y;
  num_rows_ = num_rows;
  max_sites_ = max_sites;

  long long total_subrow_cap = 0;
  for (const auto& sr : subrows_) {
    total_subrow_cap += std::max(0, sr.sx_max - sr.sx_min);
  }
  long long total_raw_sw = 0;
  for (ieco::InstId iid : movable_insts) {
    total_raw_sw += design.masterSize(design.instMaster(iid)).w / site_w_;
  }
  int max_try_pad = static_cast<int>(right_pad_sites);
  const long long padded_cap_budget = (total_subrow_cap * 9LL) / 10LL;
  while (max_try_pad > 0 &&
         total_raw_sw + static_cast<long long>(movable_insts.size()) * max_try_pad >
             padded_cap_budget) {
    --max_try_pad;
  }

  for (int eff_pad = max_try_pad; eff_pad >= 0; --eff_pad) {
    right_pad_sites_ = eff_pad;
    cells_.clear();
    inst_to_id_.clear();
    pending_cells_.clear();
    tx_stack_.clear();
    overflow_failed_ = false;
    tracked_movable_area_dbu2_ = 0;
    base_legal_ = false;
    base_illegal_known_ = false;
    base_illegal_seq_ = 0;
    mutation_seq_ = 1;
    verified_seq_ = 0;
    total_moved_cells_ = 0;
    max_disp_dbu_ = 0.0;
    for (auto& sr : subrows_) {
      sr.cells.clear();
      sr.clusters.clear();
      sr.used_sites = 0;
    }

    cells_.reserve(movable_insts.size() + 256);
    inst_to_id_.reserve(movable_insts.size() * 2 + 512);
    std::vector<int> needs_reinsert;

    for (ieco::InstId iid : movable_insts) {
      const auto loc = design.instLocation(iid);
      const int sw = design.masterSize(design.instMaster(iid)).w / site_w_ + right_pad_sites_;
      const int tsx = static_cast<int>(std::llround(double(loc.x - base_x_) / double(site_w_)));
      const int trow = std::clamp(
          static_cast<int>(std::llround(double(loc.y - base_y_) / double(site_h_))),
          0, num_rows_ - 1);

      const int cid = static_cast<int>(cells_.size());
      CellRec rec;
      rec.inst = iid;
      rec.target_sx = tsx;
      rec.target_row = trow;
      rec.sw = sw;
      rec.cur_subrow = -1;
      rec.cur_sx = tsx;
      rec.alive = true;
      cells_.push_back(rec);
      inst_to_id_.emplace(iid, cid);
      tracked_movable_area_dbu2_ +=
          static_cast<int64_t>(sw - right_pad_sites_) * static_cast<int64_t>(site_w_) *
          static_cast<int64_t>(site_h_);

      const bool exact_y = (loc.y == base_y_ + trow * site_h_);
      const bool exact_x = ((loc.x - base_x_) % site_w_ == 0);
      int matched_sr = -1;
      if (exact_y && exact_x && design.isInstPlaced(iid)) {
        for (int sr_id : row_to_subrows_[trow]) {
          const auto& sr = subrows_[sr_id];
          if (tsx >= sr.sx_min && tsx + sw <= sr.sx_max) {
            matched_sr = sr_id;
            break;
          }
        }
      }
      if (matched_sr >= 0 &&
          subrows_[matched_sr].used_sites + sw <=
              subrows_[matched_sr].sx_max - subrows_[matched_sr].sx_min) {
        auto& sr = subrows_[matched_sr];
        sr.cells.push_back(cid);
        sr.used_sites += sw;
        cells_[cid].cur_subrow = matched_sr;
        cells_[cid].cur_sx = tsx;
      } else {
        needs_reinsert.push_back(cid);
      }
    }

    for (int sr_id = 0; sr_id < static_cast<int>(subrows_.size()); ++sr_id) {
      auto& sr = subrows_[sr_id];
      if (sr.cells.empty()) continue;
      std::sort(sr.cells.begin(), sr.cells.end(), [&](int a, int b) {
        if (cells_[a].cur_sx != cells_[b].cur_sx) return cells_[a].cur_sx < cells_[b].cur_sx;
        return a < b;
      });
      bool has_overlap = false;
      int prev_end = sr.sx_min;
      for (int cid : sr.cells) {
        if (cells_[cid].cur_sx < prev_end || cells_[cid].cur_sx + cells_[cid].sw > sr.sx_max) {
          has_overlap = true;
          break;
        }
        prev_end = cells_[cid].cur_sx + cells_[cid].sw;
      }
      if (!has_overlap) {
        sr.clusters.reserve(sr.cells.size());
        for (int i = 0; i < static_cast<int>(sr.cells.size()); ++i) {
          const int cid = sr.cells[i];
          const auto& c = cells_[cid];
          if (!sr.clusters.empty() &&
              sr.clusters.back().sx + sr.clusters.back().sw == c.cur_sx) {
            auto& cl = sr.clusters.back();
            cl.q += double(c.target_sx - cl.sw);
            cl.e += 1.0;
            cl.sw += c.sw;
            cl.end_idx = i + 1;
          } else {
            Cluster cl;
            cl.sx = c.cur_sx;
            cl.sw = c.sw;
            cl.e = 1.0;
            cl.q = double(c.target_sx);
            cl.begin_idx = i;
            cl.end_idx = i + 1;
            sr.clusters.push_back(cl);
          }
          // Check orient/status mismatch -> mark pending so applyPendingToDb legalizes it!
          if (design.instOrient(c.inst) != sr.orient || !design.isInstPlaced(c.inst)) {
            pending_cells_.push_back(cid);
          }
        }
      } else {
        collapseSubrowCells(sr_id, /*record_pending=*/true);
      }
    }

    bool reinsert_ok = true;
    for (int cid : needs_reinsert) {
      const int best_sr = selectBestSubrow(cid, /*prefer_sparse=*/false);
      if (best_sr < 0) {
        reinsert_ok = false;
        break;
      }
      placeCellInSubrow(cid, best_sr, /*is_trial=*/false, /*prefer_sparse=*/false);
    }

    if (reinsert_ok) {
      active_ = true;
      if (verifyLegal()) {
        return true;
      }
      active_ = false;
    }
  }
  return false;
}

void IncrementalAbacus::touchSubrow(int sr_id) {
  if (tx_stack_.empty() || sr_id < 0 || sr_id >= static_cast<int>(subrows_.size())) return;
  tx_stack_.back().saved_subrows.try_emplace(sr_id, subrows_[sr_id]);
}

void IncrementalAbacus::touchCell(int cid) {
  if (tx_stack_.empty() || cid < 0 || cid >= static_cast<int>(cells_.size())) return;
  auto& frame = tx_stack_.back();
  if (static_cast<size_t>(cid) < frame.orig_num_cells) {
    frame.saved_cells.try_emplace(cid, cells_[cid]);
  }
}

void IncrementalAbacus::touchInstMap(ieco::InstId inst) {
  if (tx_stack_.empty() || inst == ieco::kInvalidId) return;
  const auto it = inst_to_id_.find(inst);
  const int old_id = (it == inst_to_id_.end()) ? -1 : it->second;
  tx_stack_.back().saved_inst_map.emplace_back(inst, old_id);
}

void IncrementalAbacus::beginTx() {
  if (tx_stack_.empty() && active_ && !overflow_failed_ && !base_legal_ &&
      !(base_illegal_known_ && base_illegal_seq_ == mutation_seq_)) {
    (void)verifyLegal();
  }
  TxFrame frame;
  frame.orig_num_cells = cells_.size();
  frame.saved_overflow_failed = overflow_failed_;
  frame.saved_pending_cells = pending_cells_;
  frame.saved_tracked_movable_area_dbu2 = tracked_movable_area_dbu2_;
  frame.saved_base_legal = base_legal_;
  frame.saved_mutation_seq = mutation_seq_;
  frame.saved_verified_seq = verified_seq_;
  tx_stack_.push_back(std::move(frame));
}

void IncrementalAbacus::commitTx() {
  if (tx_stack_.empty()) return;
  if (tx_stack_.size() == 1u) {
    const uint64_t saved_mutation_seq = tx_stack_.back().saved_mutation_seq;
    tx_stack_.pop_back();
    base_legal_ = (active_ && !overflow_failed_ && mutation_seq_ == verified_seq_);
    if (base_legal_ || mutation_seq_ != saved_mutation_seq) {
      base_illegal_known_ = false;
    }
    return;
  }
  TxFrame child = std::move(tx_stack_.back());
  tx_stack_.pop_back();
  TxFrame& parent = tx_stack_.back();
  for (auto& [sr_id, sr] : child.saved_subrows) {
    parent.saved_subrows.try_emplace(sr_id, std::move(sr));
  }
  for (auto& [cid, rec] : child.saved_cells) {
    if (static_cast<size_t>(cid) < parent.orig_num_cells) {
      parent.saved_cells.try_emplace(cid, rec);
    }
  }
  for (const auto& entry : child.saved_inst_map) {
    parent.saved_inst_map.push_back(entry);
  }
}

void IncrementalAbacus::rollbackTx() {
  if (tx_stack_.empty()) return;
  TxFrame frame = std::move(tx_stack_.back());
  tx_stack_.pop_back();
  for (auto& [sr_id, sr] : frame.saved_subrows) {
    subrows_[sr_id] = std::move(sr);
  }
  cells_.resize(frame.orig_num_cells);
  for (const auto& [cid, rec] : frame.saved_cells) {
    if (static_cast<size_t>(cid) < cells_.size()) {
      cells_[cid] = rec;
    }
  }
  for (auto it = frame.saved_inst_map.rbegin(); it != frame.saved_inst_map.rend(); ++it) {
    if (it->second < 0) {
      inst_to_id_.erase(it->first);
    } else {
      inst_to_id_[it->first] = it->second;
    }
  }
  overflow_failed_ = frame.saved_overflow_failed;
  pending_cells_ = std::move(frame.saved_pending_cells);
  tracked_movable_area_dbu2_ = frame.saved_tracked_movable_area_dbu2;
  base_legal_ = frame.saved_base_legal;
  mutation_seq_ = frame.saved_mutation_seq;
  verified_seq_ = frame.saved_verified_seq;
  if (tx_stack_.empty() && base_legal_) {
    base_illegal_known_ = false;
  }
}

void IncrementalAbacus::collapseSubrowCells(int sr_id, bool record_pending) {
  auto& sr = subrows_[sr_id];
  sr.clusters.clear();
  if (sr.cells.empty()) return;
  sr.clusters.reserve(sr.cells.size());
  for (int i = 0; i < static_cast<int>(sr.cells.size()); ++i) {
    const int cid = sr.cells[i];
    const auto& c = cells_[cid];
    const int ideal_sx = clampSiteX(double(c.target_sx), sr.sx_min, sr.sx_max, c.sw);
    if (sr.clusters.empty() || sr.clusters.back().sx + sr.clusters.back().sw <= ideal_sx) {
      Cluster cl;
      cl.sx = ideal_sx;
      cl.sw = c.sw;
      cl.e = 1.0;
      cl.q = double(c.target_sx);
      cl.begin_idx = i;
      cl.end_idx = i + 1;
      sr.clusters.push_back(cl);
    } else {
      auto& cl = sr.clusters.back();
      cl.q += double(c.target_sx - cl.sw);
      cl.e += 1.0;
      cl.sw += c.sw;
      cl.end_idx = i + 1;
      cl.sx = clampSiteX(cl.q / cl.e, sr.sx_min, sr.sx_max, cl.sw);
      while (sr.clusters.size() >= 2u) {
        auto& prev = sr.clusters[sr.clusters.size() - 2u];
        auto& curr = sr.clusters.back();
        if (prev.sx + prev.sw <= curr.sx) break;
        prev.q += curr.q - curr.e * double(prev.sw);
        prev.e += curr.e;
        prev.sw += curr.sw;
        prev.end_idx = curr.end_idx;
        prev.sx = clampSiteX(prev.q / prev.e, sr.sx_min, sr.sx_max, prev.sw);
        sr.clusters.pop_back();
      }
    }
  }
  for (const auto& cl : sr.clusters) {
    int x = cl.sx;
    for (int i = cl.begin_idx; i < cl.end_idx; ++i) {
      const int cid = sr.cells[i];
      if (cells_[cid].cur_sx != x || cells_[cid].cur_subrow != sr_id ||
          (design_ && design_->instOrient(cells_[cid].inst) != sr.orient)) {
        touchCell(cid);
        cells_[cid].cur_sx = x;
        cells_[cid].cur_subrow = sr_id;
        if (record_pending) pending_cells_.push_back(cid);
      }
      x += cells_[cid].sw;
    }
  }
}

void IncrementalAbacus::detachCellFromSubrow(int cid) {
  const int sr_id = cells_[cid].cur_subrow;
  if (sr_id < 0) return;
  noteMutation();
  touchSubrow(sr_id);
  touchCell(cid);
  auto& sr = subrows_[sr_id];
  const auto it = std::find(sr.cells.begin(), sr.cells.end(), cid);
  if (it != sr.cells.end()) {
    const int pos = static_cast<int>(it - sr.cells.begin());
    sr.cells.erase(it);
    sr.used_sites -= cells_[cid].sw;
    int cl_idx = -1;
    for (int k = 0; k < static_cast<int>(sr.clusters.size()); ++k) {
      if (pos >= sr.clusters[k].begin_idx && pos < sr.clusters[k].end_idx) {
        cl_idx = k;
        break;
      }
    }
    if (cl_idx >= 0) {
      const int b = sr.clusters[cl_idx].begin_idx;
      const int e = sr.clusters[cl_idx].end_idx - 1;
      for (int k = cl_idx + 1; k < static_cast<int>(sr.clusters.size()); ++k) {
        --sr.clusters[k].begin_idx;
        --sr.clusters[k].end_idx;
      }
      sr.clusters.erase(sr.clusters.begin() + cl_idx);
      std::vector<Cluster> repl;
      for (int i = b; i < e; ++i) {
        const int oid = sr.cells[i];
        const auto& oc = cells_[oid];
        if (!repl.empty() && repl.back().sx + repl.back().sw == oc.cur_sx) {
          auto& cl = repl.back();
          cl.q += double(oc.target_sx - cl.sw);
          cl.e += 1.0;
          cl.sw += oc.sw;
          cl.end_idx = i + 1;
        } else {
          Cluster cl;
          cl.sx = oc.cur_sx;
          cl.sw = oc.sw;
          cl.e = 1.0;
          cl.q = double(oc.target_sx);
          cl.begin_idx = i;
          cl.end_idx = i + 1;
          repl.push_back(cl);
        }
      }
      sr.clusters.insert(sr.clusters.begin() + cl_idx, repl.begin(), repl.end());
    }
  }
  cells_[cid].cur_subrow = -1;
}

double IncrementalAbacus::placeCellInSubrow(int cid, int sr_id, bool is_trial,
                                            bool prefer_sparse) {
  const auto& sr_const = subrows_[sr_id];
  const auto& cell = cells_[cid];
  const int cap_sites = sr_const.sx_max - sr_const.sx_min;
  if (sr_const.used_sites + cell.sw > cap_sites) return kInfCost;

  const double ins_cx = double(cell.target_sx) + 0.5 * double(cell.sw);
  int pos = static_cast<int>(
      std::lower_bound(sr_const.cells.begin(), sr_const.cells.end(), ins_cx,
                       [&](int other_id, double key) {
                         const auto& o = cells_[other_id];
                         return double(o.cur_sx) + 0.5 * double(o.sw) < key;
                       }) -
      sr_const.cells.begin());

  std::vector<int> trial_cells = sr_const.cells;
  trial_cells.insert(trial_cells.begin() + pos, cid);

  std::vector<Cluster> trial_clusters;
  trial_clusters.reserve(sr_const.clusters.size() + 2u);

  int active_k = -1;
  for (int k = 0; k < static_cast<int>(sr_const.clusters.size()); ++k) {
    const auto& cl = sr_const.clusters[k];
    if (pos <= cl.begin_idx) {
      if (active_k < 0) {
        Cluster nc;
        nc.sx = clampSiteX(double(cell.target_sx), sr_const.sx_min, sr_const.sx_max, cell.sw);
        nc.sw = cell.sw;
        nc.e = 1.0;
        nc.q = double(cell.target_sx);
        nc.begin_idx = pos;
        nc.end_idx = pos + 1;
        active_k = static_cast<int>(trial_clusters.size());
        trial_clusters.push_back(nc);
      }
      Cluster shifted = cl;
      shifted.begin_idx += 1;
      shifted.end_idx += 1;
      trial_clusters.push_back(shifted);
    } else if (pos < cl.end_idx) {
      Cluster merged;
      merged.begin_idx = cl.begin_idx;
      merged.end_idx = cl.end_idx + 1;
      for (int i = merged.begin_idx; i < merged.end_idx; ++i) {
        const auto& mc = cells_[trial_cells[i]];
        merged.q += double(mc.target_sx - merged.sw);
        merged.e += 1.0;
        merged.sw += mc.sw;
      }
      merged.sx = clampSiteX(merged.q / merged.e, sr_const.sx_min, sr_const.sx_max, merged.sw);
      active_k = static_cast<int>(trial_clusters.size());
      trial_clusters.push_back(merged);
    } else {
      trial_clusters.push_back(cl);
    }
  }
  if (active_k < 0) {
    Cluster nc;
    nc.sx = clampSiteX(double(cell.target_sx), sr_const.sx_min, sr_const.sx_max, cell.sw);
    nc.sw = cell.sw;
    nc.e = 1.0;
    nc.q = double(cell.target_sx);
    nc.begin_idx = pos;
    nc.end_idx = pos + 1;
    active_k = static_cast<int>(trial_clusters.size());
    trial_clusters.push_back(nc);
  }

  while (true) {
    auto& cur = trial_clusters[active_k];
    cur.sx = clampSiteX(cur.q / cur.e, sr_const.sx_min, sr_const.sx_max, cur.sw);
    if (active_k > 0 &&
        trial_clusters[active_k - 1].sx + trial_clusters[active_k - 1].sw > cur.sx) {
      auto& prev = trial_clusters[active_k - 1];
      prev.q += cur.q - cur.e * double(prev.sw);
      prev.e += cur.e;
      prev.sw += cur.sw;
      prev.end_idx = cur.end_idx;
      trial_clusters.erase(trial_clusters.begin() + active_k);
      --active_k;
      continue;
    }
    if (active_k + 1 < static_cast<int>(trial_clusters.size()) &&
        cur.sx + cur.sw > trial_clusters[active_k + 1].sx) {
      const auto& next = trial_clusters[active_k + 1];
      cur.q += next.q - next.e * double(cur.sw);
      cur.e += next.e;
      cur.sw += next.sw;
      cur.end_idx = next.end_idx;
      trial_clusters.erase(trial_clusters.begin() + (active_k + 1));
      continue;
    }
    break;
  }

  const auto& final_cl = trial_clusters[active_k];
  double inc_cost = 0.0;
  int x = final_cl.sx;
  for (int i = final_cl.begin_idx; i < final_cl.end_idx; ++i) {
    const int id = trial_cells[i];
    const auto& c = cells_[id];
    const double dx_after = double(x - c.target_sx) * double(site_w_);
    if (id == cid) {
      const double dy_after = double(sr_const.row_idx - c.target_row) * double(site_h_);
      inc_cost += dx_after * dx_after + dy_after * dy_after;
    } else {
      const double dx_before = double(c.cur_sx - c.target_sx) * double(site_w_);
      inc_cost += (dx_after * dx_after - dx_before * dx_before);
    }
    x += c.sw;
  }

  if (prefer_sparse && cap_sites > 0) {
    const double after_util = double(sr_const.used_sites + cell.sw) / double(cap_sites);
    if (after_util > 0.85) {
      const double excess = after_util - 0.85;
      inc_cost += double(site_w_) * double(site_w_) * 6.0 * excess *
                  (1.0 / std::max(0.02, 1.0 - after_util));
    }
  }

  if (is_trial) return inc_cost;

  noteMutation();
  touchSubrow(sr_id);
  auto& sr = subrows_[sr_id];
  sr.cells = std::move(trial_cells);
  sr.clusters = std::move(trial_clusters);
  sr.used_sites += cell.sw;

  x = sr.clusters[active_k].sx;
  for (int i = sr.clusters[active_k].begin_idx; i < sr.clusters[active_k].end_idx; ++i) {
    const int id = sr.cells[i];
    if (id == cid || cells_[id].cur_sx != x || cells_[id].cur_subrow != sr_id) {
      touchCell(id);
      cells_[id].cur_sx = x;
      cells_[id].cur_subrow = sr_id;
      pending_cells_.push_back(id);
    }
    x += cells_[id].sw;
  }
  return inc_cost;
}

int IncrementalAbacus::selectBestSubrow(int cid, bool prefer_sparse, int preferred_sr) {
  const auto& c = cells_[cid];
  double best_cost = kInfCost;
  int best_sr = -1;

  auto evalSubrow = [&](int sr_id) {
    const auto& sr = subrows_[sr_id];
    if (sr.used_sites + c.sw > sr.sx_max - sr.sx_min) return;
    const double dy = double(sr.row_idx - c.target_row) * double(site_h_);
    double dx_lb = 0.0;
    if (c.target_sx < sr.sx_min) {
      dx_lb = double(sr.sx_min - c.target_sx) * double(site_w_);
    } else if (c.target_sx + c.sw > sr.sx_max) {
      dx_lb = double(c.target_sx + c.sw - sr.sx_max) * double(site_w_);
    }
    if (dx_lb * dx_lb + dy * dy >= best_cost) return;
    const double cost = placeCellInSubrow(cid, sr_id, /*is_trial=*/true, prefer_sparse);
    if (cost < best_cost) {
      best_cost = cost;
      best_sr = sr_id;
    }
  };

  if (preferred_sr >= 0 && preferred_sr < static_cast<int>(subrows_.size())) {
    evalSubrow(preferred_sr);
  }

  const std::array<int, 4> windows = {4, 12, 32, num_rows_};
  int evaluated_lo = c.target_row + 1;
  int evaluated_hi = c.target_row;
  for (int win : windows) {
    const int r_lo = std::max(0, c.target_row - win);
    const int r_hi = std::min(num_rows_ - 1, c.target_row + win);
    for (int r = r_lo; r <= r_hi; ++r) {
      if (r >= evaluated_lo && r <= evaluated_hi) continue;
      for (int sr_id : row_to_subrows_[r]) {
        if (sr_id == preferred_sr) continue;
        evalSubrow(sr_id);
      }
    }
    evaluated_lo = r_lo;
    evaluated_hi = r_hi;
    if (best_sr >= 0) {
      const double next_dy = double(win + 1) * double(site_h_);
      if (next_dy * next_dy >= best_cost) break;
    }
  }
  return best_sr;
}

bool IncrementalAbacus::insertCell(ieco::InstId inst, int target_x_dbu, int target_y_dbu) {
  if (!active_ || !design_ || !design_->isInstAlive(inst)) return false;
  const ieco::MasterId mid = design_->instMaster(inst);
  const auto sz = design_->masterSize(mid);
  if (!design_->isMasterCore(mid) || sz.h != site_h_ || sz.w <= 0 || sz.w % site_w_ != 0) {
    overflow_failed_ = true;
    noteMutation();
    return false;
  }
  const auto msite = design_->masterSiteName(mid);
  if (!site_name_.empty() && !msite.empty() && msite != site_name_) {
    overflow_failed_ = true;
    noteMutation();
    return false;
  }
  if (const auto it = inst_to_id_.find(inst);
      it != inst_to_id_.end() && cells_[it->second].alive) {
    return moveCell(inst, target_x_dbu, target_y_dbu);
  }

  const int sw = sz.w / site_w_ + right_pad_sites_;
  const int tsx = std::clamp(
      static_cast<int>(std::llround(double(target_x_dbu - base_x_) / double(site_w_))),
      0, std::max(0, max_sites_ - sw));
  const int trow = std::clamp(
      static_cast<int>(std::llround(double(target_y_dbu - base_y_) / double(site_h_))),
      0, num_rows_ - 1);

  const int cid = static_cast<int>(cells_.size());
  CellRec rec;
  rec.inst = inst;
  rec.target_sx = tsx;
  rec.target_row = trow;
  rec.sw = sw;
  rec.cur_subrow = -1;
  rec.cur_sx = tsx;
  rec.alive = true;
  cells_.push_back(rec);
  touchInstMap(inst);
  inst_to_id_[inst] = cid;

  const int best_sr = selectBestSubrow(cid, /*prefer_sparse=*/true);
  if (best_sr < 0) {
    cells_.pop_back();
    inst_to_id_.erase(inst);
    overflow_failed_ = true;
    noteMutation();
    return false;
  }
  placeCellInSubrow(cid, best_sr, /*is_trial=*/false, /*prefer_sparse=*/true);
  tracked_movable_area_dbu2_ += static_cast<int64_t>(sz.w) * static_cast<int64_t>(site_h_);
  noteMutation();
  return true;
}

bool IncrementalAbacus::removeCell(ieco::InstId inst) {
  if (!active_ || inst == ieco::kInvalidId) return true;
  const auto it = inst_to_id_.find(inst);
  if (it == inst_to_id_.end()) return true;
  const int cid = it->second;
  if (!cells_[cid].alive) return true;
  const int phys_sw = cells_[cid].sw - right_pad_sites_;
  detachCellFromSubrow(cid);
  touchCell(cid);
  cells_[cid].alive = false;
  touchInstMap(inst);
  inst_to_id_.erase(it);
  tracked_movable_area_dbu2_ -=
      static_cast<int64_t>(phys_sw) * static_cast<int64_t>(site_w_) * static_cast<int64_t>(site_h_);
  noteMutation();
  return true;
}

bool IncrementalAbacus::resizeCell(ieco::InstId inst, int new_width_dbu) {
  if (!active_ || inst == ieco::kInvalidId) return false;
  if (new_width_dbu <= 0 || new_width_dbu % site_w_ != 0) {
    overflow_failed_ = true;
    noteMutation();
    return false;
  }
  const auto it = inst_to_id_.find(inst);
  if (it == inst_to_id_.end() || !cells_[it->second].alive) return true;
  const int cid = it->second;
  const int new_sw = new_width_dbu / site_w_ + right_pad_sites_;
  const int old_sw = cells_[cid].sw;
  if (new_sw == old_sw) return true;
  const int64_t area_delta_dbu2 =
      static_cast<int64_t>(new_sw - old_sw) * static_cast<int64_t>(site_w_) *
      static_cast<int64_t>(site_h_);

  const int sr_id = cells_[cid].cur_subrow;
  if (sr_id < 0) {
    touchCell(cid);
    cells_[cid].sw = new_sw;
    tracked_movable_area_dbu2_ += area_delta_dbu2;
    noteMutation();
    const int best_sr = selectBestSubrow(cid, /*prefer_sparse=*/false);
    if (best_sr < 0) {
      overflow_failed_ = true;
      return false;
    }
    placeCellInSubrow(cid, best_sr, /*is_trial=*/false, /*prefer_sparse=*/false);
    return true;
  }

  auto& sr = subrows_[sr_id];
  const auto pos_it = std::find(sr.cells.begin(), sr.cells.end(), cid);
  if (pos_it == sr.cells.end()) {
    overflow_failed_ = true;
    noteMutation();
    return false;
  }
  const int pos = static_cast<int>(pos_it - sr.cells.begin());
  const int next_sx = (pos + 1 < static_cast<int>(sr.cells.size()))
                          ? cells_[sr.cells[pos + 1]].cur_sx
                          : sr.sx_max;

  if (new_sw < old_sw || cells_[cid].cur_sx + new_sw <= next_sx) {
    noteMutation();
    touchSubrow(sr_id);
    touchCell(cid);
    sr.used_sites += (new_sw - old_sw);
    cells_[cid].sw = new_sw;
    tracked_movable_area_dbu2_ += area_delta_dbu2;
    int cl_idx = -1;
    for (int k = 0; k < static_cast<int>(sr.clusters.size()); ++k) {
      if (pos >= sr.clusters[k].begin_idx && pos < sr.clusters[k].end_idx) {
        cl_idx = k;
        break;
      }
    }
    if (cl_idx >= 0) {
      const int b = sr.clusters[cl_idx].begin_idx;
      int e = sr.clusters[cl_idx].end_idx;
      int end_k = cl_idx + 1;
      while (end_k < static_cast<int>(sr.clusters.size()) &&
             cells_[sr.cells[e - 1]].cur_sx + cells_[sr.cells[e - 1]].sw ==
                 sr.clusters[end_k].sx) {
        e = sr.clusters[end_k].end_idx;
        ++end_k;
      }
      sr.clusters.erase(sr.clusters.begin() + cl_idx, sr.clusters.begin() + end_k);
      std::vector<Cluster> repl;
      for (int i = b; i < e; ++i) {
        const int oid = sr.cells[i];
        const auto& oc = cells_[oid];
        if (!repl.empty() && repl.back().sx + repl.back().sw == oc.cur_sx) {
          auto& cl = repl.back();
          cl.q += double(oc.target_sx - cl.sw);
          cl.e += 1.0;
          cl.sw += oc.sw;
          cl.end_idx = i + 1;
        } else {
          Cluster cl;
          cl.sx = oc.cur_sx;
          cl.sw = oc.sw;
          cl.e = 1.0;
          cl.q = double(oc.target_sx);
          cl.begin_idx = i;
          cl.end_idx = i + 1;
          repl.push_back(cl);
        }
      }
      sr.clusters.insert(sr.clusters.begin() + cl_idx, repl.begin(), repl.end());
    }
    return true;
  }

  detachCellFromSubrow(cid);
  touchCell(cid);
  cells_[cid].sw = new_sw;
  tracked_movable_area_dbu2_ += area_delta_dbu2;
  noteMutation();
  const int best_sr = selectBestSubrow(cid, /*prefer_sparse=*/false, /*preferred_sr=*/sr_id);
  if (best_sr < 0) {
    overflow_failed_ = true;
    noteMutation();
    return false;
  }
  placeCellInSubrow(cid, best_sr, /*is_trial=*/false, /*prefer_sparse=*/false);
  return true;
}

bool IncrementalAbacus::moveCell(ieco::InstId inst, int target_x_dbu, int target_y_dbu) {
  if (!active_ || inst == ieco::kInvalidId) return false;
  const auto it = inst_to_id_.find(inst);
  if (it == inst_to_id_.end() || !cells_[it->second].alive) return false;
  const int cid = it->second;
  const int sw = cells_[cid].sw;
  const int tsx = std::clamp(
      static_cast<int>(std::llround(double(target_x_dbu - base_x_) / double(site_w_))),
      0, std::max(0, max_sites_ - sw));
  const int trow = std::clamp(
      static_cast<int>(std::llround(double(target_y_dbu - base_y_) / double(site_h_))),
      0, num_rows_ - 1);

  detachCellFromSubrow(cid);
  touchCell(cid);
  cells_[cid].target_sx = tsx;
  cells_[cid].target_row = trow;
  const int best_sr = selectBestSubrow(cid, /*prefer_sparse=*/false);
  if (best_sr < 0) {
    overflow_failed_ = true;
    noteMutation();
    return false;
  }
  placeCellInSubrow(cid, best_sr, /*is_trial=*/false, /*prefer_sparse=*/false);
  return true;
}

std::vector<ieco::InstId> IncrementalAbacus::pendingInsts() const {
  std::vector<ieco::InstId> out;
  if (!active_ || !design_ || pending_cells_.empty()) return out;
  out.reserve(pending_cells_.size());
  for (int cid : pending_cells_) {
    if (cid < 0 || cid >= static_cast<int>(cells_.size())) continue;
    const auto& c = cells_[cid];
    if (c.alive && design_->isInstAlive(c.inst) && c.cur_subrow >= 0) {
      out.push_back(c.inst);
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

unsigned IncrementalAbacus::applyPendingToDb(std::vector<ieco::InstId>* moved_insts) {
  if (!active_ || !design_ || pending_cells_.empty()) return 0u;
  std::sort(pending_cells_.begin(), pending_cells_.end());
  pending_cells_.erase(std::unique(pending_cells_.begin(), pending_cells_.end()),
                       pending_cells_.end());

  unsigned moved = 0;
  for (int cid : pending_cells_) {
    if (cid < 0 || cid >= static_cast<int>(cells_.size())) continue;
    const auto& c = cells_[cid];
    if (!c.alive || !design_->isInstAlive(c.inst) || c.cur_subrow < 0) continue;
    const auto& sr = subrows_[c.cur_subrow];
    const ieco::PointDbu nloc{base_x_ + c.cur_sx * site_w_, sr.y_dbu};
    const auto oloc = design_->instLocation(c.inst);
    const bool need_move = (oloc != nloc || design_->instOrient(c.inst) != sr.orient ||
                            design_->instStatus(c.inst) != ieco::PlacementStatus::kPlaced);
    if (need_move) {
      design_->moveInst(c.inst, nloc, sr.orient, ieco::PlacementStatus::kPlaced);
      ++moved;
      ++total_moved_cells_;
      const double disp =
          std::abs(double(nloc.x - (base_x_ + c.target_sx * site_w_))) +
          std::abs(double(nloc.y - (base_y_ + c.target_row * site_h_)));
      max_disp_dbu_ = std::max(max_disp_dbu_, disp);
      if (moved_insts) moved_insts->push_back(c.inst);
    }
  }
  pending_cells_.clear();
  return moved;
}

bool IncrementalAbacus::verifySubrow(int sr_id) const {
  const auto& sr = subrows_[sr_id];
  int cursor = sr.sx_min;
  int sum_w = 0;
  for (int cid : sr.cells) {
    if (cid < 0 || cid >= static_cast<int>(cells_.size()) || !cells_[cid].alive ||
        cells_[cid].cur_subrow != sr_id) {
      return false;
    }
    const auto& c = cells_[cid];
    if (c.cur_sx < cursor || c.cur_sx + c.sw > sr.sx_max) return false;
    cursor = c.cur_sx + c.sw;
    sum_w += c.sw;
  }
  if (sum_w != sr.used_sites) return false;
  int cl_idx_cursor = 0;
  int cl_x_cursor = sr.sx_min;
  for (const auto& cl : sr.clusters) {
    if (cl.begin_idx != cl_idx_cursor || cl.end_idx <= cl.begin_idx ||
        cl.end_idx > static_cast<int>(sr.cells.size()) || cl.sx < cl_x_cursor ||
        cl.sx + cl.sw > sr.sx_max) {
      return false;
    }
    int x = cl.sx;
    for (int i = cl.begin_idx; i < cl.end_idx; ++i) {
      if (cells_[sr.cells[i]].cur_sx != x) return false;
      x += cells_[sr.cells[i]].sw;
    }
    if (x != cl.sx + cl.sw) return false;
    cl_idx_cursor = cl.end_idx;
    cl_x_cursor = cl.sx + cl.sw;
  }
  return cl_idx_cursor == static_cast<int>(sr.cells.size());
}

bool IncrementalAbacus::verifyLegal() const {
  if (!active_ || overflow_failed_) return false;
  ++full_verify_count_;
  auto markIllegalIfBase = [&]() -> bool {
    if (tx_stack_.empty()) {
      base_legal_ = false;
      base_illegal_known_ = true;
      base_illegal_seq_ = mutation_seq_;
    }
    return false;
  };
  size_t placed_count = 0;
  for (int sr_id = 0; sr_id < static_cast<int>(subrows_.size()); ++sr_id) {
    if (!verifySubrow(sr_id)) return markIllegalIfBase();
    placed_count += subrows_[sr_id].cells.size();
  }
  size_t alive_count = 0;
  for (const auto& c : cells_) {
    if (!c.alive) continue;
    if (c.cur_subrow < 0 || c.inst == ieco::kInvalidId) return markIllegalIfBase();
    ++alive_count;
  }
  if (alive_count != placed_count) return markIllegalIfBase();
  verified_seq_ = mutation_seq_;
  if (tx_stack_.empty()) {
    base_legal_ = true;
    base_illegal_known_ = false;
  }
  return true;
}

bool IncrementalAbacus::verifyTouchedSubrows() const {
  if (!active_ || overflow_failed_) return false;
  if (tx_stack_.empty() || !base_legal_) {
    return verifyLegal();
  }

  // Fast O(|touched|) path for the dominant single-frame transaction case (zero heap allocs).
  if (tx_stack_.size() == 1u) {
    const auto& frame = tx_stack_.front();
    int64_t delta_placed = 0;
    for (const auto& [sr_id, orig_sr] : frame.saved_subrows) {
      if (sr_id < 0 || sr_id >= static_cast<int>(subrows_.size()) || !verifySubrow(sr_id)) {
        return false;
      }
      delta_placed += static_cast<int64_t>(subrows_[sr_id].cells.size()) -
                      static_cast<int64_t>(orig_sr.cells.size());
    }
    int64_t delta_alive = 0;
    for (const auto& [cid, orig_rec] : frame.saved_cells) {
      if (cid < 0 || cid >= static_cast<int>(cells_.size())) return false;
      const auto& c = cells_[cid];
      if (c.alive) {
        if (c.cur_subrow < 0 || c.cur_subrow >= static_cast<int>(subrows_.size()) ||
            c.inst == ieco::kInvalidId) {
          return false;
        }
        if (!frame.saved_subrows.contains(c.cur_subrow) && !verifySubrow(c.cur_subrow)) {
          return false;
        }
      }
      delta_alive += (c.alive ? 1 : 0) - (orig_rec.alive ? 1 : 0);
    }
    for (size_t cid = frame.orig_num_cells; cid < cells_.size(); ++cid) {
      const auto& c = cells_[cid];
      if (!c.alive) continue;
      if (c.cur_subrow < 0 || c.cur_subrow >= static_cast<int>(subrows_.size()) ||
          c.inst == ieco::kInvalidId) {
        return false;
      }
      if (!frame.saved_subrows.contains(c.cur_subrow) && !verifySubrow(c.cur_subrow)) {
        return false;
      }
      ++delta_alive;
    }
    if (delta_alive != delta_placed) return false;
    verified_seq_ = mutation_seq_;
    return true;
  }

  // General nested transaction path: collect earliest baseline snapshot across all active frames.
  const size_t base_num_cells = tx_stack_.front().orig_num_cells;
  std::unordered_map<int, size_t> orig_sr_size;
  std::unordered_map<int, bool> orig_cell_alive;
  for (const auto& frame : tx_stack_) {
    for (const auto& [sr_id, orig_sr] : frame.saved_subrows) {
      orig_sr_size.try_emplace(sr_id, orig_sr.cells.size());
    }
    for (const auto& [cid, orig_rec] : frame.saved_cells) {
      if (static_cast<size_t>(cid) < base_num_cells) {
        orig_cell_alive.try_emplace(cid, orig_rec.alive);
      }
    }
  }
  int64_t delta_placed = 0;
  for (const auto& [sr_id, orig_cnt] : orig_sr_size) {
    if (sr_id < 0 || sr_id >= static_cast<int>(subrows_.size()) || !verifySubrow(sr_id)) {
      return false;
    }
    delta_placed +=
        static_cast<int64_t>(subrows_[sr_id].cells.size()) - static_cast<int64_t>(orig_cnt);
  }
  int64_t delta_alive = 0;
  for (const auto& [cid, was_alive] : orig_cell_alive) {
    if (cid < 0 || cid >= static_cast<int>(cells_.size())) return false;
    const auto& c = cells_[cid];
    if (c.alive) {
      if (c.cur_subrow < 0 || c.cur_subrow >= static_cast<int>(subrows_.size()) ||
          c.inst == ieco::kInvalidId) {
        return false;
      }
      if (!orig_sr_size.contains(c.cur_subrow) && !verifySubrow(c.cur_subrow)) {
        return false;
      }
    }
    delta_alive += (c.alive ? 1 : 0) - (was_alive ? 1 : 0);
  }
  for (size_t cid = base_num_cells; cid < cells_.size(); ++cid) {
    const auto& c = cells_[cid];
    if (!c.alive) continue;
    if (c.cur_subrow < 0 || c.cur_subrow >= static_cast<int>(subrows_.size()) ||
        c.inst == ieco::kInvalidId) {
      return false;
    }
    if (!orig_sr_size.contains(c.cur_subrow) && !verifySubrow(c.cur_subrow)) {
      return false;
    }
    ++delta_alive;
  }
  if (delta_alive != delta_placed) return false;
  verified_seq_ = mutation_seq_;
  return true;
}

double IncrementalAbacus::movableAreaDbu2() const {
  if (!active_) return 0.0;
  return static_cast<double>(locked_movable_area_dbu2_ + tracked_movable_area_dbu2_);
}

double IncrementalAbacus::movableAreaUm2() const {
  if (!active_ || !design_) return 0.0;
  const double dbu = static_cast<double>(std::max(1, design_->dbuPerMicron()));
  return movableAreaDbu2() / (dbu * dbu);
}

double IncrementalAbacus::subrowUtilization(ieco::InstId inst) const {
  if (!active_ || inst == ieco::kInvalidId) return 0.0;
  const auto it = inst_to_id_.find(inst);
  if (it == inst_to_id_.end()) return 0.0;
  const auto& c = cells_[it->second];
  if (!c.alive || c.cur_subrow < 0 || c.cur_subrow >= static_cast<int>(subrows_.size())) {
    return 0.0;
  }
  const auto& sr = subrows_[c.cur_subrow];
  const int cap = sr.sx_max - sr.sx_min;
  const int phys_used =
      std::max(0, sr.used_sites - static_cast<int>(sr.cells.size()) * right_pad_sites_);
  return cap > 0 ? double(phys_used) / double(cap) : 0.0;
}

double IncrementalAbacus::averageSubrowUtilization() const {
  if (!active_ || subrows_.empty()) return 0.0;
  long long used = 0;
  long long cap = 0;
  for (const auto& sr : subrows_) {
    const long long phys_used = std::max<long long>(
        0LL, static_cast<long long>(sr.used_sites) -
                 static_cast<long long>(sr.cells.size()) * right_pad_sites_);
    used += phys_used;
    cap += std::max(0, sr.sx_max - sr.sx_min);
  }
  return cap > 0 ? double(used) / double(cap) : 0.0;
}

double IncrementalAbacus::quantileSubrowUtilization(double quantile) const {
  if (!active_ || subrows_.empty()) return 0.0;
  std::vector<double> utils;
  utils.reserve(subrows_.size());
  for (const auto& sr : subrows_) {
    const int cap = sr.sx_max - sr.sx_min;
    if (cap >= 8) {
      const int phys_used =
          std::max(0, sr.used_sites - static_cast<int>(sr.cells.size()) * right_pad_sites_);
      utils.push_back(std::clamp(double(phys_used) / double(cap), 0.0, 1.0));
    }
  }
  if (utils.empty()) return averageSubrowUtilization();
  const double q = std::clamp(quantile, 0.0, 1.0);
  const size_t idx = std::min<size_t>(
      utils.size() - 1, static_cast<size_t>(std::floor(q * double(utils.size() - 1) + 0.5)));
  std::nth_element(utils.begin(), utils.begin() + static_cast<ptrdiff_t>(idx), utils.end());
  return utils[idx];
}

double IncrementalAbacus::localDensityAt(int x_dbu, int y_dbu, int half_w_dbu,
                                         int half_h_rows) const {
  if (!active_ || site_w_ <= 0 || site_h_ <= 0 || num_rows_ <= 0) return 0.0;
  const int cx = static_cast<int>(std::llround(double(x_dbu - base_x_) / double(site_w_)));
  const int cy = std::clamp(
      static_cast<int>(std::llround(double(y_dbu - base_y_) / double(site_h_))),
      0, num_rows_ - 1);
  const int hw = std::max(1, half_w_dbu / site_w_);
  const int wx0 = cx - hw;
  const int wx1 = cx + hw;
  const int r_lo = std::max(0, cy - std::max(0, half_h_rows));
  const int r_hi = std::min(num_rows_ - 1, cy + std::max(0, half_h_rows));

  long long occ = 0;
  long long avail = 0;
  for (int r = r_lo; r <= r_hi; ++r) {
    for (int sr_id : row_to_subrows_[r]) {
      const auto& sr = subrows_[sr_id];
      const int ov0 = std::max(wx0, sr.sx_min);
      const int ov1 = std::min(wx1, sr.sx_max);
      if (ov1 <= ov0) continue;
      avail += (ov1 - ov0);
      const auto it = std::lower_bound(
          sr.clusters.begin(), sr.clusters.end(), ov0,
          [](const Cluster& cl, int x) { return cl.sx + cl.sw <= x; });
      for (auto jt = it; jt != sr.clusters.end() && jt->sx < ov1; ++jt) {
        if (right_pad_sites_ == 0) {
          const int c0 = std::max(ov0, jt->sx);
          const int c1 = std::min(ov1, jt->sx + jt->sw);
          if (c1 > c0) occ += (c1 - c0);
        } else {
          for (int idx = jt->begin_idx; idx < jt->end_idx; ++idx) {
            const auto& cell = cells_[sr.cells[idx]];
            const int c0 = std::max(ov0, cell.cur_sx);
            const int c1 = std::min(ov1, cell.cur_sx + cell.sw - right_pad_sites_);
            if (c1 > c0) occ += (c1 - c0);
          }
        }
      }
    }
  }
  if (avail <= 0) return 1.0;
  return std::clamp(double(occ) / double(avail), 0.0, 1.0);
}

template <class Visitor>
void IncrementalAbacus::visitBufferTargets(int target_x_dbu, int target_y_dbu, int cell_w_dbu,
                                            int search_radius_dbu, double max_util,
                                            bool include_fallback, Visitor visit) const {
  const int sw = std::max(1, (cell_w_dbu + site_w_ - 1) / site_w_) + right_pad_sites_;
  const int tsx = static_cast<int>(std::llround(double(target_x_dbu - base_x_) / double(site_w_)));
  const int trow = std::clamp(
      static_cast<int>(std::llround(double(target_y_dbu - base_y_) / double(site_h_))),
      0, num_rows_ - 1);
  const int rad_s = std::max(sw, search_radius_dbu / site_w_);
  const int rad_r = std::clamp(search_radius_dbu / site_h_, 1, 8);
  const int wx0 = tsx - rad_s;
  const int wx1 = tsx + rad_s;
  const int dens_hw = std::max(3 * site_h_, 4 * cell_w_dbu);

  const int r_lo = std::max(0, trow - rad_r);
  const int r_hi = std::min(num_rows_ - 1, trow + rad_r);

  bool found = false;

  auto considerGap = [&](int gx0, int gx1, int row_y_dbu, double sr_util) {
    if (gx1 - gx0 < sw) return;
    const int nearest = std::clamp(tsx, gx0, gx1 - sw);
    auto consider = [&](int sx) {
      const int cand_x = base_x_ + sx * site_w_;
      const double dist = std::abs(double(cand_x - target_x_dbu)) +
                          std::abs(double(row_y_dbu - target_y_dbu));
      const double loc_u = localDensityAt(cand_x, row_y_dbu, dens_hw, 2);
      const double eff_u = 0.65 * loc_u + 0.35 * sr_util;
      const double dens_pen =
          eff_u > max_util ? (eff_u - max_util) * 6.0 * double(search_radius_dbu)
                           : eff_u * 0.25 * double(site_h_);
      visit(cand_x, row_y_dbu, loc_u, dist + dens_pen, true);
      found = true;
    };
    consider(nearest);
    if (include_fallback) {
      // The density window changes along a gap, even on the same subrow.
      for (int sx = gx0; sx <= gx1 - sw; ++sx) {
        if (sx != nearest) consider(sx);
      }
    }
  };

  for (int r = r_lo; r <= r_hi; ++r) {
    for (int sr_id : row_to_subrows_[r]) {
      const auto& sr = subrows_[sr_id];
      const int sr_cap = sr.sx_max - sr.sx_min;
      if (sr_cap - sr.used_sites < sw) continue;
      const int b0 = std::max(sr.sx_min, wx0);
      const int b1 = std::min(sr.sx_max, wx1);
      if (b1 - b0 < sw) continue;
      const int phys_used =
          std::max(0, sr.used_sites - static_cast<int>(sr.cells.size()) * right_pad_sites_);
      const double sr_u = sr_cap > 0 ? double(phys_used) / double(sr_cap) : 1.0;
      int prev_end = b0;
      const auto it = std::lower_bound(
          sr.clusters.begin(), sr.clusters.end(), b0,
          [](const Cluster& cl, int x) { return cl.sx + cl.sw <= x; });
      for (auto jt = it; jt != sr.clusters.end() && jt->sx < b1; ++jt) {
        if (jt->sx > prev_end) considerGap(prev_end, jt->sx, sr.y_dbu, sr_u);
        prev_end = std::max(prev_end, jt->sx + jt->sw);
      }
      if (b1 > prev_end) considerGap(prev_end, b1, sr.y_dbu, sr_u);
    }
  }

  if (!found || include_fallback) {
    for (int r = r_lo; r <= r_hi; ++r) {
      for (int sr_id : row_to_subrows_[r]) {
        const auto& sr = subrows_[sr_id];
        const int sr_cap = sr.sx_max - sr.sx_min;
        if (sr_cap - sr.used_sites < sw) continue;
        const int sx = std::clamp(tsx, sr.sx_min, sr.sx_max - sw);
        const int cand_x = base_x_ + sx * site_w_;
        const double dist = std::abs(double(cand_x - target_x_dbu)) +
                            std::abs(double(sr.y_dbu - target_y_dbu));
        if (dist > double(search_radius_dbu) * 1.5) continue;
        const double loc_u = localDensityAt(cand_x, sr.y_dbu, dens_hw, 2);
        const double score =
            dist + (loc_u > max_util ? (loc_u - max_util) * 8.0 * double(search_radius_dbu) : 0.0);
        visit(cand_x, sr.y_dbu, loc_u, score, false);
      }
    }
  }
}

bool IncrementalAbacus::findLowDensityTarget(int target_x_dbu, int target_y_dbu,
                                             int cell_w_dbu, int search_radius_dbu,
                                             double max_util, int& out_x_dbu,
                                             int& out_y_dbu) const {
  out_x_dbu = target_x_dbu;
  out_y_dbu = target_y_dbu;
  if (!active_ || site_w_ <= 0 || site_h_ <= 0 || num_rows_ <= 0) return true;

  double best_score = kInfCost;
  visitBufferTargets(target_x_dbu, target_y_dbu, cell_w_dbu, search_radius_dbu, max_util,
                     false, [&](int x, int y, double, double score, bool) {
    if (score < best_score) {
      best_score = score;
      out_x_dbu = x;
      out_y_dbu = y;
    }
  });
  return best_score < kInfCost;
}

std::vector<ieco::PointDbu> IncrementalAbacus::bufferSiteCandidates(
    int x, int y, int width, int radius, double max_density) const {
  if (!active_ || width <= 0 || width % site_w_ != 0 || radius < 0 ||
      !(max_density >= 0.0 && max_density <= 1.0)) return {};
  struct Target {
    ieco::PointDbu loc;
    double score;
    bool gap;
  };
  std::vector<Target> targets;
  visitBufferTargets(x, y, width, std::max(2 * site_h_, radius), max_density,
                     true, [&](int sx, int sy, double density, double score, bool gap) {
    if (density <= max_density) targets.push_back({{sx, sy}, score, gap});
  });
  std::stable_sort(targets.begin(), targets.end(), [](const Target& a, const Target& b) {
    if (a.gap != b.gap) return a.gap;
    return a.score < b.score;
  });
  std::vector<ieco::PointDbu> sites;
  sites.reserve(targets.size());
  for (const auto& target : targets) {
    // A subrow's compaction target can coincide with a free site.
    if (!target.gap && std::find(sites.begin(), sites.end(), target.loc) != sites.end()) continue;
    sites.push_back(target.loc);
  }
  return sites;
}

bool IncrementalAbacus::bufferDensityOk(ieco::InstId inst, double max_density) const {
  const auto it = inst_to_id_.find(inst);
  if (it == inst_to_id_.end()) return false;
  const auto& c = cells_[it->second];
  if (!c.alive || c.cur_subrow < 0) return false;
  const int width = (c.sw - right_pad_sites_) * site_w_;
  const int half_width = std::max(3 * site_h_, 4 * width);
  return localDensityAt(base_x_ + c.cur_sx * site_w_, subrows_[c.cur_subrow].y_dbu,
                        half_width, 2) <= max_density;
}

bool IncrementalAbacus::insertBufferAtSite(ieco::InstId inst,
                                           std::span<const ieco::PointDbu> candidates,
                                           double max_density,
                                           std::span<const ieco::InstId> prior_buffers) {
  if (!active_ || inst_to_id_.contains(inst) || !(max_density >= 0.0 && max_density <= 1.0))
    return false;
  for (const auto& loc : candidates) {
    beginTx();
    // Inspect the legalized cluster before flushing any moves to DesignView.
    // A second stage can displace the leaf or raise its neighborhood density.
    if (insertCell(inst, loc.x, loc.y) && verifyTouchedSubrows() &&
        bufferDensityOk(inst, max_density) &&
        std::all_of(prior_buffers.begin(), prior_buffers.end(), [&](ieco::InstId prior) {
          return bufferDensityOk(prior, max_density);
        })) {
      commitTx();
      return true;
    }
    rollbackTx();
  }
  return false;
}

IncrementalAbacus::PlacementFeasibility IncrementalAbacus::queryBufferSite(
    int x_dbu, int y_dbu, int cell_w_dbu, int search_radius_dbu,
    double max_local_density) const {
  PlacementFeasibility res;
  res.wire_pass_ok = true;
  res.snapped_x = x_dbu;
  res.snapped_y = y_dbu;
  if (!active_ || site_w_ <= 0 || site_h_ <= 0 || num_rows_ <= 0) {
    res.place_buf_ok = true;
    return res;
  }
  const int eff_w = std::max(site_w_, cell_w_dbu);
  const int dens_hw = std::max(3 * site_h_, 4 * eff_w);
  res.local_density = localDensityAt(x_dbu, y_dbu, dens_hw, 2);

  int sx = x_dbu;
  int sy = y_dbu;
  const int eff_rad = std::max(2 * site_h_, search_radius_dbu);
  if (!findLowDensityTarget(x_dbu, y_dbu, eff_w, eff_rad, max_local_density, sx, sy)) {
    res.place_buf_ok = false;
    return res;
  }
  const double snapped_d = localDensityAt(sx, sy, dens_hw, 2);
  res.snapped_x = sx;
  res.snapped_y = sy;
  res.local_density = snapped_d;
  res.place_buf_ok = (snapped_d <= max_local_density);
  return res;
}

bool IncrementalAbacus::tryResizeWithinGCell(ieco::InstId inst, int new_width_dbu,
                                             int gcell_w_dbu, int gcell_h_dbu) {
  if (!active_ || gcell_w_dbu <= 0 || gcell_h_dbu <= 0) {
    return resizeCell(inst, new_width_dbu);
  }
  const auto it = inst_to_id_.find(inst);
  if (it == inst_to_id_.end()) return false;
  const int cid = it->second;
  if (!cells_[cid].alive || cells_[cid].cur_subrow < 0) return false;

  const auto gcellOf = [&](int sx, int sr_id) -> std::pair<int, int> {
    const int x = base_x_ + sx * site_w_;
    const int y = (sr_id >= 0 && sr_id < static_cast<int>(subrows_.size())) ? subrows_[sr_id].y_dbu : base_y_;
    return {x / gcell_w_dbu, y / gcell_h_dbu};
  };

  // Snapshot pre-resize GCells of all cells in the same subrow before trial.
  const int sr_id = cells_[cid].cur_subrow;
  std::unordered_map<int, std::pair<int, int>> before_gc;
  before_gc.reserve(subrows_[sr_id].cells.size() + 4);
  for (int id : subrows_[sr_id].cells) {
    before_gc[id] = gcellOf(cells_[id].cur_sx, cells_[id].cur_subrow);
  }

  const size_t pending_before = pending_cells_.size();
  beginTx();
  if (!resizeCell(inst, new_width_dbu)) {
    rollbackTx();
    return false;
  }
  bool same_gcell = true;
  for (size_t k = pending_before; k < pending_cells_.size(); ++k) {
    const int id = pending_cells_[k];
    if (id < 0 || id >= static_cast<int>(cells_.size()) || !cells_[id].alive) continue;
    const auto now_gc = gcellOf(cells_[id].cur_sx, cells_[id].cur_subrow);
    auto bit = before_gc.find(id);
    if (bit != before_gc.end()) {
      if (bit->second != now_gc) {
        same_gcell = false;
        break;
      }
    } else if (cells_[id].cur_subrow != sr_id) {
      same_gcell = false;
      break;
    }
  }
  if (!same_gcell || !verifyTouchedSubrows()) {
    rollbackTx();
    return false;
  }
  commitTx();
  return true;
}

void IncrementalAbacus::recordOriginLocations() {
  if (!active_) return;
  for (auto& c : cells_) {
    if (!c.alive || c.cur_subrow < 0) continue;
    c.orig_sx = c.cur_sx;
    c.orig_row = subrows_[c.cur_subrow].row_idx;
    c.has_origin = true;
  }
}

uint32_t IncrementalAbacus::reboundTowardOrigin(int max_passes) {
  if (!active_ || max_passes <= 0) return 0;
  uint32_t rebounded = 0;
  for (int pass = 0; pass < max_passes; ++pass) {
    uint32_t pass_moves = 0;
    for (int cid = 0; cid < static_cast<int>(cells_.size()); ++cid) {
      const auto& c = cells_[cid];
      if (!c.alive || !c.has_origin || c.cur_subrow < 0) continue;
      const int cur_row = subrows_[c.cur_subrow].row_idx;
      const int cur_dist = std::abs(c.cur_sx - c.orig_sx) * site_w_ +
                           std::abs(cur_row - c.orig_row) * site_h_;
      if (cur_dist <= 0) continue;

      const int orig_x = base_x_ + c.orig_sx * site_w_;
      const int orig_y = base_y_ + c.orig_row * site_h_;
      const size_t pending_before = pending_cells_.size();
      beginTx();
      if (!moveCell(c.inst, orig_x, orig_y)) {
        rollbackTx();
        continue;
      }
      // Accept ONLY if the cell strictly moved closer to origin AND no neighbor was shoved!
      const auto& c_after = cells_[cid];
      const int new_row = (c_after.cur_subrow >= 0) ? subrows_[c_after.cur_subrow].row_idx : cur_row;
      const int new_dist = std::abs(c_after.cur_sx - c_after.orig_sx) * site_w_ +
                           std::abs(new_row - c_after.orig_row) * site_h_;
      bool neighbor_shoved = false;
      for (size_t k = pending_before; k < pending_cells_.size(); ++k) {
        if (pending_cells_[k] != cid) {
          neighbor_shoved = true;
          break;
        }
      }
      if (!neighbor_shoved && new_dist < cur_dist && verifyTouchedSubrows()) {
        commitTx();
        ++pass_moves;
        ++rebounded;
      } else {
        rollbackTx();
      }
    }
    if (pass_moves == 0) break;
  }
  return rebounded;
}

}  // namespace ecc_placeopt::legalizer
