// SPDX-License-Identifier: MIT
// Incremental cluster-based Abacus legalizer for ECO sizing & buffering,
// natively backed by EccTools::ieco (ieco::DesignView / ieco::InstId).
#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::legalizer {

class IncrementalAbacus {
 public:
  IncrementalAbacus() = default;

  // Initialize subrow grid and cell clusters from an attached ieco::DesignView.
  // Supports fixed obstacles, macro halos, and placement blockages.
  // Returns false if the layout has unsupported geometry (regions, multi-row
  // movable cells, or non-uniform rows).
  bool init(ieco::DesignView& design,
            std::span<const ieco::InstId> protected_instances = {},
            unsigned right_pad_sites = 0);

  bool active() const { return active_; }
  unsigned rightPadSites() const { return static_cast<unsigned>(right_pad_sites_); }
  int siteWidth() const { return site_w_; }
  int siteHeight() const { return site_h_; }
  int numRows() const { return num_rows_; }
  int numSubrows() const { return static_cast<int>(subrows_.size()); }

  // Nested transaction stack synchronized with ieco::EcoTransaction.
  void beginTx();
  void commitTx();
  void rollbackTx();

  // Incremental ECO placement operations (O(touched cluster)):
  bool insertCell(ieco::InstId inst, int target_x_dbu, int target_y_dbu);
  bool resizeCell(ieco::InstId inst, int new_width_dbu);
  bool removeCell(ieco::InstId inst);
  bool moveCell(ieco::InstId inst, int target_x_dbu, int target_y_dbu);

  // GCell-preserving trial resize (port of ECC-Sizer IncrementalAbacus::tryResizeWithinGCell):
  // succeeds ONLY if neither `inst` nor any shoved neighbor crosses a GCell boundary.
  bool tryResizeWithinGCell(ieco::InstId inst, int new_width_dbu, int gcell_w_dbu,
                            int gcell_h_dbu);

  // Record t=0 baseline locations and perform zero-overlap L1 elastic origin rebound
  // (port of ECC-Sizer IncrementalAbacus::reboundTowardOrigin).
  void recordOriginLocations();
  uint32_t reboundTowardOrigin(int max_passes = 2);

  // Inspect cells currently queued to move before applyPendingToDb mutates DesignView.
  std::vector<ieco::InstId> pendingInsts() const;

  // Flush ONLY cells whose (x, y, orient, status) changed since the last flush
  // into ieco::DesignView (participates in any active EcoTransaction).
  unsigned applyPendingToDb(std::vector<ieco::InstId>* moved_insts = nullptr);

  void clearPending() { pending_cells_.clear(); }
  bool verifyLegal() const;
  /// O(|touched subrows|) legality check equivalent to `verifyLegal()` inside an active
  /// transaction (falls back to full `verifyLegal()` when outside a transaction or if the
  /// pre-transaction baseline was not verified legal).
  bool verifyTouchedSubrows() const;
  bool baseLegal() const { return base_legal_; }
  uint64_t fullVerifyCount() const { return full_verify_count_; }
  /// O(1) incremental movable standard-cell area matching `computeMovableStdCellAreaDbu2/Um2`
  /// (includes non-fixed core stdcells tracked as protected/dont_touch obstacles at init,
  /// excludes padding sites).
  double movableAreaDbu2() const;
  double movableAreaUm2() const;

  // Diagnostics & density-awareness queries for AreaRecovery / Clone / Move / Buffering.
  double subrowUtilization(ieco::InstId inst) const;
  double averageSubrowUtilization() const;
  double quantileSubrowUtilization(double quantile = 0.95) const;
  double localDensityAt(int x_dbu, int y_dbu, int half_w_dbu, int half_h_rows = 2) const;
  bool findLowDensityTarget(int target_x_dbu, int target_y_dbu, int cell_w_dbu,
                            int search_radius_dbu, double max_util, int& out_x_dbu,
                            int& out_y_dbu) const;

  struct PlacementFeasibility {
    bool wire_pass_ok = true;
    bool place_buf_ok = true;
    int snapped_x = 0;
    int snapped_y = 0;
    double local_density = 0.0;
  };
  PlacementFeasibility queryBufferSite(int x_dbu, int y_dbu, int cell_w_dbu,
                                       int search_radius_dbu,
                                       double max_local_density = 0.92) const;

  // For optional clock edits, keep alternatives until placement has succeeded.
  // Try whitespace before targets that require shifting existing cells.
  std::vector<ieco::PointDbu> bufferSiteCandidates(int x_dbu, int y_dbu, int cell_w_dbu,
                                                   int radius_dbu, double max_density) const;
  // The new instance exists in DesignView but has not yet been placed in Abacus.
  // Failed trials leave the current transaction (including pending moves) intact.
  bool insertBufferAtSite(ieco::InstId inst, std::span<const ieco::PointDbu> candidates,
                          double max_density, std::span<const ieco::InstId> prior_buffers = {});

  unsigned totalMovedCells() const { return total_moved_cells_; }
  double maxDisplacementDbu() const { return max_disp_dbu_; }

 private:
  struct CellRec {
    ieco::InstId inst = ieco::kInvalidId;
    int target_sx = 0;
    int target_row = 0;
    int orig_sx = 0;
    int orig_row = 0;
    bool has_origin = false;
    int sw = 0;
    int cur_subrow = -1;
    int cur_sx = 0;
    bool alive = false;
  };

  struct Cluster {
    int sx = 0;
    int sw = 0;
    double e = 0.0;
    double q = 0.0;
    int begin_idx = 0;
    int end_idx = 0;
  };

  struct Subrow {
    int id = 0;
    int row_idx = 0;
    int y_dbu = 0;
    ieco::Orient orient = ieco::Orient::kN;
    int sx_min = 0;
    int sx_max = 0;
    int used_sites = 0;
    std::vector<int> cells;
    std::vector<Cluster> clusters;
  };

  struct TxFrame {
    std::unordered_map<int, Subrow> saved_subrows;
    std::unordered_map<int, CellRec> saved_cells;
    std::vector<std::pair<ieco::InstId, int>> saved_inst_map;
    std::vector<int> saved_pending_cells;
    size_t orig_num_cells = 0;
    bool saved_overflow_failed = false;
    int64_t saved_tracked_movable_area_dbu2 = 0;
    bool saved_base_legal = false;
    uint64_t saved_mutation_seq = 0;
    uint64_t saved_verified_seq = 0;
  };

  void touchSubrow(int sr_id);
  void touchCell(int cid);
  void touchInstMap(ieco::InstId inst);
  void noteMutation() {
    ++mutation_seq_;
    if (tx_stack_.empty()) {
      base_legal_ = false;
      base_illegal_known_ = false;
    }
  }
  double placeCellInSubrow(int cid, int sr_id, bool is_trial, bool prefer_sparse);
  void detachCellFromSubrow(int cid);
  void collapseSubrowCells(int sr_id, bool record_pending);
  int selectBestSubrow(int cid, bool prefer_sparse, int preferred_sr = -1);
  bool verifySubrow(int sr_id) const;
  template <class Visitor>
  void visitBufferTargets(int x, int y, int width, int radius, double max_util,
                          bool include_fallback, Visitor visit) const;
  bool bufferDensityOk(ieco::InstId inst, double max_density) const;

  bool active_ = false;
  ieco::DesignView* design_ = nullptr;
  std::string site_name_;
  int site_w_ = 0;
  int site_h_ = 0;
  int base_x_ = 0;
  int base_y_ = 0;
  int num_rows_ = 0;
  int max_sites_ = 0;
  int right_pad_sites_ = 0;

  std::vector<Subrow> subrows_;
  std::vector<std::vector<int>> row_to_subrows_;
  std::vector<CellRec> cells_;
  std::unordered_map<ieco::InstId, int> inst_to_id_;
  std::vector<TxFrame> tx_stack_;
  std::vector<int> pending_cells_;
  bool overflow_failed_ = false;
  int64_t locked_movable_area_dbu2_ = 0;
  int64_t tracked_movable_area_dbu2_ = 0;
  mutable bool base_legal_ = false;
  mutable bool base_illegal_known_ = false;
  mutable uint64_t base_illegal_seq_ = 0;
  uint64_t mutation_seq_ = 1;
  mutable uint64_t verified_seq_ = 0;
  mutable uint64_t full_verify_count_ = 0;

  unsigned total_moved_cells_ = 0;
  double max_disp_dbu_ = 0.0;
};

}  // namespace ecc_placeopt::legalizer
