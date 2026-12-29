// Targeted unit tests for GP stability, continuation area accounting,
// inflation area floor, floating clock-pin safety, and odd-grid 2D DCT/IDCT.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/adjust_node_area/adjust_node_area.h>
#include <ecc_placeopt/ops/dct/dct2_fft2.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/place_obj.h>

#include <torch/cuda.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ecc_placeopt;
using namespace ecc_placeopt::flows;
using namespace ecc_placeopt::ops;

PlaceOptConfig makeBaseConfig(const std::filesystem::path& rdir,
                              bool enable_fillers = true,
                              double target_density = 0.70,
                              double stop_overflow = 0.10,
                              int64_t gamma_iters = 5,
                              int64_t lambda_iters = 2,
                              int64_t sub_iters = 2) {
  return parse_placeopt_config_json({
      {"place_io_engine", "ecc"},
      {"dtype", "float32"},
      {"sizing_parameterization", "logits"},
      {"placement_sizing_mode", "place_only"},
      {"gpu", 0},
      {"num_threads", 1},
      {"random_seed", 42},
      {"deterministic_flag", 1},
      {"with_sta", 0},
      {"global_place_flag", 1},
      {"legalize_flag", 0},
      {"detailed_place_flag", 0},
      {"enable_fillers", enable_fillers ? 1 : 0},
      {"random_center_init_flag", 0},
      {"init_loc_perc_x", 0.5},
      {"init_loc_perc_y", 0.5},
      {"gp_noise_ratio", 0.0},
      {"target_density", target_density},
      {"stop_overflow", stop_overflow},
      {"num_bins_x", 8},
      {"num_bins_y", 8},
      {"auto_adjust_bins", 0},
      {"unit_pin_capacity", 10.0},
      {"pin_density", 0.0},
      {"risa_weights", 0},
      {"ignore_net_degree", 100},
      {"ignore_net_weight", 10},
      {"max_net_weight", 100.0},
      {"zero_clock_net_weight_flag", 0},
      {"macro_halo_x", 0.0},
      {"macro_halo_y", 0.0},
      {"macro_pin_halo_x", 0.0},
      {"macro_pin_halo_y", 0.0},
      {"cell_padding_x", 0.0},
      {"bndry_padding_x", 0.0},
      {"bndry_padding_y", 0.0},
      {"shift_factor", {0.0, 0.0}},
      {"scale_factor", 0.0},
      {"route_info_input", ""},
      {"overflow_reference_mode", "initial"},
      {"routability_opt_flag", 0},
      {"l_shape_routability_flag", 0},
      {"timing_opt_enabled", 0},
      {"wirelength", "weighted_average"},
      {"gamma", 4.0},
      {"density_weight", 8e-5},
      {"RePlAce_ref_hpwl", 350000.0},
      {"RePlAce_LOWER_PCOF", 0.95},
      {"RePlAce_UPPER_PCOF", 1.05},
      {"RePlAce_SKIP_ENERGY_FLAG", 0},
      {"quad_penalty_coeff", 2000},
      {"use_bb", 1},
      {"plot_flag", 0},
      {"global_place_stages", {
          {{"num_bins_x", 8},
           {"num_bins_y", 8},
           {"iteration", gamma_iters},
           {"learning_rate", 0.01},
           {"learning_rate_decay", 1.0},
           {"wirelength", "weighted_average"},
           {"optimizer", "nesterov"},
           {"Llambda_density_weight_iteration", lambda_iters},
           {"Lsub_iteration", sub_iters}},
      }},
      {"result_dir", rdir.string()},
      {"base_design_name", "gp_p0_test"},
  });
}

python_interface::PlaceDB makeSyntheticCircuit(int num_cells,
                                               int cell_w,
                                               int cell_h,
                                               int die_w,
                                               int die_h,
                                               bool overlapped_center = false) {
  python_interface::PlaceDB g;
  g.dbu = 1000;
  g.xl = 0;
  g.yl = 0;
  g.xh = die_w;
  g.yh = die_h;
  g.row_height = cell_h;
  g.site_width = 200;
  g.total_space_area = static_cast<double>(die_w) * static_cast<double>(die_h);
  for (int y = 0; y < die_h; y += cell_h) g.rows.push_back({0, y, die_w, y + cell_h});

  g.num_nodes = num_cells + 2;
  g.num_terminals = 0;
  g.num_terminal_NIs = 2;
  g.num_movable_pins = 2 * num_cells;

  g.node_names.reserve(static_cast<size_t>(g.num_nodes));
  g.node_master_names.reserve(static_cast<size_t>(g.num_nodes));
  g.node_x.reserve(static_cast<size_t>(g.num_nodes));
  g.node_y.reserve(static_cast<size_t>(g.num_nodes));
  g.node_size_x.reserve(static_cast<size_t>(g.num_nodes));
  g.node_size_y.reserve(static_cast<size_t>(g.num_nodes));
  g.node_orient.assign(static_cast<size_t>(g.num_nodes), "R0");
  g.node_is_hard_macro.assign(static_cast<size_t>(g.num_nodes), false);
  g.macro_writeback_candidate.assign(static_cast<size_t>(g.num_nodes), false);

  for (int i = 0; i < num_cells; ++i) {
    g.node_names.push_back("u" + std::to_string(i));
    g.node_master_names.push_back("CELL_A");
    if (overlapped_center) {
      g.node_x.push_back(die_w / 2 - cell_w / 2 + (i - 1) * 350);
      g.node_y.push_back(die_h / 2 - cell_h / 2 + ((i % 2) ? 250 : -200));
    } else {
      const int cols = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(num_cells)))));
      const int row = i / cols;
      const int col = i % cols;
      g.node_x.push_back(std::min(die_w - cell_w, (col * (die_w - cell_w)) / std::max(1, cols)));
      g.node_y.push_back(std::min(die_h - cell_h, (row * (die_h - cell_h)) / std::max(1, cols)));
    }
    g.node_size_x.push_back(cell_w);
    g.node_size_y.push_back(cell_h);
    g.node2orig_node_map.push_back(i);
  }
  g.node_names.push_back("IN");
  g.node_names.push_back("OUT");
  g.node_master_names.push_back("PI");
  g.node_master_names.push_back("PO");
  g.node_x.push_back(0);
  g.node_x.push_back(die_w);
  g.node_y.push_back(die_h / 2);
  g.node_y.push_back(die_h / 2);
  g.node_size_x.push_back(0);
  g.node_size_x.push_back(0);
  g.node_size_y.push_back(0);
  g.node_size_y.push_back(0);
  g.node2orig_node_map.push_back(num_cells);
  g.node2orig_node_map.push_back(num_cells + 1);

  // Chain: IN -> u0 -> u1 -> ... -> u_{n-1} -> OUT
  const int num_nets = num_cells + 1;
  g.net2pin_map.resize(static_cast<size_t>(num_nets));
  g.node2pin_map.resize(static_cast<size_t>(g.num_nodes));
  g.net_weights.assign(static_cast<size_t>(num_nets), 1.0f);
  for (int n = 0; n < num_nets; ++n) g.net_names.push_back("n" + std::to_string(n));

  int pin_id = 0;
  for (int i = 0; i < num_cells; ++i) {
    // input pin on net i
    g.pin_names.push_back("u" + std::to_string(i) + ":A");
    g.pin_direct.push_back("INPUT");
    g.pin_offset_x.push_back(0);
    g.pin_offset_y.push_back(0);
    g.pin2node_map.push_back(i);
    g.pin2net_map.push_back(i);
    g.net2pin_map[static_cast<size_t>(i)].push_back(pin_id);
    g.node2pin_map[static_cast<size_t>(i)].push_back(pin_id);
    ++pin_id;

    // output pin on net i+1
    g.pin_names.push_back("u" + std::to_string(i) + ":Y");
    g.pin_direct.push_back("OUTPUT");
    g.pin_offset_x.push_back(0);
    g.pin_offset_y.push_back(0);
    g.pin2node_map.push_back(i);
    g.pin2net_map.push_back(i + 1);
    g.net2pin_map[static_cast<size_t>(i + 1)].push_back(pin_id);
    g.node2pin_map[static_cast<size_t>(i)].push_back(pin_id);
    ++pin_id;
  }
  // IN pin on net 0
  g.pin_names.push_back("IN:P");
  g.pin_direct.push_back("OUTPUT");
  g.pin_offset_x.push_back(0);
  g.pin_offset_y.push_back(0);
  g.pin2node_map.push_back(num_cells);
  g.pin2net_map.push_back(0);
  g.net2pin_map[0].push_back(pin_id);
  g.node2pin_map[static_cast<size_t>(num_cells)].push_back(pin_id);
  ++pin_id;

  // OUT pin on net num_cells
  g.pin_names.push_back("OUT:P");
  g.pin_direct.push_back("INPUT");
  g.pin_offset_x.push_back(0);
  g.pin_offset_y.push_back(0);
  g.pin2node_map.push_back(num_cells + 1);
  g.pin2net_map.push_back(num_cells);
  g.net2pin_map[static_cast<size_t>(num_cells)].push_back(pin_id);
  g.node2pin_map[static_cast<size_t>(num_cells + 1)].push_back(pin_id);
  ++pin_id;

  g.flat_net2pin_start_map.push_back(0);
  for (const auto& pins : g.net2pin_map) {
    g.flat_net2pin_map.insert(g.flat_net2pin_map.end(), pins.begin(), pins.end());
    g.flat_net2pin_start_map.push_back(static_cast<int32_t>(g.flat_net2pin_map.size()));
  }
  g.flat_node2pin_start_map.push_back(0);
  for (const auto& pins : g.node2pin_map) {
    g.flat_node2pin_map.insert(g.flat_node2pin_map.end(), pins.begin(), pins.end());
    g.flat_node2pin_start_map.push_back(static_cast<int32_t>(g.flat_node2pin_map.size()));
  }
  return g;
}

// ---------------------------------------------------------------------------
// Direct double-precision reference formulas for 2D DCT2/IDCT2/IDCT_IDXST/IDXST_IDCT
// matching dct2_fft2's exact normalization conventions.
// ---------------------------------------------------------------------------

double ref_dct2_entry(const std::vector<double>& x, int64_t M, int64_t N, int64_t u, int64_t v) {
  double sum = 0.0;
  for (int64_t m = 0; m < M; ++m) {
    const double cm = std::cos(M_PI * static_cast<double>(u) * (static_cast<double>(m) + 0.5) / static_cast<double>(M));
    for (int64_t n = 0; n < N; ++n) {
      const double cn = std::cos(M_PI * static_cast<double>(v) * (static_cast<double>(n) + 0.5) / static_cast<double>(N));
      sum += x[static_cast<size_t>(m * N + n)] * cm * cn;
    }
  }
  return sum * (4.0 / static_cast<double>(M * N));
}

double ref_idct2_entry(const std::vector<double>& X, int64_t M, int64_t N, int64_t m, int64_t n) {
  double sum = 0.0;
  for (int64_t u = 0; u < M; ++u) {
    const double au = (u == 0) ? 1.0 : 2.0;
    const double cm = std::cos(M_PI * static_cast<double>(u) * (static_cast<double>(m) + 0.5) / static_cast<double>(M));
    for (int64_t v = 0; v < N; ++v) {
      const double av = (v == 0) ? 1.0 : 2.0;
      const double cn = std::cos(M_PI * static_cast<double>(v) * (static_cast<double>(n) + 0.5) / static_cast<double>(N));
      sum += au * av * X[static_cast<size_t>(u * N + v)] * cm * cn;
    }
  }
  return sum;
}

double ref_idct_idxst_entry(const std::vector<double>& X, int64_t M, int64_t N, int64_t m, int64_t n) {
  double sum = 0.0;
  for (int64_t u = 0; u < M; ++u) {
    const double au = (u == 0) ? 1.0 : 2.0;
    const double cm = std::cos(M_PI * static_cast<double>(u) * (static_cast<double>(m) + 0.5) / static_cast<double>(M));
    for (int64_t v = 1; v < N; ++v) {
      const double sn = std::sin(M_PI * static_cast<double>(v) * (static_cast<double>(n) + 0.5) / static_cast<double>(N));
      sum += au * 2.0 * X[static_cast<size_t>(u * N + v)] * cm * sn;
    }
  }
  return sum;
}

double ref_idxst_idct_entry(const std::vector<double>& X, int64_t M, int64_t N, int64_t m, int64_t n) {
  double sum = 0.0;
  for (int64_t u = 1; u < M; ++u) {
    const double sm = std::sin(M_PI * static_cast<double>(u) * (static_cast<double>(m) + 0.5) / static_cast<double>(M));
    for (int64_t v = 0; v < N; ++v) {
      const double av = (v == 0) ? 1.0 : 2.0;
      const double cn = std::cos(M_PI * static_cast<double>(v) * (static_cast<double>(n) + 0.5) / static_cast<double>(N));
      sum += 2.0 * av * X[static_cast<size_t>(u * N + v)] * sm * cn;
    }
  }
  return sum;
}

std::vector<double> to_double_vec(const torch::Tensor& t) {
  auto c = t.detach().cpu().to(torch::kFloat64).contiguous();
  const double* p = c.data_ptr<double>();
  return std::vector<double>(p, p + c.numel());
}

void test_po_gp_01_divergence_rollback(const std::filesystem::path& rdir) {
  // 1a. Snapshot rollback helper guards: valid, undefined, mismatched size, non-finite.
  {
    auto pos = torch::tensor({10.0f, 20.0f, 30.0f, 40.0f}, torch::kFloat32).requires_grad_(true);
    auto best = torch::tensor({1.5f, 2.5f, 3.5f, 4.5f}, torch::kFloat32);
    TORCH_CHECK(rollback_pos_to_best_snapshot(pos, best), "valid best_pos must restore pos");
    TORCH_CHECK(torch::equal(pos.detach(), best), "pos must equal best_pos bit-for-bit");

    auto saved = pos.detach().clone();
    TORCH_CHECK(!rollback_pos_to_best_snapshot(pos, torch::Tensor()), "undefined best_pos must return false");
    TORCH_CHECK(torch::equal(pos.detach(), saved), "undefined best_pos must leave pos untouched");

    auto wrong_size = torch::tensor({1.0f, 2.0f}, torch::kFloat32);
    TORCH_CHECK(!rollback_pos_to_best_snapshot(pos, wrong_size), "mismatched best_pos must return false");
    TORCH_CHECK(torch::equal(pos.detach(), saved), "mismatched best_pos must leave pos untouched");

    auto nan_best = best.clone();
    nan_best[2] = std::numeric_limits<float>::quiet_NaN();
    TORCH_CHECK(!rollback_pos_to_best_snapshot(pos, nan_best), "non-finite best_pos must return false");
    TORCH_CHECK(torch::equal(pos.detach(), saved), "non-finite best_pos must leave pos untouched");
  }

  // 1b. End-to-end GP divergence rollback: force overflow plateau inside
  // (1.1 * stop_overflow, 4.0 * stop_overflow) so NonLinearPlace::global_place
  // triggers divergence rollback and exits IMMEDIATELY without running a
  // post-rollback descent step that would corrupt pos with diverged momentum.
  {
    auto cfg = makeBaseConfig(rdir / "gp01_div", /*enable_fillers=*/false,
                              /*target_density=*/0.70, /*stop_overflow=*/0.05,
                              /*gamma_iters=*/100, /*lambda_iters=*/1, /*sub_iters=*/1);
    cfg.gp.density_weight = 10.0;
    cfg.gp.replace_lower_pcof = 1.05;
    cfg.gp.replace_upper_pcof = 1.15;
    cfg.gp.stages[0].learning_rate = 0.05;
    // 4 cells (6000x4000 each) in a 20000x20000 die with target_density=0.70,
    // stop_overflow=0.05: single-cell corner bin density ~0.80 keeps overflow
    // plateaued near ~0.10..0.14 (inside (1.1*0.05, 4.0*0.05)) while strong
    // density_weight pushes HPWL > best_hpwl * (1 + 1.2 * overflow), triggering rollback.
    auto g = makeSyntheticCircuit(/*num_cells=*/4, /*cell_w=*/6000, /*cell_h=*/4000,
                                  /*die_w=*/20000, /*die_h=*/20000, /*overlapped_center=*/true);
    g.node_x[4] = 9500; g.node_y[4] = 9500;
    g.node_x[5] = 10500; g.node_y[5] = 10500;
    for (auto& w : g.net_weights) w = 1.0f;
    MacroPlaceDB db;
    db.init_db(cfg, g, nullptr);
    NonLinearPlace placer(cfg, db);

    torch::Tensor best_seen_pos;
    double best_seen_overflow = std::numeric_limits<double>::infinity();
    int64_t hook_calls = 0;
    placer.iteration_hook = [&](const EvalMetrics& m, const torch::Tensor& p,
                                const NesterovAcceleratedGradientOptimizer&) {
      ++hook_calls;
      const double ov = m.overflow[-1].item<double>();
      if (ov < best_seen_overflow) {
        best_seen_overflow = ov;
        best_seen_pos = p.detach().clone();
      }
    };

    auto metrics = placer.global_place(cfg, db);
    TORCH_CHECK(!metrics.empty() && best_seen_pos.defined(), "expected GP metrics and best_pos snapshot");
    // Must stop early well before 100 iterations once 50-step divergence triggers rollback.
    TORCH_CHECK(hook_calls < 95, "expected divergence rollback early stop, got hook_calls=", hook_calls);
    // Final pos must match best_seen_pos bit-for-bit (no post-rollback descent step!).
    TORCH_CHECK(torch::equal(placer.pos.detach(), best_seen_pos),
                "PO-GP-01 regression: post-rollback descent step overwrote rolled-back best_pos");
    // Trailing metric reflects rolled-back best overflow.
    TORCH_CHECK(std::abs(metrics.back()->overflow[-1].item<double>() - best_seen_overflow) < 1e-6,
                "trailing metric must match rolled-back best snapshot");
  }

  // 1c. Normal even-grid GP convergence remains finite and healthy.
  {
    auto cfg = makeBaseConfig(rdir / "gp01_normal", /*enable_fillers=*/true,
                              /*target_density=*/0.70, /*stop_overflow=*/0.10,
                              /*gamma_iters=*/10, /*lambda_iters=*/2, /*sub_iters=*/2);
    auto g = makeSyntheticCircuit(4, 2000, 1000, 20000, 20000, false);
    MacroPlaceDB db;
    db.init_db(cfg, g, nullptr);
    NonLinearPlace placer(cfg, db);
    auto metrics = placer.global_place(cfg, db);
    TORCH_CHECK(!metrics.empty(), "normal GP produced no metrics");
    TORCH_CHECK(torch::isfinite(placer.pos).all().item<bool>(), "normal GP produced non-finite positions");
  }
}

void test_po_gp_02_restore_inflated_geometry_fillers(const std::filesystem::path& rdir) {
  // With fillers enabled, restore_inflated_geometry must rescale fillers instead
  // of double-counting inflation bloat into target_density > 1.0.
  auto g = makeSyntheticCircuit(4, 2000, 1000, 20000, 20000, false);

  // 2a. Moderate inflation (movable -> 50% of cap, initial target_density = 0.70):
  // fillers absorb the bloat so total occupancy stays at 0.70 and filler centers are preserved.
  {
    auto cfg = makeBaseConfig(rdir / "gp02_mod", /*enable_fillers=*/true, /*target_density=*/0.70);
    MacroPlaceDB db;
    db.init_db(cfg, g, nullptr);
    TORCH_CHECK(db.num_filler_nodes > 0, "expected filler nodes to be enabled");
    NonLinearPlace placer(cfg, db);
    auto& dc = *placer.data_collections;
    dc.geom.original_node_size_x = dc.geom.node_size_x.detach().clone();
    dc.geom.original_node_size_y = dc.geom.node_size_y.detach().clone();
    dc.geom.original_pin_offset_x = dc.geom.pin_offset_x.detach().clone();
    dc.geom.original_pin_offset_y = dc.geom.pin_offset_y.detach().clone();

    const int64_t nn = db.num_nodes();
    const int64_t nf = db.num_filler_nodes;
    const int64_t nm = db.num_movable_nodes();
    const auto filler_cx_before =
        (placer.pos.detach().slice(0, nn - nf, nn) + dc.geom.node_size_x.slice(0, nn - nf, nn) * 0.5).clone();
    const auto filler_cy_before =
        (placer.pos.detach().slice(0, 2 * nn - nf, 2 * nn) + dc.geom.node_size_y.slice(0, nn - nf, nn) * 0.5).clone();

    const double cap = std::max(db.area() - db.total_fixed_node_area, db.total_space_area);
    const auto before = capture_area(dc, db, 0.0, cap);
    TORCH_CHECK(before.filler > 0.0, "expected positive initial filler area");

    const double side = std::sqrt(0.50 * cap / static_cast<double>(nm));
    MidplaceSchedule sched;
    for (int64_t i = 0; i < nm; ++i) {
      sched.inflated_movable_sizes[db.node_names[static_cast<size_t>(i)]] = {side, side};
    }
    const auto rep = sched.restore_inflated_geometry(placer, db, nullptr);
    TORCH_CHECK(rep.value("restored_inflated_nodes", int64_t{0}) == nm);

    const auto after = capture_area(dc, db, 0.0, cap);
    TORCH_CHECK(after.movable + after.filler <= cap + 1e-4, "movable + filler must not exceed capacity");
    TORCH_CHECK(after.filler < before.filler, "fillers must shrink to absorb restored inflation bloat");
    TORCH_CHECK(std::abs(db.total_filler_node_area - after.filler) < 1e-2,
                "placedb.total_filler_node_area must match rescaled filler tensor sum");
    TORCH_CHECK(dc.geom.target_density.item<double>() <= 1.0,
                "target_density must never exceed 1.0");
    TORCH_CHECK(std::abs(dc.geom.target_density.item<double>() - 0.70) < 1e-3,
                "target_density should stay at 0.70 when fillers absorb inflation bloat");
    TORCH_CHECK(torch::allclose(dc.geom.node_areas, dc.geom.node_size_x * dc.geom.node_size_y, 1e-4, 1e-3),
                "node_areas must be synchronized with rescaled filler sizes");

    const auto filler_cx_after =
        placer.pos.detach().slice(0, nn - nf, nn) + dc.geom.node_size_x.slice(0, nn - nf, nn) * 0.5;
    const auto filler_cy_after =
        placer.pos.detach().slice(0, 2 * nn - nf, 2 * nn) + dc.geom.node_size_y.slice(0, nn - nf, nn) * 0.5;
    TORCH_CHECK(torch::allclose(filler_cx_before, filler_cx_after, 1e-4, 1e-3),
                "filler X centers must be preserved");
    TORCH_CHECK(torch::allclose(filler_cy_before, filler_cy_after, 1e-4, 1e-3),
                "filler Y centers must be preserved");
  }

  // 2b. Heavy inflation (movable -> 85% of cap, initial target_density = 0.70):
  // fillers must drop to 0 and target_density must become 0.85 (NOT 0.85 + 0.65 = 1.50!).
  {
    auto cfg = makeBaseConfig(rdir / "gp02_heavy", /*enable_fillers=*/true, /*target_density=*/0.70);
    MacroPlaceDB db;
    db.init_db(cfg, g, nullptr);
    NonLinearPlace placer(cfg, db);
    auto& dc = *placer.data_collections;
    dc.geom.original_node_size_x = dc.geom.node_size_x.detach().clone();
    dc.geom.original_node_size_y = dc.geom.node_size_y.detach().clone();
    dc.geom.original_pin_offset_x = dc.geom.pin_offset_x.detach().clone();
    dc.geom.original_pin_offset_y = dc.geom.pin_offset_y.detach().clone();

    const int64_t nm = db.num_movable_nodes();
    const double cap = std::max(db.area() - db.total_fixed_node_area, db.total_space_area);
    const double side = std::sqrt(0.85 * cap / static_cast<double>(nm));
    MidplaceSchedule sched;
    for (int64_t i = 0; i < nm; ++i) {
      sched.inflated_movable_sizes[db.node_names[static_cast<size_t>(i)]] = {side, side};
    }
    const auto rep = sched.restore_inflated_geometry(placer, db, nullptr);
    TORCH_CHECK(rep.value("restored_inflated_nodes", int64_t{0}) == nm);

    const auto after = capture_area(dc, db, 0.0, cap);
    TORCH_CHECK(after.filler <= 1e-3, "fillers must be fully consumed when movable > initial target_density");
    TORCH_CHECK(db.total_filler_node_area <= 1e-3, "placedb.total_filler_node_area must be 0");
    TORCH_CHECK(dc.geom.target_density.item<double>() <= 1.0, "target_density must stay <= 1.0");
    TORCH_CHECK(std::abs(dc.geom.target_density.item<double>() - 0.85) < 1e-3,
                "target_density should be 0.85, got ", dc.geom.target_density.item<double>());
  }
}

void test_po_gp_03_physical_area_floor_and_bloat_clamp(const std::filesystem::path& rdir) {
  // 3a. AdjustNodeArea cold-to-hot redistribution must NEVER deflate uninflated cells
  // below their physical LEF original_node_area across multiple rounds.
  {
    const int64_t nm = 4;
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    // 2x2 routing grid over [0, 200] x [0, 200] (100x100 bins) so each ~98x98 cell
    // stays strictly inside its own bin without straddling the x=100 hot/cold border.
    // 4 cells each 98x98 = 9604 -> total movable = 38416 (96.04% of 40000).
    // Cell 0 & 1 sit strictly in cold bins (route_map = 0.85); Cell 2 & 3 in hot bins (1.60).
    auto pos = torch::tensor({1.0f, 1.0f, 101.0f, 101.0f,
                              1.0f, 101.0f, 1.0f, 101.0f}, opts);
    auto orig_sx = torch::tensor({98.0f, 98.0f, 98.0f, 98.0f}, opts);
    auto orig_sy = torch::tensor({98.0f, 98.0f, 98.0f, 98.0f}, opts);
    auto orig_area = orig_sx * orig_sy;

    auto sx = orig_sx.clone();
    auto sy = orig_sy.clone();
    auto pin_ox = torch::zeros({4}, opts);
    auto pin_oy = torch::zeros({4}, opts);
    auto td = torch::tensor({0.9604f}, opts);
    // route_map[bin_x, bin_y]: x=0 is cold (0.85), x=1 is hot (1.60)
    auto route_map = torch::tensor({{0.85f, 0.85f}, {1.60f, 1.60f}}, opts);

    AdjustNodeArea::Options o;
    o.flat_node2pin_map = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    o.flat_node2pin_start_map = torch::tensor({0, 1, 2, 3, 4}, torch::kInt32);
    o.pin_weights = torch::ones({4}, opts);
    o.original_node_area = orig_area.clone();
    o.xl = 0.0;
    o.yl = 0.0;
    o.xh = 200.0;
    o.yh = 200.0;
    o.num_movable_nodes = nm;
    o.num_filler_nodes = 0;
    o.route_num_bins_x = 2;
    o.route_num_bins_y = 2;
    o.pin_num_bins_x = 2;
    o.pin_num_bins_y = 2;
    o.total_place_area = 40000.0;
    o.total_whitespace_area = 40000.0 - 38416.0;
    o.max_route_opt_adjust_rate = 2.0;
    o.route_opt_adjust_exponent = 2.0;
    o.inflation_area_budget_ratio = 0.1;
    o.area_adjust_stop_ratio = 0.01;
    o.route_area_adjust_stop_ratio = 0.01;

    AdjustNodeArea op(o);
    for (int round = 0; round < 3; ++round) {
      op.forward(pos, sx, sy, pin_ox, pin_oy, td, route_map, torch::Tensor(),
                 std::nullopt, torch::Tensor(), orig_area);
      auto cur_area = sx * sy;
      for (int64_t i = 0; i < nm; ++i) {
        TORCH_CHECK(cur_area[i].item<double>() >= orig_area[i].item<double>() - 1e-2,
                    "PO-GP-03 regression: cell ", i, " shrank below physical LEF area in round ", round,
                    " (cur=", cur_area[i].item<double>(), " < orig=", orig_area[i].item<double>(), ")");
      }
      TORCH_CHECK(cur_area.sum().item<double>() <= 0.988 * o.total_place_area + 1e-1,
                  "total movable area exceeded 0.988 capacity cap");
    }

    // 3b. Previously inflated cold cell CAN deflate surplus virtual area down to (not below) orig_area
    // and transfer that area to hot cells while keeping uninflated cold cells at orig_area.
    auto orig_area2 = torch::tensor({9000.0f, 9600.0f, 9600.0f, 9600.0f}, opts);
    // Cell 0 was previously inflated from 9000 -> 9604 (+604 surplus, 98x98 strictly inside cold bin (0,0));
    // total movable = 38404 vs total_place_area = 38880 (0.988 * 38880 = 38413.44 -> whitespace exhausted!).
    auto sx2 = torch::tensor({98.0f, std::sqrt(9600.0f), std::sqrt(9600.0f), std::sqrt(9600.0f)}, opts);
    auto sy2 = sx2.clone();
    auto pos2 = pos.clone();
    auto pin_ox2 = torch::zeros({4}, opts);
    auto pin_oy2 = torch::zeros({4}, opts);
    auto td2 = torch::tensor({0.988f}, opts);
    o.original_node_area = orig_area2.clone();
    o.total_place_area = 38880.0;
    o.total_whitespace_area = 38880.0 - 38404.0;
    AdjustNodeArea op2(o);
    auto [adj_area, adj_route, adj_pin] = op2.forward(
        pos2, sx2, sy2, pin_ox2, pin_oy2, td2, route_map, torch::Tensor(),
        std::nullopt, torch::Tensor(), orig_area2);
    (void)adj_route;
    (void)adj_pin;
    TORCH_CHECK(adj_area, "expected cold-to-hot redistribution from previously inflated cell 0");
    auto cur_area2 = sx2 * sy2;
    TORCH_CHECK(cur_area2[0].item<double>() < 9604.0 - 1.0,
                "previously inflated cold cell 0 should shed surplus virtual area");
    TORCH_CHECK(cur_area2[0].item<double>() >= orig_area2[0].item<double>() - 1e-1,
                "deflated cold cell 0 must stay >= physical LEF area");
    TORCH_CHECK(cur_area2[0].item<double>() >= 0.85 * 9604.0 - 1e-1,
                "deflated cold cell 0 must stay >= 0.85 * old_area");
    TORCH_CHECK(std::abs(cur_area2[1].item<double>() - orig_area2[1].item<double>()) < 1e-1,
                "uninflated cold cell 1 must NOT shrink below physical LEF area");
    TORCH_CHECK(cur_area2[2].item<double>() > 9600.0 + 1.0 && cur_area2[3].item<double>() > 9600.0 + 1.0,
                "hot cells 2 and 3 should receive redistributed virtual area");
    TORCH_CHECK(cur_area2.sum().item<double>() <= 0.988 * o.total_place_area + 1.0,
                "redistribution must conserve total movable area under 0.988 cap");
  }

  // 3c. MidplaceSchedule::restore_inflated_geometry must proportionally scale down
  // restored bloat (instead of throwing) when midplace ECO area growth leaves
  // insufficient headroom under 0.988 * capacity.
  {
    // 4 cells each 9500 x 9500 in 20000 x 20000 die -> 90.25% initial physical utilization.
    auto g = makeSyntheticCircuit(4, 9500, 9500, 20000, 20000, false);
    auto cfg = makeBaseConfig(rdir / "gp03_clamp", /*enable_fillers=*/true, /*target_density=*/0.95);
    MacroPlaceDB db;
    db.init_db(cfg, g, nullptr);
    NonLinearPlace placer(cfg, db);
    auto& dc = *placer.data_collections;
    dc.geom.original_node_size_x = dc.geom.node_size_x.detach().clone();
    dc.geom.original_node_size_y = dc.geom.node_size_y.detach().clone();
    dc.geom.original_pin_offset_x = dc.geom.pin_offset_x.detach().clone();
    dc.geom.original_pin_offset_y = dc.geom.pin_offset_y.detach().clone();

    const int64_t nm = db.num_movable_nodes();
    const double cap = std::max(db.area() - db.total_fixed_node_area, db.total_space_area);
    // Request inflated sizes totaling 1.08 * cap (would crash !after.fits() without bloat scaling).
    const double req_side = std::sqrt(1.08 * cap / static_cast<double>(nm));
    MidplaceSchedule sched;
    for (int64_t i = 0; i < nm; ++i) {
      sched.inflated_movable_sizes[db.node_names[static_cast<size_t>(i)]] = {req_side, req_side};
    }

    const auto rep = sched.restore_inflated_geometry(placer, db, nullptr);
    const double scale = rep.value("bloat_scale", 1.0);
    TORCH_CHECK(scale > 0.0 && scale < 1.0, "expected proportional bloat scale in (0, 1), got ", scale);
    const auto after = capture_area(dc, db, 0.0, cap);
    TORCH_CHECK(after.fits(), "scaled restoration must satisfy after.fits()");
    TORCH_CHECK(after.movable <= 0.988 * cap + 1e-2,
                "scaled restoration must stay within 0.988 * capacity");
    TORCH_CHECK(after.movable + after.filler <= cap + 1e-2,
                "movable + filler must stay <= capacity");
    TORCH_CHECK(dc.geom.target_density.item<double>() <= 1.0,
                "target_density must stay <= 1.0");
    for (int64_t i = 0; i < nm; ++i) {
      TORCH_CHECK(dc.geom.node_size_x[i].item<double>() >= dc.geom.original_node_size_x[i].item<double>() - 1e-4,
                  "restored width must stay >= original width");
      TORCH_CHECK(dc.geom.node_size_y[i].item<double>() >= dc.geom.original_node_size_y[i].item<double>() - 1e-4,
                  "restored height must stay >= original height");
    }

    // Also verify when base movable area is already > 0.988 * cap (98.90% util): cleanly returns 0 without throwing.
    {
      auto g_full = makeSyntheticCircuit(4, 9945, 9945, 20000, 20000, false);
      auto cfg_full = makeBaseConfig(rdir / "gp03_full", /*enable_fillers=*/false, /*target_density=*/1.0);
      MacroPlaceDB db_full;
      db_full.init_db(cfg_full, g_full, nullptr);
      NonLinearPlace placer_full(cfg_full, db_full);
      auto& dc_full = *placer_full.data_collections;
      dc_full.geom.original_node_size_x = dc_full.geom.node_size_x.detach().clone();
      dc_full.geom.original_node_size_y = dc_full.geom.node_size_y.detach().clone();
      dc_full.geom.original_pin_offset_x = dc_full.geom.pin_offset_x.detach().clone();
      dc_full.geom.original_pin_offset_y = dc_full.geom.pin_offset_y.detach().clone();
      const auto rep_full = sched.restore_inflated_geometry(placer_full, db_full, nullptr);
      TORCH_CHECK(rep_full.value("restored_inflated_nodes", int64_t{-1}) == 0,
                  "must skip inflation restore cleanly when base utilization >= 0.988");
      TORCH_CHECK(rep_full.value("bloat_scale", -1.0) == 0.0,
                  "bloat_scale must be 0.0 when headroom is exhausted");
    }
  }
}

void test_po_gp_04_floating_clock_pins() {
  // 4a. With populated flat_net2pin_start_map (delegating to MacroPlaceDB::clock_net_ids()).
  {
    MacroPlaceDB db;
    db.net_names = {"clk_main", "data0", "clk_leaf"};
    db.clock_net_names = {"clk_main"};
    db.flat_net2pin_start_map = {0, 1, 2, 3};
    db.pin2net_map = {0, 1, -1, 2, -1};
    db.timing.emplace();
    db.timing->clock_pins.data = {-5, 2, 3, 4, 999};  // negative pin, floating (-1), valid (net 2), floating, OOB pin

    const auto names = collect_gpugr_clock_net_names(db);
    TORCH_CHECK(names == std::vector<std::string>({"clk_main", "clk_leaf"}),
                "collect_gpugr_clock_net_names must skip floating (-1) and OOB clock pins safely");
  }

  // 4b. With empty flat_net2pin_start_map (fallback branch) and out-of-range net id in pin2net_map.
  {
    MacroPlaceDB db;
    db.net_names = {"clk_main", "data0", "clk_leaf"};
    db.clock_net_names = {"clk_main"};
    db.pin2net_map = {-1, 99, 2};
    db.timing.emplace();
    db.timing->clock_pins.data = {-1, 0, 1, 2, 42};

    const auto names = collect_gpugr_clock_net_names(db);
    TORCH_CHECK(names == std::vector<std::string>({"clk_main", "clk_leaf"}),
                "fallback collect_gpugr_clock_net_names must guard negative and OOB net ids");
  }
}

void verify_dct_shape(int64_t M, int64_t N, torch::Dtype dtype, bool full_ref) {
  const double tol = (dtype == torch::kFloat64) ? 1e-10 : 5e-4;
  torch::manual_seed(12345 + M * 131 + N);
  auto x = torch::randn({M, N}, torch::TensorOptions().dtype(dtype));

  dct::DCT2 dct2;
  dct::IDCT2 idct2;
  dct::IDCT_IDXST idct_idxst;
  dct::IDXST_IDCT idxst_idct;

  auto y_dct = dct2.forward(x).clone();
  auto y_round = idct2.forward(y_dct).clone();
  auto y_idct = idct2.forward(x).clone();
  auto y_cs = idct_idxst.forward(x).clone();
  auto y_sc = idxst_idct.forward(x).clone();

  for (const auto& t : {y_dct, y_round, y_idct, y_cs, y_sc}) {
    TORCH_CHECK(t.sizes() == torch::IntArrayRef({M, N}), "output shape mismatch for ", M, "x", N);
    TORCH_CHECK(torch::isfinite(t).all().item<bool>(), "non-finite output detected for ", M, "x", N);
  }
  // Exact inverse relation for dct2_fft2's normalization: 0.25 * IDCT2(DCT2(x)) == x
  TORCH_CHECK(torch::allclose(y_round * 0.25, x, tol, tol),
              "DCT2/IDCT2 roundtrip mismatch for ", M, "x", N);

  const auto xv = to_double_vec(x);
  const auto dv = to_double_vec(y_dct);
  const auto iv = to_double_vec(y_idct);
  const auto csv = to_double_vec(y_cs);
  const auto scv = to_double_vec(y_sc);

  auto check_point = [&](int64_t r, int64_t c) {
    const size_t idx = static_cast<size_t>(r * N + c);
    const double r_d = ref_dct2_entry(xv, M, N, r, c);
    const double r_i = ref_idct2_entry(xv, M, N, r, c);
    const double r_cs = ref_idct_idxst_entry(xv, M, N, r, c);
    const double r_sc = ref_idxst_idct_entry(xv, M, N, r, c);
    const double scale_tol = (dtype == torch::kFloat64) ? 1e-9 : 2e-3;
    TORCH_CHECK(std::abs(dv[idx] - r_d) <= scale_tol * (1.0 + std::abs(r_d)),
                "DCT2 mismatch at (", r, ",", c, ") for ", M, "x", N, ": got ", dv[idx], " vs ref ", r_d);
    TORCH_CHECK(std::abs(iv[idx] - r_i) <= scale_tol * (1.0 + std::abs(r_i)),
                "IDCT2 mismatch at (", r, ",", c, ") for ", M, "x", N, ": got ", iv[idx], " vs ref ", r_i);
    TORCH_CHECK(std::abs(csv[idx] - r_cs) <= scale_tol * (1.0 + std::abs(r_cs)),
                "IDCT_IDXST mismatch at (", r, ",", c, ") for ", M, "x", N, ": got ", csv[idx], " vs ref ", r_cs);
    TORCH_CHECK(std::abs(scv[idx] - r_sc) <= scale_tol * (1.0 + std::abs(r_sc)),
                "IDXST_IDCT mismatch at (", r, ",", c, ") for ", M, "x", N, ": got ", scv[idx], " vs ref ", r_sc);
  };

  if (full_ref) {
    for (int64_t r = 0; r < M; ++r) {
      for (int64_t c = 0; c < N; ++c) check_point(r, c);
    }
  } else {
    // Check all 4 corners, center, and edge midpoints (including previously uninitialized corners!).
    const std::vector<int64_t> rows = {0, 1, M / 2, M - 2, M - 1};
    const std::vector<int64_t> cols = {0, 1, N / 2, N - 2, N - 1};
    for (int64_t r : rows) {
      if (r < 0 || r >= M) continue;
      for (int64_t c : cols) {
        if (c < 0 || c >= N) continue;
        check_point(r, c);
      }
    }
  }
}

void test_po_gp_07_odd_grid_dct() {
  // 7a. Full reference parity on oddxodd, evenxodd, oddxeven, 1xN, Nx1, and evenxeven grids.
  for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
    verify_dct_shape(1, 1, dtype, true);
    verify_dct_shape(1, 5, dtype, true);
    verify_dct_shape(5, 1, dtype, true);
    verify_dct_shape(7, 9, dtype, true);
    verify_dct_shape(8, 9, dtype, true);
    verify_dct_shape(9, 8, dtype, true);
    verify_dct_shape(8, 8, dtype, true);
    verify_dct_shape(16, 12, dtype, true);
    // Larger odd & mixed grids including 63x65 explicitly requested.
    verify_dct_shape(63, 65, dtype, false);
    verify_dct_shape(64, 65, dtype, false);
    verify_dct_shape(63, 64, dtype, false);
    verify_dct_shape(64, 64, dtype, false);
  }

  // 7b. Multi-threaded determinism & race-freedom on 63x65 across thread counts 1, 4, 8.
  {
    torch::manual_seed(2026);
    auto x64 = torch::randn({63, 65}, torch::kFloat64);
    auto x32 = x64.to(torch::kFloat32);

    torch::set_num_threads(1);
    dct::DCT2 dct_ref;
    dct::IDCT2 idct_ref;
    dct::IDCT_IDXST cs_ref;
    dct::IDXST_IDCT sc_ref;
    auto base_d64 = dct_ref.forward(x64).clone();
    auto base_i64 = idct_ref.forward(x64).clone();
    auto base_cs64 = cs_ref.forward(x64).clone();
    auto base_sc64 = sc_ref.forward(x64).clone();
    auto base_d32 = dct_ref.forward(x32).clone();

    for (int threads : {1, 4, 8}) {
      torch::set_num_threads(threads);
      for (int rep = 0; rep < 5; ++rep) {
        dct::DCT2 d;
        dct::IDCT2 i;
        dct::IDCT_IDXST cs;
        dct::IDXST_IDCT sc;
        auto cur_d64 = d.forward(x64).clone();
        auto cur_i64 = i.forward(x64).clone();
        auto cur_cs64 = cs.forward(x64).clone();
        auto cur_sc64 = sc.forward(x64).clone();
        auto cur_d32 = d.forward(x32).clone();
        TORCH_CHECK(torch::isfinite(cur_d64).all().item<bool>());
        TORCH_CHECK(torch::isfinite(cur_i64).all().item<bool>());
        TORCH_CHECK(torch::isfinite(cur_cs64).all().item<bool>());
        TORCH_CHECK(torch::isfinite(cur_sc64).all().item<bool>());
        TORCH_CHECK(torch::allclose(cur_d64, base_d64, 1e-12, 1e-12),
                    "multi-thread non-determinism in DCT2 63x65 (threads=", threads, ")");
        TORCH_CHECK(torch::allclose(cur_i64, base_i64, 1e-12, 1e-12),
                    "multi-thread non-determinism in IDCT2 63x65 (threads=", threads, ")");
        TORCH_CHECK(torch::allclose(cur_cs64, base_cs64, 1e-12, 1e-12),
                    "multi-thread non-determinism in IDCT_IDXST 63x65 (threads=", threads, ")");
        TORCH_CHECK(torch::allclose(cur_sc64, base_sc64, 1e-12, 1e-12),
                    "multi-thread non-determinism in IDXST_IDCT 63x65 (threads=", threads, ")");
        TORCH_CHECK(torch::allclose(cur_d32, base_d32, 1e-6, 1e-6),
                    "multi-thread non-determinism in float32 DCT2 63x65 (threads=", threads, ")");
      }
    }
    torch::set_num_threads(1);
  }

  // 7c. Dynamic shape resize reuse on the SAME module instance (prepare() shape check).
  {
    dct::DCT2 dct2;
    dct::IDCT2 idct2;
    dct::IDCT_IDXST cs;
    dct::IDXST_IDCT sc;
    const std::vector<std::pair<int64_t, int64_t>> shapes = {
        {4, 4}, {64, 64}, {63, 65}, {8, 10}, {1, 5}, {33, 17},
    };
    for (const auto& [M, N] : shapes) {
      auto x = torch::randn({M, N}, torch::kFloat64);
      auto y = dct2.forward(x).clone();
      auto r = idct2.forward(y).clone();
      auto y_cs = cs.forward(x).clone();
      auto y_sc = sc.forward(x).clone();
      TORCH_CHECK(y.sizes() == torch::IntArrayRef({M, N}));
      TORCH_CHECK(r.sizes() == torch::IntArrayRef({M, N}));
      TORCH_CHECK(y_cs.sizes() == torch::IntArrayRef({M, N}));
      TORCH_CHECK(y_sc.sizes() == torch::IntArrayRef({M, N}));
      TORCH_CHECK(torch::allclose(r * 0.25, x, 1e-10, 1e-10),
                  "resize reuse roundtrip failed on ", M, "x", N);
      TORCH_CHECK(torch::isfinite(y_cs).all().item<bool>() && torch::isfinite(y_sc).all().item<bool>());
    }
  }

  // 7d. Non-contiguous transposed input must succeed cleanly.
  {
    auto x = torch::randn({65, 63}, torch::kFloat64).transpose(0, 1);  // non-contiguous 63x65
    dct::DCT2 dct2;
    dct::IDCT2 idct2;
    auto y = dct2.forward(x).clone();
    auto r = idct2.forward(y).clone();
    TORCH_CHECK(torch::allclose(r * 0.25, x, 1e-10, 1e-10), "non-contiguous odd-grid roundtrip failed");
  }

  // 7e. Optional CUDA parity for odd-grid 63x65 when CUDA is available.
  if (torch::cuda::is_available()) {
    auto x_cpu = torch::randn({63, 65}, torch::kFloat64);
    auto x_gpu = x_cpu.cuda();
    dct::DCT2 d;
    dct::IDCT2 i;
    dct::IDCT_IDXST cs;
    dct::IDXST_IDCT sc;
    auto d_c = d.forward(x_cpu).clone(), d_g = d.forward(x_gpu).cpu().clone();
    auto i_c = i.forward(x_cpu).clone(), i_g = i.forward(x_gpu).cpu().clone();
    auto cs_c = cs.forward(x_cpu).clone(), cs_g = cs.forward(x_gpu).cpu().clone();
    auto sc_c = sc.forward(x_cpu).clone(), sc_g = sc.forward(x_gpu).cpu().clone();
    TORCH_CHECK(torch::allclose(d_c, d_g, 1e-9, 1e-9), "CUDA odd-grid DCT2 parity mismatch");
    TORCH_CHECK(torch::allclose(i_c, i_g, 1e-9, 1e-9), "CUDA odd-grid IDCT2 parity mismatch");
    TORCH_CHECK(torch::allclose(cs_c, cs_g, 1e-9, 1e-9), "CUDA odd-grid IDCT_IDXST parity mismatch");
    TORCH_CHECK(torch::allclose(sc_c, sc_g, 1e-9, 1e-9), "CUDA odd-grid IDXST_IDCT parity mismatch");
  }
}

}  // namespace

int main() {
  const auto rdir = std::filesystem::temp_directory_path() / "ecc_placeopt_test_gp_p0_fixes";
  std::filesystem::remove_all(rdir);
  std::filesystem::create_directories(rdir);

  test_po_gp_01_divergence_rollback(rdir);
  std::cout << "  [PASS] PO-GP-01 divergence rollback snapshot preservation\n";

  test_po_gp_02_restore_inflated_geometry_fillers(rdir);
  std::cout << "  [PASS] PO-GP-02 restore_inflated_geometry filler rescaling invariant\n";

  test_po_gp_03_physical_area_floor_and_bloat_clamp(rdir);
  std::cout << "  [PASS] PO-GP-03 physical LEF area floor and bloat scaling safety\n";

  test_po_gp_04_floating_clock_pins();
  std::cout << "  [PASS] PO-GP-04 floating clock pin safety\n";

  test_po_gp_07_odd_grid_dct();
  std::cout << "  [PASS] PO-GP-07 odd-grid DCT/IDCT parity, determinism, and resize safety\n";

  std::filesystem::remove_all(rdir);
  std::cout << "test_gp_p0_fixes PASSED\n";
  return 0;
}
