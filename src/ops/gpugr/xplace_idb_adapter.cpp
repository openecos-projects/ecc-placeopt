#include "xplace_idb_adapter.h"

#include <ecc_placeopt/ops/gpugr/xplace_router.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/runtime_profile.h>

#include "PlaceoptSession.h"

#include "common/db/Cell.h"
#include "common/db/Database.h"
#include "common/db/DesignRule.h"
#include "common/db/GCellGrid.h"
#include "common/db/Geometry.h"
#include "common/db/Layer.h"
#include "common/db/Net.h"
#include "common/db/Pin.h"
#include "common/db/Region.h"
#include "common/db/Row.h"
#include "common/db/SNet.h"
#include "common/db/Via.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ecc_placeopt::ops {

namespace {

std::string validate_token_str(std::string name) {
  name.erase(std::remove(name.begin(), name.end(), '\\'), name.end());
  name.erase(std::remove(name.begin(), name.end(), ' '), name.end());
  return name;
}

using ecc_placeopt_native::PlacementStatus;

bool is_flip_y_def_orient(int orient) { return orient == 2 || orient == 6; }

void sync_cell_placement_from_idb(db::Cell* cell, const ecc_placeopt_native::InstanceSnapshot& inst) {
  if (!cell) return;
  if (inst.status == PlacementStatus::kUnplaced) {
    cell->fixed(false);
    cell->unplace();
    return;
  }
  if (!inst.has_coordinate) return;
  cell->fixed(false);
  cell->place(inst.x, inst.y, inst.orient_def);
  const db::CellType* ctype = cell->ctype();
  const bool movable = inst.status == PlacementStatus::kPlaced && ctype &&
                       (ctype->cls == "CORE" || ctype->cls == "BLOCK");
  cell->fixed(!movable);
}

void sync_iopin_placement_from_idb(db::IOPin* iopin, const ecc_placeopt_native::IoPinSnapshot& pin) {
  if (!iopin) return;
  if (pin.is_port_exist || pin.is_special_or_pg) {
    if (!pin.ports.empty() && pin.ports.front().placed && pin.ports.front().has_coordinate) {
      const auto& port = pin.ports.front();
      iopin->x = port.x;
      iopin->y = port.y;
      iopin->_orient = port.orient_def;
    }
  } else if (pin.term_placed && pin.has_location) {
    iopin->x = pin.loc_x;
    iopin->y = pin.loc_y;
    iopin->_orient = pin.orient_def;
  }
}

// Keep the same IO-first pin order for initial construction and structural checks.
void collect_net_pins(db::Database& rawdb, const ecc_placeopt_native::RegularNetSnapshot& net,
                      std::vector<db::Pin*>& pins, bool mark_connected) {
  pins.clear();
  for (const auto& name : net.io_pin_names) {
    db::IOPin* iopin = rawdb.getIOPin(validate_token_str(name));
    if (!iopin || !iopin->pin) continue;
    if (mark_connected) iopin->is_connected = true;
    pins.push_back(iopin->pin);
  }
  for (const auto& [inst_name, pin_name] : net.inst_pins) {
    db::Cell* cell = rawdb.getCell(validate_token_str(inst_name));
    if (!cell) continue;
    db::Pin* pin = cell->pin(pin_name);
    if (!pin) continue;
    if (mark_connected) cell->is_connected = true;
    pins.push_back(pin);
  }
}

}  // namespace

bool has_active_idb_design() {
  return ecc_placeopt_native::hasActiveDesign();
}

namespace detail {

void populate_xplace_db_from_idb(db::Database& rawdb) {
  const auto snapshot = ecc_placeopt_native::queryRoutingResourceSnapshot();
  if (!snapshot.valid) {
    throw std::runtime_error("Cannot populate Xplace DB in memory: active iDB design/layout is null");
  }

  if (snapshot.dbu_per_micron > 0) rawdb.DBU_Micron = static_cast<double>(snapshot.dbu_per_micron);
  rawdb.designName = snapshot.design_name;
  if (snapshot.has_die) {
    rawdb.dieLX = snapshot.die.lx;
    rawdb.dieLY = snapshot.die.ly;
    rawdb.dieHX = snapshot.die.hx;
    rawdb.dieHY = snapshot.die.hy;
  }

  for (const auto& row : snapshot.rows) {
    rawdb.addRow(row.name, row.site_name, row.orig_x, row.orig_y, row.num_x, row.num_y,
                 row.orient_def, is_flip_y_def_orient(row.orient_def), row.step_x, row.step_y);
  }

  for (const auto& grid : snapshot.track_grids) {
    db::Track* track = rawdb.addTrack(grid.direction, grid.start, grid.count, grid.step);
    for (const auto& name : grid.layer_names) track->addLayer(name);
    for (const auto& name : grid.layer_names) {
      db::Layer* layer = rawdb.getLayer(name);
      if (!layer) continue;
      if (track->direction == 'x' || layer->direction == 'x' || layer->direction == track->direction) {
        layer->tracks.push_back(*track);
      } else {
        layer->nonPreferDirTracks.push_back(*track);
      }
    }
  }

  for (const auto& grid : snapshot.gcell_grids) {
    auto& gc = *rawdb.gcellgrid;
    (grid.is_x ? gc.numX : gc.numY).emplace_back(grid.num);
    (grid.is_x ? gc.stepX : gc.stepY).emplace_back(grid.step);
    (grid.is_x ? gc.startX : gc.startY).emplace_back(grid.start);
  }

  for (const auto& def : snapshot.vias) {
    if (rawdb.getViaType(def.name)) continue;
    db::ViaType* via = rawdb.addViaType(def.name, true);
    if (def.is_generate) {
      db::ViaRule& rule = via->rule;
      rule.hasViaRule = true;
      rule.name = def.rule_name;
      rule.cutSize = {def.cut_size_x, def.cut_size_y};
      rule.cutSpacing = {def.cut_spacing_x, def.cut_spacing_y};
      rule.botEnclosure = {def.bot_enclosure_x, def.bot_enclosure_y};
      rule.topEnclosure = {def.top_enclosure_x, def.top_enclosure_y};
      if (!def.bot_layer.empty()) rule.botLayer = rawdb.getLayer(def.bot_layer);
      if (!def.cut_layer.empty()) rule.cutLayer = rawdb.getLayer(def.cut_layer);
      if (!def.top_layer.empty()) rule.topLayer = rawdb.getLayer(def.top_layer);
      rule.numCutRows = def.cut_rows;
      rule.numCutCols = def.cut_cols;
    } else {
      for (const auto& [layer_name, rect] : def.fixed_rects) {
        if (auto* layer = rawdb.getLayer(layer_name)) {
          via->addRect(*layer, rect.lx, rect.ly, rect.hx, rect.hy);
        }
      }
    }
  }

  for (const auto& reg : snapshot.regions) {
    db::Region* region = rawdb.addRegion(validate_token_str(reg.name), reg.is_guide ? 'g' : 'f');
    for (const auto& rect : reg.rects) region->addRect(rect.lx, rect.ly, rect.hx, rect.hy);
  }

  rawdb.reserveCells(static_cast<int>(snapshot.instances.size()));
  for (const auto& inst : snapshot.instances) {
    db::CellType* ctype = rawdb.getCellType(inst.master_name);
    if (!ctype) {
      throw std::runtime_error("CellType missing from LEF in Xplace in-memory builder: " + inst.master_name);
    }
    const std::string cname = validate_token_str(inst.name);
    sync_cell_placement_from_idb(rawdb.addCell(cname, ctype), inst);
    if (!inst.region_name.empty()) {
      if (auto* region = rawdb.getRegion(validate_token_str(inst.region_name))) {
        region->members.emplace_back(cname);
      }
    }
  }

  for (const auto& pin : snapshot.io_pins) {
    db::IOPin* iopin = rawdb.addIOPin(validate_token_str(pin.pin_name), validate_token_str(pin.net_name),
                                     pin.xplace_direction);
    sync_iopin_placement_from_idb(iopin, pin);
    for (const auto& port : pin.ports) {
      for (const auto& [layer_name, rect] : port.shapes) {
        if (auto* layer = rawdb.getLayer(layer_name)) {
          iopin->type->addShape(*layer, rect.lx, rect.ly, rect.hx, rect.hy);
        }
      }
      if (pin.is_port_exist || pin.is_special_or_pg) break;
    }
  }

  for (const auto& [layer_name, rect] : snapshot.routing_blockages) {
    if (auto* layer = rawdb.getLayer(layer_name)) {
      rawdb.routeBlockages.emplace_back(*layer, rect.lx, rect.ly, rect.hx, rect.hy);
    }
  }
  for (const auto& rect : snapshot.placement_blockages) {
    rawdb.placeBlockages.emplace_back(rect.lx, rect.ly, rect.hx, rect.hy);
  }

  for (const auto& special : snapshot.special_nets) {
    db::SNet* snet = rawdb.addSNet(special.name);
    snet->type = special.type;
    for (const auto& shape : special.rects) {
      auto* layer = rawdb.getLayer(shape.layer_name);
      if (!layer) continue;
      const auto& rect = shape.rect;
      snet->addShape(*layer, rect.lx, rect.ly, rect.hx, rect.hy);
      if ((layer->rIndex == 0 || layer->rIndex == 1) && shape.is_horizontal_rail) {
        rawdb.powerNet->addRail(snet, rect.lx, rect.hx, shape.rail_y);
      }
    }
    for (const auto& via : special.vias) {
      if (auto* vt = rawdb.getViaType(via.via_name)) snet->addVia(vt, via.x, via.y);
    }
  }

  rawdb.reserveNets(static_cast<int>(snapshot.regular_nets.size()));
  std::vector<db::Pin*> net_pins;
  for (const auto& regular : snapshot.regular_nets) {
    collect_net_pins(rawdb, regular, net_pins, /*mark_connected=*/true);
    if (net_pins.empty()) continue;
    const std::string net_name = validate_token_str(regular.name);
    if (net_name == "VDD" || net_name == "VSS") continue;
    db::Net* net = rawdb.addNet(net_name, nullptr);
    net->_type = regular.connect_type;
    for (db::Pin* pin : net_pins) {
      pin->net = net;
      pin->is_connected = true;
      net->addPin(pin);
    }
    for (const auto& wire : regular.wires) {
      net->addWire(rawdb.getLayer(wire.layer_name), wire.fx, wire.fy, wire.fz, wire.tx, wire.ty, wire.tz);
    }
  }
}

static bool matches_snapshot(db::Database& rawdb, const ecc_placeopt_native::RoutingResourceSnapshot& snapshot,
                             bool require_same_masters) {
  if (!snapshot.valid || snapshot.instances.size() != rawdb.cells.size()) return false;

  // Verify instance existence and master-type compatibility before mutating rawdb.
  for (const auto& inst : snapshot.instances) {
    db::Cell* cell = rawdb.getCell(validate_token_str(inst.name));
    if (!cell) return false;
    const std::string& master_name = inst.master_name;
    if (!cell->ctype() || cell->ctype()->name != master_name) {
      if (require_same_masters) return false;
      db::CellType* new_ctype = rawdb.getCellType(master_name);
      if (!new_ctype) return false;
      for (db::Pin* old_pin : cell->pins()) {
        if (!old_pin || !old_pin->net || !old_pin->type) continue;
        const std::string& pname = old_pin->type->name();
        const bool has_pin = std::any_of(new_ctype->pins.begin(), new_ctype->pins.end(),
                                         [&](const db::PinType* pt) { return pt && pt->name() == pname; });
        if (!has_pin) return false;
      }
    }
  }

  if (snapshot.io_pins.size() != rawdb.iopins.size()) return false;
  for (const auto& pin : snapshot.io_pins) {
    if (!rawdb.getIOPin(validate_token_str(pin.pin_name))) return false;
  }

  size_t idb_net_count = 0;
  std::vector<db::Pin*> expected_pins;
  for (const auto& regular : snapshot.regular_nets) {
    const std::string net_name = validate_token_str(regular.name);
    if (net_name == "VDD" || net_name == "VSS") continue;
    collect_net_pins(rawdb, regular, expected_pins, /*mark_connected=*/false);
    if (expected_pins.empty()) continue;
    ++idb_net_count;
    db::Net* net = rawdb.getNet(net_name);
    if (!net || net->pins != expected_pins) return false;
  }
  return idb_net_count == rawdb.nets.size();
}

bool xplace_db_matches_idb(db::Database& rawdb, bool require_same_masters) {
  return matches_snapshot(rawdb, ecc_placeopt_native::queryRoutingResourceSnapshot(), require_same_masters);
}

bool sync_xplace_db_from_idb(db::Database& rawdb) {
  const auto snapshot = ecc_placeopt_native::queryRoutingResourceSnapshot();
  if (!matches_snapshot(rawdb, snapshot, /*require_same_masters=*/false)) return false;

  for (const auto& inst : snapshot.instances) {
    db::Cell* cell = rawdb.getCell(validate_token_str(inst.name));
    if (!cell->ctype() || cell->ctype()->name != inst.master_name) {
      cell->updateCellType(rawdb.getCellType(inst.master_name));
    }
    sync_cell_placement_from_idb(cell, inst);
  }
  for (const auto& pin : snapshot.io_pins) {
    sync_iopin_placement_from_idb(rawdb.getIOPin(validate_token_str(pin.pin_name)), pin);
  }
  return true;
}

}  // namespace detail

bool assign_placed_io_pins(const PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                           torch::Tensor& pos, int pass_id,
                           const torch::Tensor& pin_slack) {
  ECC_PLACEOPT_PROFILE_SCOPE("gp.assign_placed_io_pins");
  const int64_t num_term_ni = placedb.num_terminal_NIs;
  const int64_t num_phys = placedb.num_physical_nodes;
  const int64_t num_mov = placedb.num_movable_nodes();
  const int64_t num_nodes = placedb.num_nodes();
  if (num_term_ni < 4 || num_mov <= 0 || !pos.defined() || pos.numel() < 2 * num_nodes) return false;

  const auto snapshot = ecc_placeopt_native::queryRoutingResourceSnapshot();
  if (!snapshot.valid || !snapshot.has_die || snapshot.io_pins.empty()) return false;

  const auto t0 = std::chrono::steady_clock::now();
  const double d_xl = snapshot.die.lx;
  const double d_yl = snapshot.die.ly;
  const double d_xh = snapshot.die.hx;
  const double d_yh = snapshot.die.hy;
  const double die_w = std::max(1.0, d_xh - d_xl);
  const double die_h = std::max(1.0, d_yh - d_yl);
  const double boundary_tol = 0.05 * std::min(die_w, die_h);

  const double scale = cfg.geometry.scale_factor != 0.0 ? cfg.geometry.scale_factor : 1.0;
  const double unscale = 1.0 / scale;
  const double shx = cfg.geometry.shift_factor[0];
  const double shy = cfg.geometry.shift_factor[1];

  const int64_t port_begin = num_phys - num_term_ni;
  std::unordered_map<std::string, int64_t> name_to_nid;
  name_to_nid.reserve(static_cast<size_t>(num_term_ni) * 2);
  for (int64_t nid = port_begin; nid < num_phys; ++nid) {
    name_to_nid[placedb.node_names[static_cast<size_t>(nid)]] = nid;
  }

  // Collect clock net IDs so clock IO ports are never moved
  std::unordered_set<int32_t> clk_nets;
  if (!placedb.clock_net_names.empty()) {
    const std::set<std::string> names(placedb.clock_net_names.begin(), placedb.clock_net_names.end());
    for (int32_t net = 0; net < static_cast<int32_t>(placedb.net_names.size()); ++net) {
      if (names.count(placedb.net_names[static_cast<size_t>(net)])) clk_nets.insert(net);
    }
  }
  if (placedb.timing) {
    for (int32_t p : placedb.timing->clock_pins.data) {
      if (p >= 0 && static_cast<size_t>(p) < placedb.pin2net_map.size()) {
        const int32_t net = placedb.pin2net_map[static_cast<size_t>(p)];
        if (net >= 0) clk_nets.insert(net);
      }
    }
  }

  auto pos_cpu = pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* px_node = pos_cpu.data_ptr<double>();
  const double* py_node = px_node + num_nodes;

  torch::Tensor slack_cpu;
  const double* sp = nullptr;
  double min_wns = 0.0;
  int64_t np_slack = 0;
  if (pin_slack.defined() && pin_slack.numel() > 0) {
    slack_cpu = pin_slack.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    sp = slack_cpu.data_ptr<double>();
    np_slack = slack_cpu.numel();
    for (int64_t p = 0; p < np_slack; ++p) {
      if (std::isfinite(sp[p]) && sp[p] < min_wns) min_wns = sp[p];
    }
  }

  struct IoPinSlot {
    int32_t x = 0, y = 0;
    double perim_t = 0.0;
  };
  struct MovableIoPin {
    int64_t nid = -1;
    std::string name;
    double target_x = 0.0;
    double target_y = 0.0;
    double target_t = 0.0;
    double weight = 1.0;
    IoPinSlot orig_slot;
  };

  auto perim_param = [&](double x, double y) -> double {
    const double cx = std::clamp(x, d_xl, d_xh);
    const double cy = std::clamp(y, d_yl, d_yh);
    const double dS = std::abs(cy - d_yl);
    const double dE = std::abs(d_xh - cx);
    const double dN = std::abs(d_yh - cy);
    const double dW = std::abs(cx - d_xl);
    const double mn = std::min({dS, dE, dN, dW});
    if (mn == dS) return cx - d_xl;
    if (mn == dE) return die_w + (cy - d_yl);
    if (mn == dN) return die_w + die_h + (d_xh - cx);
    return 2.0 * die_w + die_h + (d_yh - cy);
  };

  std::array<std::vector<MovableIoPin>, 2> groups;
  const int64_t n_flat_n2p = static_cast<int64_t>(placedb.flat_node2pin_start_map.size()) - 1;
  const int64_t n_nets = placedb.num_nets();

  for (const auto& pin : snapshot.io_pins) {
    if (pin.is_special_or_pg || pin.ports.size() != 1) continue;
    const bool port_exist = pin.is_port_exist;
    const auto& port = pin.ports.front();
    // Strictly require + PLACED (never move FIXED, COVER, or UNPLACED IO pins!)
    if (port_exist) {
      if (port.status != PlacementStatus::kPlaced || !port.has_coordinate) continue;
    } else {
      if (pin.term_status != PlacementStatus::kPlaced || !pin.has_location) continue;
    }

    const std::string& pname = pin.pin_name;
    auto it_nid = name_to_nid.find(pname);
    if (it_nid == name_to_nid.end()) continue;
    const int64_t nid = it_nid->second;
    if (nid < port_begin || nid >= num_phys || nid >= n_flat_n2p) continue;

    const int32_t nbeg = placedb.flat_node2pin_start_map[static_cast<size_t>(nid)];
    const int32_t nend = placedb.flat_node2pin_start_map[static_cast<size_t>(nid + 1)];
    if (nend <= nbeg) continue;
    bool is_clk = false;
    double sum_x = 0.0, sum_y = 0.0;
    int64_t cnt_cells = 0;
    double worst_pin_slack = 0.0;
    for (int32_t k = nbeg; k < nend; ++k) {
      const int32_t pid = placedb.flat_node2pin_map[static_cast<size_t>(k)];
      if (pid < 0 || static_cast<size_t>(pid) >= placedb.pin2net_map.size()) continue;
      if (sp && pid < np_slack && std::isfinite(sp[pid]) && sp[pid] < worst_pin_slack) {
        worst_pin_slack = sp[pid];
      }
      const int32_t net_id = placedb.pin2net_map[static_cast<size_t>(pid)];
      if (net_id < 0 || net_id >= n_nets) continue;
      if (clk_nets.count(net_id)) { is_clk = true; break; }
      const int32_t pb = placedb.flat_net2pin_start_map[static_cast<size_t>(net_id)];
      const int32_t pe = placedb.flat_net2pin_start_map[static_cast<size_t>(net_id + 1)];
      if (pe - pb > 256) continue;
      for (int32_t j = pb; j < pe; ++j) {
        const int32_t opid = placedb.flat_net2pin_map[static_cast<size_t>(j)];
        if (opid < 0 || static_cast<size_t>(opid) >= placedb.pin2node_map.size()) continue;
        const int32_t onode = placedb.pin2node_map[static_cast<size_t>(opid)];
        if (onode >= 0 && onode < num_mov) {
          const double cx = (px_node[onode] + 0.5 * placedb.node_size_x[static_cast<size_t>(onode)]) * unscale + shx;
          const double cy = (py_node[onode] + 0.5 * placedb.node_size_y[static_cast<size_t>(onode)]) * unscale + shy;
          sum_x += cx;
          sum_y += cy;
          ++cnt_cells;
        }
      }
    }
    if (is_clk || cnt_cells == 0) continue;

    const int32_t sx = port_exist ? port.x : pin.loc_x;
    const int32_t sy = port_exist ? port.y : pin.loc_y;
    const double min_edge_dist = std::min({std::abs(sx - d_xl), std::abs(d_xh - sx),
                                           std::abs(sy - d_yl), std::abs(d_yh - sy)});
    if (min_edge_dist > boundary_tol) continue;

    MovableIoPin mp;
    mp.nid = nid;
    mp.name = pname;
    mp.target_x = std::clamp(sum_x / static_cast<double>(cnt_cells), d_xl, d_xh);
    mp.target_y = std::clamp(sum_y / static_cast<double>(cnt_cells), d_yl, d_yh);
    mp.target_t = perim_param(mp.target_x, mp.target_y);
    mp.weight = 1.0;
    if (min_wns < -1.0 && worst_pin_slack < 0.0) {
      mp.weight = 1.0 + 3.0 * std::clamp(-worst_pin_slack / std::max(1.0, -min_wns), 0.0, 1.0);
    }

    auto& sl = mp.orig_slot;
    sl.x = sx;
    sl.y = sy;
    sl.perim_t = perim_param(static_cast<double>(sx), static_cast<double>(sy));
    groups[port_exist ? 1 : 0].push_back(std::move(mp));
  }

  bool any_changed = false;
  int64_t total_moved = 0;
  int64_t total_elig = 0;
  double total_orig_dbu = 0.0;
  double total_new_dbu = 0.0;

  for (auto& g : groups) {
    const size_t M = g.size();
    if (M < 4) continue;
    total_elig += static_cast<int64_t>(M);

    std::vector<size_t> slot_order(M), pin_order(M);
    std::iota(slot_order.begin(), slot_order.end(), 0);
    std::iota(pin_order.begin(), pin_order.end(), 0);
    std::sort(slot_order.begin(), slot_order.end(), [&](size_t a, size_t b) {
      if (g[a].orig_slot.perim_t != g[b].orig_slot.perim_t) return g[a].orig_slot.perim_t < g[b].orig_slot.perim_t;
      if (g[a].orig_slot.x != g[b].orig_slot.x) return g[a].orig_slot.x < g[b].orig_slot.x;
      return g[a].orig_slot.y < g[b].orig_slot.y;
    });
    std::sort(pin_order.begin(), pin_order.end(), [&](size_t a, size_t b) {
      if (g[a].target_t != g[b].target_t) return g[a].target_t < g[b].target_t;
      return g[a].name < g[b].name;
    });

    auto dist_fn = [&](size_t pin_idx, size_t slot_idx) -> double {
      const auto& mp = g[pin_idx];
      const auto& sl = g[slot_idx].orig_slot;
      return mp.weight * (std::abs(static_cast<double>(sl.x) - mp.target_x) +
                          std::abs(static_cast<double>(sl.y) - mp.target_y));
    };

    double orig_cost = 0.0;
    double orig_unw = 0.0;
    for (size_t i = 0; i < M; ++i) {
      orig_cost += dist_fn(i, i);
      orig_unw += std::abs(static_cast<double>(g[i].orig_slot.x) - g[i].target_x) +
                  std::abs(static_cast<double>(g[i].orig_slot.y) - g[i].target_y);
    }

    const size_t stride = std::max<size_t>(1, M / 1024);
    const size_t coarse_steps = std::min<size_t>(M, 64);
    size_t best_k = 0;
    double best_c = std::numeric_limits<double>::infinity();
    for (size_t s = 0; s < coarse_steps; ++s) {
      const size_t k = (s * M) / coarse_steps;
      double c = 0.0;
      for (size_t i = 0; i < M; i += stride) {
        c += dist_fn(pin_order[i], slot_order[(i + k) % M]);
      }
      if (c < best_c) { best_c = c; best_k = k; }
    }
    const int64_t half_win = static_cast<int64_t>(std::max<size_t>(1, M / std::max<size_t>(1, coarse_steps)));
    const int64_t fine_step = std::max<int64_t>(1, half_win / 32);
    size_t fine_k = best_k;
    for (int64_t dk = -half_win; dk <= half_win; dk += fine_step) {
      const size_t k = static_cast<size_t>((static_cast<int64_t>(best_k) + dk + static_cast<int64_t>(M)) % static_cast<int64_t>(M));
      double c = 0.0;
      for (size_t i = 0; i < M; i += stride) {
        c += dist_fn(pin_order[i], slot_order[(i + k) % M]);
      }
      if (c < best_c) { best_c = c; fine_k = k; }
    }
    best_c = std::numeric_limits<double>::infinity();
    size_t opt_k = fine_k;
    for (int64_t dk = -std::min<int64_t>(fine_step, 16); dk <= std::min<int64_t>(fine_step, 16); ++dk) {
      const size_t k = static_cast<size_t>((static_cast<int64_t>(fine_k) + dk + static_cast<int64_t>(M)) % static_cast<int64_t>(M));
      double c = 0.0;
      for (size_t i = 0; i < M; ++i) {
        c += dist_fn(pin_order[i], slot_order[(i + k) % M]);
      }
      if (c < best_c) { best_c = c; opt_k = k; }
    }

    std::vector<size_t> assign_slot_for_rank(M);
    for (size_t i = 0; i < M; ++i) {
      assign_slot_for_rank[i] = slot_order[(i + opt_k) % M];
    }

    const size_t swap_win = std::min<size_t>(M - 1, 24);
    for (int iter = 0; iter < 2; ++iter) {
      bool improved = false;
      for (size_t i = 0; i < M; ++i) {
        const size_t pi = pin_order[i];
        size_t si = assign_slot_for_rank[i];
        double cur_i = dist_fn(pi, si);
        for (size_t d = 1; d <= swap_win; ++d) {
          const size_t j = (i + d) % M;
          const size_t pj = pin_order[j];
          const size_t sj = assign_slot_for_rank[j];
          const double cur_pair = cur_i + dist_fn(pj, sj);
          const double swap_pair = dist_fn(pi, sj) + dist_fn(pj, si);
          if (swap_pair + 1e-3 < cur_pair) {
            assign_slot_for_rank[i] = sj;
            assign_slot_for_rank[j] = si;
            si = sj;
            cur_i = dist_fn(pi, si);
            improved = true;
          }
        }
      }
      if (!improved) break;
    }

    double new_cost = 0.0;
    double new_unw = 0.0;
    for (size_t i = 0; i < M; ++i) {
      const size_t pi = pin_order[i];
      const size_t si = assign_slot_for_rank[i];
      new_cost += dist_fn(pi, si);
      new_unw += std::abs(static_cast<double>(g[si].orig_slot.x) - g[pi].target_x) +
                 std::abs(static_cast<double>(g[si].orig_slot.y) - g[pi].target_y);
    }
    total_orig_dbu += orig_unw;
    total_new_dbu += new_unw;
    const double min_impr_ratio = (pass_id <= 1) ? 0.985 : 0.995;
    if (new_cost >= min_impr_ratio * orig_cost) {
      total_new_dbu += (orig_unw - new_unw);
      continue;
    }

    // The SDK copies the original slot geometry for the whole permutation at once.
    std::vector<std::pair<std::string, std::string>> moves;
    for (size_t i = 0; i < M; ++i) {
      const size_t pi = pin_order[i];
      const size_t si = assign_slot_for_rank[i];
      if (pi != si) moves.emplace_back(g[pi].name, g[si].name);
    }
    if (moves.empty()) continue;
    auto pos_cpu_mut = pos.detach().to(torch::kCPU, pos.scalar_type()).clone().contiguous();
    const bool is_f64 = (pos_cpu_mut.scalar_type() == torch::kFloat64);
    float* p32 = is_f64 ? nullptr : pos_cpu_mut.data_ptr<float>();
    double* p64 = is_f64 ? pos_cpu_mut.data_ptr<double>() : nullptr;

    if (ecc_placeopt_native::permutePlacedIoPinSlots(moves) != moves.size()) {
      throw std::runtime_error("Could not apply the complete placed IO pin permutation");
    }
    for (size_t i = 0; i < M; ++i) {
      const size_t pi = pin_order[i];
      const size_t si = assign_slot_for_rank[i];
      if (pi == si) continue;
      const auto& sl = g[si].orig_slot;
      const double gx = (static_cast<double>(sl.x) - shx) * scale;
      const double gy = (static_cast<double>(sl.y) - shy) * scale;
      const int64_t nid = g[pi].nid;
      placedb.node_x[static_cast<size_t>(nid)] = static_cast<MacroPlaceDB::Real>(gx);
      placedb.node_y[static_cast<size_t>(nid)] = static_cast<MacroPlaceDB::Real>(gy);
      if (is_f64) {
        p64[nid] = gx;
        p64[num_nodes + nid] = gy;
      } else {
        p32[nid] = static_cast<float>(gx);
        p32[num_nodes + nid] = static_cast<float>(gy);
      }
      ++total_moved;
    }

    {
      torch::NoGradGuard no_grad;
      pos.detach().copy_(pos_cpu_mut.to(pos.device(), pos.scalar_type()));
    }
    any_changed = true;
  }

  if (any_changed) {
    placedb.fast_egr_state.reset();
    const double dbu_per_mm = std::max(1.0, static_cast<double>(placedb.dbu)) * 1000.0;
    const double orig_mm = total_orig_dbu / dbu_per_mm;
    const double new_mm = total_new_dbu / dbu_per_mm;
    const double pct = orig_mm > 1e-9 ? (100.0 * (orig_mm - new_mm) / orig_mm) : 0.0;
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
    std::clog << "[IO-PinAssign] pass=" << pass_id
              << " moved=" << total_moved << "/" << total_elig
              << " io_dist=" << orig_mm << "mm -> " << new_mm << "mm (-" << pct << "%)"
              << " elapsed_ms=" << elapsed_ms << "\n";
  }
  return any_changed;
}

}  // namespace ecc_placeopt::ops
