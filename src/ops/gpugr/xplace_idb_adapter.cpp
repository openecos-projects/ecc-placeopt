#include "xplace_idb_adapter.h"

#include <ecc_placeopt/ops/gpugr/xplace_router.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/runtime_profile.h>

#include <chrono>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "IdbBlockages.h"
#include "IdbCellMaster.h"
#include "IdbDesign.h"
#include "IdbDie.h"
#include "IdbEnum.h"
#include "IdbGCellGrid.h"
#include "IdbInstance.h"
#include "IdbLayer.h"
#include "IdbLayerShape.h"
#include "IdbLayout.h"
#include "IdbNet.h"
#include "IdbPins.h"
#include "IdbRegion.h"
#include "IdbRegularWire.h"
#include "IdbRow.h"
#include "IdbSite.h"
#include "IdbSpecialNet.h"
#include "IdbSpecialWire.h"
#include "IdbTerm.h"
#include "IdbTrackGrid.h"
#include "IdbUnits.h"
#include "IdbViaMaster.h"
#include "IdbViaRule.h"
#include "IdbVias.h"
#include "idm.h"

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
#include <stdexcept>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

namespace {

std::string validate_token_str(std::string name) {
  name.erase(std::remove(name.begin(), name.end(), '\\'), name.end());
  name.erase(std::remove(name.begin(), name.end(), ' '), name.end());
  return name;
}

int to_def_orient(idb::IdbOrient o) {
  switch (o) {
    case idb::IdbOrient::kN_R0: return 0;
    case idb::IdbOrient::kW_R90: return 1;
    case idb::IdbOrient::kS_R180: return 2;
    case idb::IdbOrient::kE_R270: return 3;
    case idb::IdbOrient::kFN_MY: return 4;
    case idb::IdbOrient::kFW_MX90: return 5;
    case idb::IdbOrient::kFS_MX: return 6;
    case idb::IdbOrient::kFE_MY90: return 7;
    default: return -1;
  }
}

bool is_flip_y_def_orient(int orient) { return orient == 2 || orient == 6; }

bool has_regular_pg_pin_connection(idb::IdbPin* pin) {
  if (!pin || !pin->get_net()) return false;
  auto* term = pin->get_term();
  return term && (term->is_power() || term->is_ground());
}

void sync_cell_placement_from_idb(db::Cell* cell, idb::IdbInstance* inst) {
  if (!cell || !inst) return;
  if (inst->is_unplaced()) {
    cell->fixed(false);
    cell->unplace();
  } else if (inst->is_fixed() || inst->is_cover()) {
    auto* coord = inst->get_coordinate();
    cell->fixed(false);
    cell->place(coord->get_x(), coord->get_y(), to_def_orient(inst->get_orient()));
    cell->fixed(true);
  } else if (inst->is_placed() || inst->has_placed()) {
    auto* coord = inst->get_coordinate();
    cell->fixed(false);
    cell->place(coord->get_x(), coord->get_y(), to_def_orient(inst->get_orient()));
    const db::CellType* ctype = cell->ctype();
    if (ctype && (ctype->cls == "CORE" || ctype->cls == "BLOCK")) {
      cell->fixed(false);
    } else {
      cell->fixed(true);
    }
  }
}

void sync_iopin_placement_from_idb(db::IOPin* iopin, idb::IdbPin* pin) {
  if (!iopin || !pin || !pin->get_term()) return;
  auto* term = pin->get_term();
  if (term->is_port_exist() || pin->is_special_net_pin()) {
    const auto& ports = term->get_port_list();
    if (!ports.empty() && ports.front() && ports.front()->is_placed()) {
      auto* coord = ports.front()->get_coordinate();
      iopin->x = coord->get_x();
      iopin->y = coord->get_y();
      iopin->_orient = to_def_orient(ports.front()->get_orient());
    }
  } else if (term->is_placed() && pin->get_location()) {
    iopin->x = pin->get_location()->get_x();
    iopin->y = pin->get_location()->get_y();
    iopin->_orient = to_def_orient(pin->get_orient());
  }
}

}  // namespace

bool has_active_idb_design() {
  return dmInst != nullptr && dmInst->get_idb_design() != nullptr && dmInst->get_idb_layout() != nullptr;
}

namespace detail {

void populate_xplace_db_from_idb(db::Database& rawdb) {
  auto* design = dmInst->get_idb_design();
  auto* layout = dmInst->get_idb_layout();
  if (!design || !layout) {
    throw std::runtime_error("Cannot populate Xplace DB in memory: active iDB design/layout is null");
  }

  uint32_t dbu = 0;
  if (design->get_units()) dbu = design->get_units()->get_micron_dbu();
  if (dbu == 0 && layout->get_units()) dbu = layout->get_units()->get_micron_dbu();
  if (dbu > 0) rawdb.DBU_Micron = static_cast<double>(dbu);
  rawdb.designName = design->get_design_name();

  if (auto* die = layout->get_die()) {
    rawdb.dieLX = die->get_llx();
    rawdb.dieLY = die->get_lly();
    rawdb.dieHX = die->get_urx();
    rawdb.dieHY = die->get_ury();
  }

  if (auto* rows = layout->get_rows()) {
    for (idb::IdbRow* row : rows->get_row_list()) {
      if (!row || !row->get_site() || !row->get_original_coordinate()) continue;
      const int orient = to_def_orient(row->get_site()->get_orient());
      rawdb.addRow(row->get_name(),
                   row->get_site()->get_name(),
                   row->get_original_coordinate()->get_x(),
                   row->get_original_coordinate()->get_y(),
                   row->get_row_num_x(),
                   row->get_row_num_y(),
                   orient,
                   is_flip_y_def_orient(orient),
                   row->get_step_x(),
                   row->get_step_y());
    }
  }

  if (auto* track_list = layout->get_track_grid_list()) {
    for (idb::IdbTrackGrid* track_grid : track_list->get_track_grid_list()) {
      if (!track_grid || !track_grid->get_track()) continue;
      auto* t = track_grid->get_track();
      char direction = 'x';
      if (t->get_direction() == idb::IdbTrackDirection::kDirectionX) {
        direction = 'v';
      } else if (t->get_direction() == idb::IdbTrackDirection::kDirectionY) {
        direction = 'h';
      }
      db::Track* track = rawdb.addTrack(direction, t->get_start(), track_grid->get_track_num(), t->get_pitch());
      for (idb::IdbLayer* idb_layer : track_grid->get_layer_list()) {
        if (idb_layer) track->addLayer(idb_layer->get_name());
      }
      for (idb::IdbLayer* idb_layer : track_grid->get_layer_list()) {
        if (!idb_layer) continue;
        db::Layer* layer = rawdb.getLayer(idb_layer->get_name());
        if (!layer) continue;
        if (track->direction == 'x' || layer->direction == 'x' || layer->direction == track->direction) {
          layer->tracks.push_back(*track);
        } else {
          layer->nonPreferDirTracks.push_back(*track);
        }
      }
    }
  }

  if (auto* gcell_list = layout->get_gcell_grid_list()) {
    for (idb::IdbGCellGrid* gg : gcell_list->get_gcell_grid_list()) {
      if (!gg) continue;
      if (gg->get_direction() == idb::IdbTrackDirection::kDirectionX) {
        rawdb.gcellgrid->numX.emplace_back(gg->get_num());
        rawdb.gcellgrid->stepX.emplace_back(gg->get_space());
        rawdb.gcellgrid->startX.emplace_back(gg->get_start());
      } else if (gg->get_direction() == idb::IdbTrackDirection::kDirectionY) {
        rawdb.gcellgrid->numY.emplace_back(gg->get_num());
        rawdb.gcellgrid->stepY.emplace_back(gg->get_space());
        rawdb.gcellgrid->startY.emplace_back(gg->get_start());
      }
    }
  }

  if (auto* via_list = design->get_via_list()) {
    for (idb::IdbVia* idb_via : via_list->get_via_list()) {
      if (!idb_via || !idb_via->get_instance()) continue;
      const std::string& vname = idb_via->get_name();
      if (rawdb.getViaType(vname)) continue;
      db::ViaType* via = rawdb.addViaType(vname, true);
      auto* master = idb_via->get_instance();
      if (master->is_generate()) {
        auto* gen = master->get_master_generate();
        if (gen) {
          db::ViaRule& rule = via->rule;
          rule.hasViaRule = true;
          rule.name = gen->get_rule_name();
          rule.cutSize = {gen->get_cut_size_x(), gen->get_cut_size_y()};
          rule.cutSpacing = {gen->get_cut_spcing_x(), gen->get_cut_spcing_y()};
          rule.botEnclosure = {gen->get_enclosure_bottom_x(), gen->get_enclosure_bottom_y()};
          rule.topEnclosure = {gen->get_enclosure_top_x(), gen->get_enclosure_top_y()};
          if (gen->get_layer_bottom()) rule.botLayer = rawdb.getLayer(gen->get_layer_bottom()->get_name());
          if (gen->get_layer_cut()) rule.cutLayer = rawdb.getLayer(gen->get_layer_cut()->get_name());
          if (gen->get_layer_top()) rule.topLayer = rawdb.getLayer(gen->get_layer_top()->get_name());
          rule.numCutRows = gen->get_cut_rows();
          rule.numCutCols = gen->get_cut_cols();
        }
      } else {
        for (idb::IdbViaMasterFixed* mf : master->get_master_fixed_list()) {
          if (!mf || !mf->get_layer()) continue;
          db::Layer* layer = rawdb.getLayer(mf->get_layer()->get_name());
          if (!layer) continue;
          for (idb::IdbRect* rect : mf->get_rect_list()) {
            if (!rect) continue;
            via->addRect(*layer, rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
          }
        }
      }
    }
  }

  if (auto* region_list = design->get_region_list()) {
    for (idb::IdbRegion* idb_reg : region_list->get_region_list()) {
      if (!idb_reg) continue;
      char type = 'f';
      if (idb_reg->get_type() == idb::IdbRegionType::kGuide) type = 'g';
      db::Region* region = rawdb.addRegion(validate_token_str(idb_reg->get_name()), type);
      for (idb::IdbRect* rect : idb_reg->get_boundary()) {
        if (!rect) continue;
        region->addRect(rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
      }
    }
  }

  if (auto* inst_list = design->get_instance_list()) {
    const auto& insts = inst_list->get_instance_list();
    rawdb.reserveCells(static_cast<int>(insts.size()));
    for (idb::IdbInstance* inst : insts) {
      if (!inst || !inst->get_cell_master()) continue;
      const std::string& master_name = inst->get_cell_master()->get_name();
      db::CellType* ctype = rawdb.getCellType(master_name);
      if (!ctype) {
        throw std::runtime_error("CellType missing from LEF in Xplace in-memory builder: " + master_name);
      }
      const std::string cname = validate_token_str(inst->get_name());
      db::Cell* cell = rawdb.addCell(cname, ctype);
      sync_cell_placement_from_idb(cell, inst);
      if (auto* idb_reg = inst->get_region()) {
        if (db::Region* db_reg = rawdb.getRegion(validate_token_str(idb_reg->get_name()))) {
          db_reg->members.emplace_back(cname);
        }
      }
    }
  }

  if (auto* io_pin_list = design->get_io_pin_list()) {
    for (idb::IdbPin* pin : io_pin_list->get_pin_list()) {
      if (!pin || !pin->get_term()) continue;
      auto* term = pin->get_term();
      char direction = 'x';
      if (term->get_direction() == idb::IdbConnectDirection::kInput) {
        direction = 'o';
      } else if (term->get_direction() == idb::IdbConnectDirection::kOutput) {
        direction = 'i';
      }
      const std::string net_name = validate_token_str(
          pin->get_net_name().empty() && pin->get_net() ? pin->get_net()->get_net_name() : pin->get_net_name());
      db::IOPin* iopin = rawdb.addIOPin(validate_token_str(pin->get_pin_name()), net_name, direction);
      sync_iopin_placement_from_idb(iopin, pin);
      if (term->is_port_exist() || pin->is_special_net_pin()) {
        const auto& ports = term->get_port_list();
        if (!ports.empty() && ports.front()) {
          for (idb::IdbLayerShape* ls : ports.front()->get_layer_shape()) {
            if (!ls || !ls->get_layer()) continue;
            db::Layer* layer = rawdb.getLayer(ls->get_layer()->get_name());
            if (!layer) continue;
            for (idb::IdbRect* rect : ls->get_rect_list()) {
              if (!rect) continue;
              iopin->type->addShape(*layer, rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
            }
          }
        }
      } else {
        for (idb::IdbPort* port : term->get_port_list()) {
          if (!port) continue;
          for (idb::IdbLayerShape* ls : port->get_layer_shape()) {
            if (!ls || !ls->get_layer()) continue;
            db::Layer* layer = rawdb.getLayer(ls->get_layer()->get_name());
            if (!layer) continue;
            for (idb::IdbRect* rect : ls->get_rect_list()) {
              if (!rect) continue;
              iopin->type->addShape(*layer, rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
            }
          }
        }
      }
    }
  }

  if (auto* blk_list = design->get_blockage_list()) {
    for (idb::IdbBlockage* blk : blk_list->get_blockage_list()) {
      if (!blk) continue;
      if (blk->get_type() == idb::IdbBlockage::IdbBlockageType::kRoutingBlockage) {
        auto* rblk = dynamic_cast<idb::IdbRoutingBlockage*>(blk);
        if (!rblk) continue;
        db::Layer* layer = rawdb.getLayer(rblk->get_layer_name());
        if (!layer) continue;
        for (idb::IdbRect* rect : rblk->get_rect_list()) {
          if (!rect) continue;
          rawdb.routeBlockages.emplace_back(*layer, rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
        }
      } else if (blk->get_type() == idb::IdbBlockage::IdbBlockageType::kPlacementBlockage) {
        auto* pblk = dynamic_cast<idb::IdbPlacementBlockage*>(blk);
        if (!pblk) continue;
        for (idb::IdbRect* rect : pblk->get_rect_list()) {
          if (!rect) continue;
          rawdb.placeBlockages.emplace_back(rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
        }
      }
    }
  }

  if (auto* snet_list = design->get_special_net_list()) {
    for (idb::IdbSpecialNet* idb_snet : snet_list->get_net_list()) {
      if (!idb_snet) continue;
      db::SNet* snet = rawdb.addSNet(idb_snet->get_net_name());
      if (idb_snet->is_vdd()) {
        snet->type = 'p';
      } else if (idb_snet->is_vss()) {
        snet->type = 'g';
      }
      if (!idb_snet->get_wire_list()) continue;
      for (idb::IdbSpecialWire* wire : idb_snet->get_wire_list()->get_wire_list()) {
        if (!wire) continue;
        for (idb::IdbSpecialWireSegment* seg : wire->get_segment_list()) {
          if (!seg) continue;
          auto* idb_layer = seg->get_layer();
          db::Layer* layer = idb_layer ? rawdb.getLayer(idb_layer->get_name()) : nullptr;
          if (seg->is_rect()) {
            if (auto* rect = seg->get_delta_rect(); layer && rect) {
              snet->addShape(*layer, rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
              if ((layer->rIndex == 0 || layer->rIndex == 1) && rect->get_low_y() == rect->get_high_y()) {
                rawdb.powerNet->addRail(snet, rect->get_low_x(), rect->get_high_x(), rect->get_low_y());
              }
            }
            continue;
          }
          const auto& pts = seg->get_point_list();
          const int wirewidth = seg->get_route_width();
          if (layer && pts.size() >= 2) {
            for (size_t pi = 0; pi + 1 < pts.size(); ++pi) {
              const int fx = pts[pi]->get_x();
              const int fy = pts[pi]->get_y();
              const int fz = seg->get_point_ext(pts[pi]).value_or(-1);
              const int tx = pts[pi + 1]->get_x();
              const int ty = pts[pi + 1]->get_y();
              const int tz = seg->get_point_ext(pts[pi + 1]).value_or(-1);
              const int ext = (fz == -1) ? 0 : fz;
              const int next_ext = (tz == -1) ? 0 : tz;
              int lx = 0, ly = 0, hx = 0, hy = 0;
              if (fy == ty) {
                lx = fx < tx ? fx - ext : tx - next_ext;
                hx = fx < tx ? tx + next_ext : fx + ext;
                ly = fy - wirewidth / 2;
                hy = fy + wirewidth / 2;
              } else if (fx == tx) {
                lx = fx - wirewidth / 2;
                hx = fx + wirewidth / 2;
                ly = fy < ty ? fy - ext : ty - next_ext;
                hy = fy < ty ? ty + next_ext : fy + ext;
              } else {
                continue;
              }
              snet->addShape(*layer, lx, ly, hx, hy);
              if ((layer->rIndex == 0 || layer->rIndex == 1) && fy == ty) {
                rawdb.powerNet->addRail(snet, lx, hx, fy);
              }
            }
          }
          if (seg->is_via() && seg->get_via() && !pts.empty()) {
            db::ViaType* vt = rawdb.getViaType(seg->get_via()->get_name());
            if (vt) {
              auto* via_pt = pts.back();
              snet->addVia(vt, via_pt->get_x(), via_pt->get_y());
            }
          }
        }
      }
    }
  }

  if (auto* net_list = design->get_net_list()) {
    const auto& nets = net_list->get_net_list();
    rawdb.reserveNets(static_cast<int>(nets.size()));
    for (idb::IdbNet* idb_net : nets) {
      if (!idb_net) continue;
      std::vector<db::Pin*> net_pins;
      if (auto* io_pins = idb_net->get_io_pins()) {
        for (idb::IdbPin* io_pin : io_pins->get_pin_list()) {
          if (!io_pin) continue;
          db::IOPin* iopin = rawdb.getIOPin(validate_token_str(io_pin->get_pin_name()));
          if (!iopin || !iopin->pin) continue;
          iopin->is_connected = true;
          net_pins.push_back(iopin->pin);
        }
      }
      if (auto* inst_pins = idb_net->get_instance_pin_list()) {
        for (idb::IdbPin* inst_pin : inst_pins->get_pin_list()) {
          if (!inst_pin || !inst_pin->get_instance()) continue;
          if (has_regular_pg_pin_connection(inst_pin)) continue;
          const std::string cname = validate_token_str(inst_pin->get_instance()->get_name());
          db::Cell* cell = rawdb.getCell(cname);
          if (!cell) continue;
          db::Pin* pin = cell->pin(inst_pin->get_pin_name());
          if (!pin) continue;
          cell->is_connected = true;
          net_pins.push_back(pin);
        }
      }
      if (net_pins.empty()) continue;

      const std::string net_name = validate_token_str(idb_net->get_net_name());
      if (net_name == "VDD" || net_name == "VSS") continue;
      db::Net* net = rawdb.addNet(net_name, nullptr);
      switch (idb_net->get_connect_type()) {
        case idb::IdbConnectType::kPower: net->_type = 'p'; break;
        case idb::IdbConnectType::kGround: net->_type = 'g'; break;
        case idb::IdbConnectType::kSignal: net->_type = 's'; break;
        case idb::IdbConnectType::kClock: net->_type = 'c'; break;
        default: break;
      }
      for (db::Pin* pin : net_pins) {
        pin->net = net;
        pin->is_connected = true;
        net->addPin(pin);
      }
      if (auto* wlist = idb_net->get_wire_list()) {
        for (idb::IdbRegularWire* wire : wlist->get_wire_list()) {
          if (!wire) continue;
          for (idb::IdbRegularWireSegment* seg : wire->get_segment_list()) {
            if (!seg || !seg->get_layer()) continue;
            const db::Layer* layer = rawdb.getLayer(seg->get_layer()->get_name());
            const auto& pts = seg->get_point_list();
            for (size_t pi = 0; pi + 1 < pts.size(); ++pi) {
              const int fz = seg->get_point_ext(pts[pi]).value_or(0);
              const int tz = seg->get_point_ext(pts[pi + 1]).value_or(-1);
              net->addWire(layer, pts[pi]->get_x(), pts[pi]->get_y(), fz, pts[pi + 1]->get_x(), pts[pi + 1]->get_y(), tz);
            }
          }
        }
      }
    }
  }
}

bool xplace_db_matches_idb(db::Database& rawdb, bool require_same_masters) {
  auto* design = dmInst->get_idb_design();
  if (!design || !dmInst->get_idb_layout()) return false;
  auto* inst_list = design->get_instance_list();
  if (!inst_list || inst_list->get_instance_list().size() != rawdb.cells.size()) {
    return false;
  }

  // Verify instance existence and master-type compatibility before mutating rawdb.
  for (idb::IdbInstance* inst : inst_list->get_instance_list()) {
    if (!inst || !inst->get_cell_master()) return false;
    db::Cell* cell = rawdb.getCell(validate_token_str(inst->get_name()));
    if (!cell) return false;
    const std::string& master_name = inst->get_cell_master()->get_name();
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

  // Verify IOPin count and names match.
  size_t idb_iopin_count = 0;
  if (auto* io_pins = design->get_io_pin_list()) {
    for (idb::IdbPin* pin : io_pins->get_pin_list()) {
      if (!pin || !pin->get_term()) continue;
      ++idb_iopin_count;
      if (!rawdb.getIOPin(validate_token_str(pin->get_pin_name()))) return false;
    }
  }
  if (idb_iopin_count != rawdb.iopins.size()) return false;

  // Verify net count and pin-level connectivity match.
  size_t idb_net_count = 0;
  if (auto* net_list = design->get_net_list()) {
    for (idb::IdbNet* idb_net : net_list->get_net_list()) {
      if (!idb_net) continue;
      const std::string net_name = validate_token_str(idb_net->get_net_name());
      if (net_name == "VDD" || net_name == "VSS") continue;
      size_t expected_pins = 0;
      if (auto* io_pins = idb_net->get_io_pins()) {
        for (idb::IdbPin* io_pin : io_pins->get_pin_list()) {
          if (!io_pin) continue;
          if (db::IOPin* iopin = rawdb.getIOPin(validate_token_str(io_pin->get_pin_name()));
              iopin && iopin->pin) {
            ++expected_pins;
          }
        }
      }
      if (auto* inst_pins = idb_net->get_instance_pin_list()) {
        for (idb::IdbPin* inst_pin : inst_pins->get_pin_list()) {
          if (!inst_pin || !inst_pin->get_instance()) continue;
          if (has_regular_pg_pin_connection(inst_pin)) continue;
          if (db::Cell* cell = rawdb.getCell(validate_token_str(inst_pin->get_instance()->get_name()))) {
            if (cell->pin(inst_pin->get_pin_name())) ++expected_pins;
          }
        }
      }
      if (expected_pins == 0) continue;
      ++idb_net_count;
      db::Net* net = rawdb.getNet(net_name);
      if (!net || net->pins.size() != expected_pins) return false;
      size_t pin_idx = 0;
      if (auto* io_pins = idb_net->get_io_pins()) {
        for (idb::IdbPin* io_pin : io_pins->get_pin_list()) {
          if (!io_pin) continue;
          if (db::IOPin* iopin = rawdb.getIOPin(validate_token_str(io_pin->get_pin_name()));
              iopin && iopin->pin) {
            if (net->pins[pin_idx++] != iopin->pin) return false;
          }
        }
      }
      if (auto* inst_pins = idb_net->get_instance_pin_list()) {
        for (idb::IdbPin* inst_pin : inst_pins->get_pin_list()) {
          if (!inst_pin || !inst_pin->get_instance()) continue;
          if (has_regular_pg_pin_connection(inst_pin)) continue;
          db::Cell* cell = rawdb.getCell(validate_token_str(inst_pin->get_instance()->get_name()));
          if (!cell) continue;
          if (db::Pin* pin = cell->pin(inst_pin->get_pin_name())) {
            if (net->pins[pin_idx++] != pin) return false;
          }
        }
      }
    }
  }
  return idb_net_count == rawdb.nets.size();
}

bool sync_xplace_db_from_idb(db::Database& rawdb) {
  if (!xplace_db_matches_idb(rawdb, /*require_same_masters=*/false)) return false;
  auto* design = dmInst->get_idb_design();
  auto* inst_list = design->get_instance_list();

  for (idb::IdbInstance* inst : inst_list->get_instance_list()) {
    db::Cell* cell = rawdb.getCell(validate_token_str(inst->get_name()));
    const std::string& master_name = inst->get_cell_master()->get_name();
    if (!cell->ctype() || cell->ctype()->name != master_name) {
      cell->updateCellType(rawdb.getCellType(master_name));
    }
    sync_cell_placement_from_idb(cell, inst);
  }
  if (auto* io_pins = design->get_io_pin_list()) {
    for (idb::IdbPin* pin : io_pins->get_pin_list()) {
      if (!pin) continue;
      if (db::IOPin* iopin = rawdb.getIOPin(validate_token_str(pin->get_pin_name()))) {
        sync_iopin_placement_from_idb(iopin, pin);
      }
    }
  }
  return true;
}

}  // namespace detail

bool assign_placed_io_pins(const PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                           torch::Tensor& pos, int pass_id,
                           const torch::Tensor& pin_slack) {
  ECC_PLACEOPT_PROFILE_SCOPE("gp.assign_placed_io_pins");
  if (!dmInst || !dmInst->get_idb_design() || !dmInst->get_idb_layout()) return false;
  auto* design = dmInst->get_idb_design();
  auto* layout = dmInst->get_idb_layout();
  auto* io_pin_list = design->get_io_pin_list();
  if (!io_pin_list || !layout->get_die()) return false;

  const int64_t num_term_ni = placedb.num_terminal_NIs;
  const int64_t num_phys = placedb.num_physical_nodes;
  const int64_t num_mov = placedb.num_movable_nodes();
  const int64_t num_nodes = placedb.num_nodes();
  if (num_term_ni < 4 || num_mov <= 0 || !pos.defined() || pos.numel() < 2 * num_nodes) return false;

  const auto t0 = std::chrono::steady_clock::now();
  auto* die = layout->get_die();
  const double d_xl = static_cast<double>(die->get_llx());
  const double d_yl = static_cast<double>(die->get_lly());
  const double d_xh = static_cast<double>(die->get_urx());
  const double d_yh = static_cast<double>(die->get_ury());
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

  struct ShapeSnap {
    idb::IdbLayer* layer = nullptr;
    idb::IdbLayerShapeType type = idb::IdbLayerShapeType::kRect;
    std::vector<idb::IdbRect> rects;
  };
  struct IoPinSlot {
    int32_t x = 0, y = 0;
    idb::IdbOrient orient = idb::IdbOrient::kN_R0;
    int32_t term_avg_x = 0, term_avg_y = 0;
    int32_t bbox_llx = 0, bbox_lly = 0, bbox_urx = 0, bbox_ury = 0;
    bool has_term_bbox = false;
    int32_t port_avg_x = 0, port_avg_y = 0;
    bool has_port_avg = false;
    int32_t pin_avg_x = 0, pin_avg_y = 0;
    bool has_pin_avg = false;
    std::vector<ShapeSnap> shapes;
    double perim_t = 0.0;
  };
  struct MovableIoPin {
    idb::IdbPin* pin = nullptr;
    int64_t nid = -1;
    bool is_port_exist = false;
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

  for (idb::IdbPin* pin : io_pin_list->get_pin_list()) {
    if (!pin || !pin->get_term()) continue;
    auto* term = pin->get_term();
    if (pin->is_special_net_pin() || term->is_special_net() || term->is_power() || term->is_ground() || term->is_pdn()) {
      continue;
    }
    const bool port_exist = term->is_port_exist();
    const auto& ports = term->get_port_list();
    if (ports.size() != 1 || !ports[0]) continue;
    auto* port = ports[0];
    // Strictly require + PLACED (never move FIXED, COVER, or UNPLACED IO pins!)
    if (port_exist) {
      if (port->get_placement_status() != idb::IdbPlacementStatus::kPlaced || !port->get_coordinate()) continue;
    } else {
      if (term->get_placement_status() != idb::IdbPlacementStatus::kPlaced || !pin->get_location()) continue;
    }

    const std::string pname = pin->get_pin_name();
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

    const int32_t sx = port_exist ? port->get_coordinate()->get_x() : pin->get_location()->get_x();
    const int32_t sy = port_exist ? port->get_coordinate()->get_y() : pin->get_location()->get_y();
    const double min_edge_dist = std::min({std::abs(sx - d_xl), std::abs(d_xh - sx),
                                           std::abs(sy - d_yl), std::abs(d_yh - sy)});
    if (min_edge_dist > boundary_tol) continue;

    MovableIoPin mp;
    mp.pin = pin;
    mp.nid = nid;
    mp.is_port_exist = port_exist;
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
    sl.orient = port_exist ? port->get_orient() : pin->get_orient();
    sl.term_avg_x = term->get_average_position().get_x();
    sl.term_avg_y = term->get_average_position().get_y();
    if (auto* tb = term->get_bounding_box()) {
      sl.has_term_bbox = true;
      sl.bbox_llx = tb->get_low_x();
      sl.bbox_lly = tb->get_low_y();
      sl.bbox_urx = tb->get_high_x();
      sl.bbox_ury = tb->get_high_y();
    }
    if (auto* pa = port->get_io_average_coordinate()) {
      sl.has_port_avg = true;
      sl.port_avg_x = pa->get_x();
      sl.port_avg_y = pa->get_y();
    }
    if (auto* pavg = pin->get_average_coordinate()) {
      sl.has_pin_avg = true;
      sl.pin_avg_x = pavg->get_x();
      sl.pin_avg_y = pavg->get_y();
    }
    for (idb::IdbLayerShape* ls : port->get_layer_shape()) {
      if (!ls) continue;
      ShapeSnap sh;
      sh.layer = ls->get_layer();
      sh.type = ls->get_type();
      for (idb::IdbRect* r : ls->get_rect_list()) {
        if (r) sh.rects.emplace_back(r->get_low_x(), r->get_low_y(), r->get_high_x(), r->get_high_y());
      }
      sl.shapes.push_back(std::move(sh));
    }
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

    auto pos_cpu_mut = pos.detach().to(torch::kCPU, pos.scalar_type()).clone().contiguous();
    const bool is_f64 = (pos_cpu_mut.scalar_type() == torch::kFloat64);
    float* p32 = is_f64 ? nullptr : pos_cpu_mut.data_ptr<float>();
    double* p64 = is_f64 ? pos_cpu_mut.data_ptr<double>() : nullptr;

    for (size_t i = 0; i < M; ++i) {
      const size_t pi = pin_order[i];
      const size_t si = assign_slot_for_rank[i];
      if (pi == si) continue;
      auto* pin = g[pi].pin;
      auto* term = pin->get_term();
      auto* port = term->get_port_list()[0];
      const auto& sl = g[si].orig_slot;

      pin->set_location(sl.x, sl.y);
      pin->set_orient(sl.orient);
      port->set_coordinate(sl.x, sl.y);
      port->set_orient(sl.orient);
      auto& cur_shapes = port->get_layer_shape();
      if (cur_shapes.size() == sl.shapes.size()) {
        for (size_t k = 0; k < sl.shapes.size(); ++k) {
          if (!cur_shapes[k]) continue;
          cur_shapes[k]->clear();
          cur_shapes[k]->set_layer(sl.shapes[k].layer);
          cur_shapes[k]->get_type() = sl.shapes[k].type;
          for (const auto& r : sl.shapes[k].rects) cur_shapes[k]->add_rect(r);
        }
      } else {
        for (auto* ls : cur_shapes) delete ls;
        cur_shapes.clear();
        for (const auto& sh : sl.shapes) {
          auto* ls = port->add_layer_shape();
          ls->set_layer(sh.layer);
          ls->get_type() = sh.type;
          for (const auto& r : sh.rects) ls->add_rect(r);
        }
      }
      port->set_io_bounding_box();
      if (sl.has_port_avg) port->set_io_average_coordinate(sl.port_avg_x, sl.port_avg_y);
      term->set_average_position(sl.term_avg_x, sl.term_avg_y);
      if (sl.has_term_bbox) term->set_bounding_box(sl.bbox_llx, sl.bbox_lly, sl.bbox_urx, sl.bbox_ury);
      pin->set_bounding_box();
      if (sl.has_pin_avg && pin->get_average_coordinate()) {
        pin->get_average_coordinate()->set_xy(sl.pin_avg_x, sl.pin_avg_y);
      } else {
        pin->set_average_coordinate(sl.x + sl.term_avg_x, sl.y + sl.term_avg_y);
      }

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
