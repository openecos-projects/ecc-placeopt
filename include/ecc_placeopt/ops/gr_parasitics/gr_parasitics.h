#pragma once

/// Frozen GR routing with live pin-capacitance gradients. Port of
/// gr_parasitics.py, route_snapshot.py, rc_parameters.py and prepare_tree.
/// Electrical units: microns, ohms, pF, ps. No placement RC substitution.

#include <ecc_placeopt/ops/gpugr/xplace_router.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/params.h>

#include <map>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

struct GRRCParameters {
  std::vector<std::string> layer_names;
  std::vector<double> resistance_per_um, capacitance_per_um, via_resistance;
  std::vector<std::pair<std::string, std::string>> sources;
  std::vector<double> drawn_width_um;
  static std::vector<double> widths_from_lefs(const std::vector<std::string>& paths,
                                               const std::vector<std::string>& layers);
  static GRRCParameters from_lefs(const std::vector<std::string>& paths, const std::vector<std::string>& layers);
};

struct GRPinMapping {
  std::map<std::string, int32_t> pin_names, net_names;
  std::vector<int32_t> pin_net, driver_pin, eligible_nets;
};

struct GRRouteSnapshot {
  torch::Tensor pin_to_vertex, pin_grid_vertex, valid_pin_mask, valid_pin_ids, valid_vertex_ids;
  torch::Tensor vertex_net, vertex_layer, vertex_xy_um;
  torch::Tensor parent, incoming_resistance, wire_cap, child_start, child_vertex;
  torch::Tensor topo_order, net_topo_start, root_vertex, net_ids;
  torch::Tensor edge_parent, edge_child, edge_resistance, edge_capacitance;
  int filtered_net_count = 0;
  Params::Json model_report;

  /// A refreshed PlaceDB can reorder physical pins; immutable RC vertices
  /// retain their identity and only the physical-pin gather is replaced.
  GRRouteSnapshot remap_pins(const torch::Tensor& order) const;
};

GRRouteSnapshot prepare_gr_snapshot(const XplaceTimingRoutePack& route, const GRRCParameters& rc,
                                     const GRPinMapping& mapping, torch::ScalarType dtype = torch::kFloat32);

GRRouteSnapshot prepare_spef_snapshot(const std::string& spef_path, const GRPinMapping& mapping,
                                      double coupling_cap_scale = 1.0, bool reconcile_lumped_cap = false,
                                      torch::ScalarType dtype = torch::kFloat32);

class GRParasitics {
 public:
  explicit GRParasitics(GRRouteSnapshot snapshot) : snapshot(std::move(snapshot)) {}
  RCValues forward(const torch::Tensor& base, const torch::Tensor& rise, const torch::Tensor& fall);
  GRRouteSnapshot snapshot;
  int64_t forward_calls = 0, roundoff_corrections = 0;
  double forward_seconds = 0;
  RCModes loads, delays, ldelays, betas, impulses;
};

}  // namespace ecc_placeopt::ops
