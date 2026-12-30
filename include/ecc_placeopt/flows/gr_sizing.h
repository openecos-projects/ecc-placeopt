#pragma once

/// gr_sizing.py: one immutable routing snapshot during sizing, with an
/// optional fresh routing evaluation after native commit and legalization.
#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>
#include <ecc_placeopt/ops/gpugr/xplace_router.h>
#include <ecc_placeopt/params.h>
#include <ecc_placeopt/tensor_identity.h>

namespace ecc_placeopt {
class MacroPlaceDB;
class PlacementEngine;
namespace flows {
struct GRSizingSession {
  std::shared_ptr<ops::GRParasitics> op;
  Params::Json report;
  std::map<std::string, int32_t> pin_names;
  std::shared_ptr<ops::XplaceParserCache> router_cache;
  uint64_t epoch = next_monotonic_epoch();
};
std::string resolve_spef_input(const PlaceOptConfig& cfg);
std::vector<std::string> exclude_bidirectional_port_nets(
    const MacroPlaceDB& placedb, ops::GRPinMapping& mapping);
std::vector<std::string> exclude_bidirectional_inout_driver_conflicts(
    const ops::XplaceTimingRoutePack& pack, ops::GRPinMapping& mapping);
void prepare_gr_sizing(PlaceOptConfig& cfg, MacroPlaceDB& placedb);
void prepare_spef_sizing(const PlaceOptConfig& cfg, MacroPlaceDB& placedb);
std::shared_ptr<GRSizingSession> remap_gr_sizing_session(const GRSizingSession& session, const MacroPlaceDB& placedb);
Params::Json finalize_gr_sizing(PlacementEngine& engine, Params::Json result);
}  // namespace flows
}  // namespace ecc_placeopt
