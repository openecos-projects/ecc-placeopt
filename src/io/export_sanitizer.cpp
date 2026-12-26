#include <ecc_placeopt/io/export_sanitizer.h>

#include <algorithm>
#include <string>
#include <vector>

#include "IdbDesign.h"
#include "IdbNet.h"
#include "IdbRegularWire.h"
#include "IdbSpecialNet.h"
#include "PlaceoptSession.h"
#include "idm.h"

namespace ecc_placeopt::io {

std::size_t pruneEmptyPowerGroundStubNets() {
  idb::IdbDesign* design = dmInst ? dmInst->get_idb_design() : nullptr;
  if (design == nullptr) {
    return 0;
  }
  idb::IdbNetList* net_list = design->get_net_list();
  idb::IdbSpecialNetList* special_net_list = design->get_special_net_list();
  if (net_list == nullptr || special_net_list == nullptr) {
    return 0;
  }

  std::vector<std::string> stub_names;
  for (idb::IdbNet* net : net_list->get_net_list()) {
    if (net == nullptr || !net->is_pdn()) {
      continue;
    }
    if (net->get_pin_number() != 0) {
      continue;
    }
    const auto& regular_wires = net->wires();
    const bool has_regular_wires = std::any_of(
        regular_wires.begin(), regular_wires.end(),
        [](idb::IdbRegularWire* wire) { return wire != nullptr && wire->get_num() != 0; });
    if (has_regular_wires || net->has_special_wires() || !net->get_special_pin_patterns().empty()) {
      continue;
    }
    idb::IdbSpecialNet* special = special_net_list->find_net(net->get_net_name());
    if (special == nullptr || (!special->is_vdd() && !special->is_vss())) {
      continue;
    }
    stub_names.push_back(net->get_net_name());
  }

  std::size_t pruned = 0;
  for (const std::string& name : stub_names) {
    if (design->removeNetSafe(name)) {
      ++pruned;
    }
  }
  return pruned;
}

bool exportCleanDef(const std::filesystem::path& def_path, bool allow_prune) {
  if (allow_prune) {
    pruneEmptyPowerGroundStubNets();
  }
  return ecc_placeopt_native::saveDef(def_path);
}

bool exportCleanVerilog(const std::filesystem::path& verilog_path, bool allow_prune) {
  if (allow_prune) {
    pruneEmptyPowerGroundStubNets();
  }
  return ecc_placeopt_native::saveNetlist(verilog_path);
}

}  // namespace ecc_placeopt::io
