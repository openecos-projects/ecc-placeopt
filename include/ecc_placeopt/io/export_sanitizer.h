#pragma once

#include <cstddef>
#include <filesystem>

namespace ecc_placeopt::io {

/// Remove zero-pin, zero-wire POWER/GROUND stub entries from the active iDB
/// regular NETS list when a matching POWER/GROUND SPECIALNET already exists.
///
/// SPECIALNETS, + SPECIAL PG PINS, non-empty PG nets, and standalone PG nets
/// without a matching SPECIALNET are left intact.
///
/// Must only be called when no live DesignView / EcoSession holds pointers into
/// the active iDB net list (e.g., immediately after readDef or after
/// session.flushAllAndDetach()).
std::size_t pruneEmptyPowerGroundStubNets();

/// Optionally prune empty PG stub nets duplicating SPECIALNETS and write DEF.
bool exportCleanDef(const std::filesystem::path& def_path, bool allow_prune = true);

/// Optionally prune empty PG stub nets duplicating SPECIALNETS and write Verilog.
bool exportCleanVerilog(const std::filesystem::path& verilog_path, bool allow_prune = true);

}  // namespace ecc_placeopt::io
