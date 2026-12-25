#pragma once

namespace db {
class Database;
}

namespace ecc_placeopt::ops::detail {

/// Populate Xplace `db::Database` directly from active `dmInst` (requires LEFs already read).
void populate_xplace_db_from_idb(db::Database& rawdb);

/// Verify whether `rawdb` matches the active `dmInst` design structurally
/// (instances, optionally masters, IO pins, and net-pin connectivity).
bool xplace_db_matches_idb(db::Database& rawdb, bool require_same_masters);

/// Synchronize cell masters (via `Cell::updateCellType`), cell placements, and IO pin
/// coordinates in an existing Xplace `db::Database` from active `dmInst`.
/// Returns false if instance count/cells/nets changed structurally so caller should rebuild.
bool sync_xplace_db_from_idb(db::Database& rawdb);

}  // namespace ecc_placeopt::ops::detail
