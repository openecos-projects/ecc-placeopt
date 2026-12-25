#pragma once

/// @file resource_paths.h
/// @brief Relocatable runtime lookup for packaged data tables (DreamPlace
/// ICCAD2015 FLUTE LUTs and Xplace GPUGR FLUTE LUTs).

#include <filesystem>

namespace ecc_placeopt {

/// Resolve the DreamPlace FLUTE lookup table directory containing POWV9.dat and
/// POST9.dat (ICCAD2015 tables).
///
/// Search order:
///   1. $ECC_PLACEOPT_FLUTE_LUT_DIR (strict override; fails if invalid)
///   2. $ECC_PLACEOPT_SHARE_DIR/flute/lut.ICCAD2015 (strict override)
///   3. Ancestor walk from the running binary/library:
///      - <ancestor>/share/ecc-placeopt/flute/lut.ICCAD2015
///      - <ancestor>/thirdparty/flute/lut.ICCAD2015
std::filesystem::path flute_lut_dir();

/// Resolve the Xplace GPUGR FLUTE lookup table directory containing POWV9.dat
/// and POST9.dat (Xplace tables, distinct from DreamPlace's ICCAD2015 tables).
///
/// Search order:
///   1. $ECC_PLACEOPT_XPLACE_FLUTE_DIR (strict override; fails if invalid)
///   2. $ECC_PLACEOPT_SHARE_DIR/xplace/flute (strict override)
///   3. Ancestor walk from the running binary/library:
///      - <ancestor>/share/ecc-placeopt/xplace/flute
///      - <ancestor>/thirdparty/xplace/thirdparty/flute
std::filesystem::path xplace_flute_lut_dir();

}  // namespace ecc_placeopt
