// SPDX-License-Identifier: Apache-2.0
// Standalone in-memory ABC Liberty / Genlib builder backed directly by
// ieco::DesignView (physical LEF cell area — PR #600 fix!) and ieco::TimingView
// (NLDM arc delays, input pin caps, Boolean RPN formulas, CMOS stack depth).
// Zero OpenROAD dependencies, zero temp files.
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::abc_bridge {

struct AbcLibraryOptions {
  /// Filter out complex multi-stack cells (PR #600 rule: >=5 inputs, or 4 inputs with
  /// CMOS series stack >= max_stack_depth or all-positive-unate 2-stage cells like AND4/OR4/AO22/OA22,
  /// or any cell with stack > max_stack_depth).
  uint32_t max_stack_depth = 3;
  bool forbid_complex_gates = true;
  /// Exclude delay cells (DLY / DELAY / DEL_).
  bool exclude_delay_cells = true;
  /// Exclude dontUse masters.
  bool respect_dont_use = true;
  /// Restrict mapping library to the fastest VT class (PDK-agnostic via equivCells delay).
  bool fastest_vt_only = false;
  /// ABC supergate mapping accepts at most five inputs. Extraction also needs six.
  uint32_t max_inputs = 6;
  /// Optional measured median interconnect capacitances (fF), indexed by fanout.
  std::vector<float> wire_cap_ff;
  /// Optional area weight multiplier applied to physical LEF um^2 area.
  double area_scale = 1.0;
  /// Optional allowed subset of MasterIds. When `restrict_to_allowed_masters` is true,
  /// an empty `allowed_masters` vector fails closed (returns 0 gates) instead of opening
  /// all masters (v2.0 §4.3 / R04).
  bool restrict_to_allowed_masters = false;
  std::vector<ieco::MasterId> allowed_masters;
};

struct BuiltGenlib {
  std::string genlib_text;
  /// PR #600 Abc_SclProduceGenlibStrSimple parity: unit-delay (1.00) mapping genlib
  /// with one smallest-(LEF area, pin cap) representative per Boolean function (e.g. X0P5 LVT),
  /// preventing zero-load `map -D` from picking high-cap X1P4 cells or hallucinating NAND3>NOR2.
  std::string map_genlib_text;
  std::unordered_map<std::string, ieco::MasterId> gate_name_to_master;
  std::unordered_map<ieco::MasterId, std::vector<std::string>> master_input_order;
  std::unordered_map<ieco::MasterId, std::string> master_output_term;
  uint32_t gate_count = 0;
};

/// RAII owner for an upstream ABC `SC_Lib*` constructed directly in-memory from
/// `ieco::DesignView` physical LEF areas and `ieco::TimingView` exact 2D NLDM tables.
/// Enables exact PR #600 parity (`Abc_SclInstallGenlib`, `buffer -c`, `upsize`, `Abc_SclManStart`)
/// with zero OpenROAD dependencies and zero temp files.
struct BuiltSclLib {
  void* scl_lib = nullptr;
  uint32_t cell_count = 0;

  BuiltSclLib() = default;
  ~BuiltSclLib();
  BuiltSclLib(BuiltSclLib&& other) noexcept;
  BuiltSclLib& operator=(BuiltSclLib&& other) noexcept;
  BuiltSclLib(const BuiltSclLib&) = delete;
  BuiltSclLib& operator=(const BuiltSclLib&) = delete;

  explicit operator bool() const { return scl_lib != nullptr && cell_count > 0; }
};

/// Global mutex guarding ABC's process-global frame (Abc_FrameGetGlobalFrame).
std::mutex& abcGlobalMutex();

/// Ensure abc::Abc_Start() has been invoked once in this process and batch mode is set
/// (suppressing abc.history file creation).
void ensureAbcStarted();

/// Convert an RPN LogicTermToken stream from ieco::TimingView::masterOutputFunction()
/// into a valid ABC genlib infix formula (!, *, +, ^, CONST0, CONST1).
std::string rpnToGenlibInfix(const std::vector<ieco::LogicTermToken>& rpn);

/// Build an in-memory ABC genlib specification using DesignView physical LEF area
/// (width * height / dbu^2) and TimingView NLDM linearized arc timing.
BuiltGenlib buildGenlibFromIeco(const ieco::DesignView& design,
                                const ieco::TimingView& timing,
                                const AbcLibraryOptions& opts = {});

/// Build an in-memory upstream ABC `SC_Lib` with exact 2D NLDM lookup tables
/// (cell_rise, cell_fall, rise_transition, fall_transition) and physical LEF areas.
BuiltSclLib buildSclLibFromIeco(const ieco::DesignView& design,
                                const ieco::TimingView& timing,
                                const AbcLibraryOptions& opts = {});

/// Install raw genlib text into ABC's global frame (replaces current Mio library).
/// Caller MUST hold std::lock_guard<std::mutex>(abcGlobalMutex()).
bool installGenlibTextIntoAbcLocked(const std::string& genlib_text, const char* lib_name);

/// Install `genlib` into ABC's global frame (replaces current Mio library).
/// Caller MUST hold std::lock_guard<std::mutex>(abcGlobalMutex()).
bool installGenlibIntoAbcLocked(const BuiltGenlib& genlib);

}  // namespace ecc_placeopt::abc_bridge
