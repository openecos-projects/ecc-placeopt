#include <ecc_placeopt/io/export_sanitizer.h>

#include "PlaceoptSession.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

void writeFile(const fs::path& path, const std::string& content) {
  if (path.has_parent_path()) {
    fs::create_directories(path.parent_path());
  }
  std::ofstream out(path, std::ios::binary);
  require(out.good(), "failed to open for write: " + path.string());
  out << content;
  require(out.good(), "failed to write: " + path.string());
}

std::string readFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  require(in.good(), "failed to open for read: " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string extractSection(const std::string& def_text, const std::string& begin_marker,
                           const std::string& end_marker) {
  const auto b = def_text.find(begin_marker);
  require(b != std::string::npos, "missing DEF section: " + begin_marker);
  const auto e = def_text.find(end_marker, b);
  require(e != std::string::npos, "unterminated DEF section: " + end_marker);
  return def_text.substr(b, e - b + end_marker.size());
}

}  // namespace

int main() {
  const fs::path work_dir =
      fs::temp_directory_path() / ("ecc_export_sanitizer_" + std::to_string(::getpid()));
  fs::create_directories(work_dir);

  try {
    const fs::path tech_lef = work_dir / "tech.lef";
    const fs::path cell_lef = work_dir / "cells.lef";
    const fs::path in_def = work_dir / "in.def";
    const fs::path db_json = work_dir / "db.json";
    const fs::path out_def = work_dir / "out.def";
    const fs::path out_v = work_dir / "out.v";

    writeFile(tech_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core CLASS CORE ; SIZE 0.200 BY 1.000 ; END core
LAYER M1 TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.200 ; WIDTH 0.100 ; SPACING 0.100 ; END M1
END LIBRARY
)LEF");

    writeFile(cell_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUF
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
  PIN VDD DIRECTION INOUT ; USE POWER ; PORT LAYER M1 ; RECT 0.0 0.9 0.4 1.0 ; END END VDD
  PIN VSS DIRECTION INOUT ; USE GROUND ; PORT LAYER M1 ; RECT 0.0 0.0 0.4 0.1 ; END END VSS
END BUF
END LIBRARY
)LEF");

    writeFile(in_def, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN pg_stub_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 4000 4000 ) ;
ROW ROW_0 core 0 1000 N DO 20 BY 1 STEP 200 0 ;
COMPONENTS 2 ;
  - u0 BUF + PLACED ( 400 1000 ) N ;
  - u1 BUF + PLACED ( 1200 1000 ) N ;
END COMPONENTS
PINS 4 ;
  - in0 + NET in0 + DIRECTION INPUT + USE SIGNAL ;
  - out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL ;
  - VDD + NET VDD + SPECIAL + DIRECTION INOUT + USE POWER ;
  - VSS + NET VSS + SPECIAL + DIRECTION INOUT + USE GROUND ;
END PINS
SPECIALNETS 3 ;
  - VDD ( * VDD ) ( PIN VDD ) + USE POWER ;
  - VSS ( * VSS ) ( PIN VSS ) + USE GROUND ;
  - VAUX + USE POWER ;
END SPECIALNETS
NETS 6 ;
  - in0 ( PIN in0 ) ( u0 A ) + USE SIGNAL ;
  - out0 ( u0 Y ) ( PIN out0 ) + USE SIGNAL ;
  - VDD + USE POWER ;
  - VSS + USE GROUND ;
  - VAUX ( u1 A ) + USE POWER ;
  - VISO + USE POWER ;
END NETS
END DESIGN
)DEF");

    writeFile(db_json, "{}");

    require(ecc_placeopt_native::initConfig({db_json, "", ""}) &&
                ecc_placeopt_native::initTechLef(tech_lef) &&
                ecc_placeopt_native::initLef({cell_lef}) &&
                ecc_placeopt_native::readDef(in_def),
            "failed to load synthetic PG stub design");

    // Empty VDD & VSS stubs duplicate SPECIALNETS and must be pruned.
    // Non-empty VAUX (connected to u1/A) and standalone VISO (no SPECIALNET) must stay.
    const std::size_t pruned = ecc_placeopt::io::pruneEmptyPowerGroundStubNets();
    require(pruned == 2,
            "expected exactly 2 pruned empty PG stub nets, got " + std::to_string(pruned));
    require(ecc_placeopt::io::pruneEmptyPowerGroundStubNets() == 0,
            "pruneEmptyPowerGroundStubNets must be idempotent");

    require(ecc_placeopt::io::exportCleanDef(out_def), "exportCleanDef failed");
    require(ecc_placeopt::io::exportCleanVerilog(out_v), "exportCleanVerilog failed");

    const std::string def_text = readFile(out_def);
    const std::string pins_sec = extractSection(def_text, "PINS ", "END PINS");
    const std::string snets_sec = extractSection(def_text, "SPECIALNETS ", "END SPECIALNETS");
    const std::string nets_sec = extractSection(def_text, "\nNETS ", "END NETS");

    require(pins_sec.find("- VDD + NET VDD + SPECIAL") != std::string::npos,
            "PINS must preserve + SPECIAL VDD pin");
    require(pins_sec.find("- VSS + NET VSS + SPECIAL") != std::string::npos,
            "PINS must preserve + SPECIAL VSS pin");

    require(snets_sec.find("- VDD") != std::string::npos, "SPECIALNETS must preserve VDD");
    require(snets_sec.find("- VSS") != std::string::npos, "SPECIALNETS must preserve VSS");
    require(snets_sec.find("- VAUX") != std::string::npos, "SPECIALNETS must preserve VAUX");

    require(nets_sec.find("- VDD\n") == std::string::npos &&
                nets_sec.find("- VDD ") == std::string::npos,
            "NETS must omit empty VDD ghost stub");
    require(nets_sec.find("- VSS\n") == std::string::npos &&
                nets_sec.find("- VSS ") == std::string::npos,
            "NETS must omit empty VSS ghost stub");
    require(nets_sec.find("- in0") != std::string::npos &&
                nets_sec.find("- out0") != std::string::npos,
            "NETS must preserve signal nets");
    require(nets_sec.find("- VAUX") != std::string::npos,
            "NETS must preserve non-empty PG net VAUX");
    require(nets_sec.find("- VISO") != std::string::npos,
            "NETS must preserve standalone PG net VISO without matching SPECIALNET");

    const std::string v_text = readFile(out_v);
    require(v_text.find("wire VDD;") == std::string::npos &&
                v_text.find("wire VSS;") == std::string::npos,
            "Verilog must omit pruned empty PG stub wires");
    require(v_text.find("__ecc_net_") == std::string::npos,
            "Verilog must not contain __ecc_net_* renames");
    require(v_text.find("wire VAUX;") != std::string::npos &&
                v_text.find("wire VISO;") != std::string::npos,
            "Verilog must preserve non-empty and standalone PG nets");

    // Re-importing the sanitized DEF must be clean and idempotent.
    require(ecc_placeopt_native::readDef(out_def), "re-read of sanitized DEF failed");
    require(ecc_placeopt::io::pruneEmptyPowerGroundStubNets() == 0,
            "sanitized DEF must have zero remaining empty PG stubs on reload");

    ecc_placeopt_native::resetData();
    fs::remove_all(work_dir);
    std::cout << "test_export_sanitizer PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    ecc_placeopt_native::resetData();
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    std::cerr << "test_export_sanitizer FAILED: " << ex.what() << "\n";
    return 1;
  }
}
