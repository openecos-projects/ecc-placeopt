# Architecture Overview

`ecc-placeopt` (`v0.1.0`) is a standalone C++20 / CUDA physical implementation engine built on LibTorch C++ and `EccTools` (`EccTools::placeopt_native` + `EccTools::ieco`). It runs the complete physical flow from post-floorplan DEF to routed DEF/Verilog in a single OS process with zero Python runtime dependencies.

---

## Unified Single-Process Flow (`--mode unified_flow`)

```text
Input DEF + LEF + Liberty + SDC + CapTable (.captbl)
  │
  ▼
[1] Preplace & Coarse Global Placement
    ├── Optional redundant-buffer removal & utilization guard
    └── Coarse GP (Coalesced Smooth-Steiner StarTdp + electrostatic density)
  │
  ▼
[2] Physical-Lens Resynthesis & Midplace
    ├── Early 3D ExactEgr RC attachment (3D Electrostatic CapTable RC Model, CapTable3DModel)
    ├── PhySyn / PhyMap loaded-cone resynthesis (formal ABC CEC + local sizing)
    └── Midplace two-tier HFN buffering
  │
  ▼
[3] Fine Global Placement, In-Loop ConeOpt & Legalization/DP
    ├── Cold Fine GP with FastEGR/ExactEgr 3D L-shape + area-inflation routability
    ├── In-Loop ConeOpt (setup/DRV/VT/buffering under congestion field)
    └── D-metric legalization + multi-path timing-driven Detailed Placement
  │
  ▼
[4] Pre-CTS Post-Placement Closure (`legalize`)
    ├── Early 3D ExactEgr RC + Incremental Abacus
    ├── Dynamic PhySyn + Batch Low-Stack Restructuring
    └── LR analytical sizing + Bonn-ROI ConeOpt + Area Recovery
  │
  ▼
[5] Useful-Skew Clock Tree Synthesis (`cts`)
    ├── Unboxed graph useful-skew solver + witness ICG splitting + hold rescue
    └── Native iCTS realization (clock footprint reservation, polarity-aware buffers, SkewBalancer)
  │
  ▼
[6] Post-CTS Closure (`post_cts`, dual-corner propagated clocks)
    └── 3D ExactEgr RC + Dynamic PhySyn + ConeOpt + Hold Repair + Area Recovery
  │
  ▼
[7] Global Route & Post-GR Closure (`global_route` → `post_gr`)
    ├── 3D ExactEgr / iRT global routing + CapTable3DModel (PG occupancy + detour margin)
    ├── Forward slew DRV repair + ConeOpt + RepeaterTreeOpt + VT polish
    └── Dual-corner Hold Repair + Post-GR Useful Skew + Zero-displacement polish
  │
  ▼
[8] Detailed Route Handoff (`detailed_route`)
    ├── --dr-mode fresh (default): clean iRT PA → GR → TA → DR → SpacingOpt from pre_dr.def
    ├── --dr-mode resident: hand off live native iRT global route guides directly to TA/DR
    └── --dr-mode verified-native-gr: native iRT GR barrier + zero-disp polish → TA/DR
  │
  ▼
Output Routed DEF + Verilog + Structured Telemetry JSON
```

---

## Core Architectural Layers

### 1. Live In-Memory Session (`EccTools::ieco`)
- **`ieco::DesignView`**: Mutable flat-indexed in-memory view over `iDB` with `O(1)` LIFO `EcoTransaction` rollback and zero-overhead `flushToIdb()`.
- **`ieco::TimingView`**: Pluggable incremental STA abstraction supporting:
  - **`opensta`** (`--sta-backend opensta`, dual-corner max/min, propagated clocks, CRPR, DMP-Ceff / Arnoldi delay calculation, and fast `TrialScope` speculative cone evaluation).
  - **`ista_inc`** (`--sta-backend ista_inc`, native incremental `iSTA` backend).
- **`ieco::RoutingView`**: Live 3D global routing view backing fast incremental `ExactEgr` (used in Midplace, In-Loop ConeOpt, Legalize, Post-CTS, and Post-GR) and native `iRT` global/detailed routing.

### 2. Parasitic & Legalization Services (`src/analysis/`, `src/parasitics/`, `src/legalizer/`)
- **`CapTable3DModel`** (`src/parasitics/captbl_3d_model.cpp`): Standalone generic 3D Electrostatic CapTable RC Model (`.captbl`) with 3D GCell utilization grids, `SPECIALNETS` PG occupancy, and dual-corner temperature-scaled resistance.
- **`ParasiticEstimator`** (`src/analysis/parasitic_estimator.cpp`): Unified placement-Steiner, 3D GR, and SPEF parasitic provider feeding `TimingView`.
- **`LocalConeEvaluator`** (`src/analysis/local_cone_evaluator.cpp`): Atomic trial transaction wrapper combining `EcoTransaction`, `IncrementalAbacus`, `ParasiticEstimator`, and `TimingView::TrialScope`.
- **`IncrementalAbacus`** (`src/legalizer/incremental_abacus.cpp`): Transactional cell-insertion/resize/move legalizer with density and displacement guards.

### 3. Optimization & Placement Engines (`src/opt/`, `src/ops/`, `src/flows/`)
- **Placement & Autograd Kernels (`src/ops/`, `src/place_obj/`, `src/non_linear_place/`)**: LibTorch C++ placement engine with CPU/CUDA symbol-isolated kernels (`DreamPlace` vs `DreamPlaceCuda` via `cmake/EccPlaceoptKernels.cmake`).
- **Physical Synthesis (`src/opt/phymap/`, `src/opt/resyn/`, `src/db/abc_bridge/`)**: ABC AIG bridge, `PhyMap` NLDM-aware mapper, `Phase2` / `Dynamic-PhySyn` loaded-cone resynthesis, and `Batch Low-Stack` path restructuring.
- **Timing, Buffering & Clock Optimization (`src/opt/repair/`, `src/opt/buffering/`, `src/clock/`)**: Analytical LR sizer, Bonn-ROI `ConeOpt` / `RepairSetup`, Van Ginneken / GOBI / `RepeaterTreeOpt` / `HFN` buffering, dual-corner `RepairHold`, `AreaRecovery`, and pre-/post-CTS `UsefulSkew` + `iCTS` driver.

---

## Repository Layout

```text
ecc-placeopt/
├── CMakeLists.txt                   # C++20 build, v0.1.0, EccTools & LibTorch wiring
├── LICENSE / NOTICE                 # MIT License & third-party attribution notices
├── flake.nix / flake.lock           # Reproducible Nix devShell & package derivation
├── cmake/                           # Kernel isolation, InstallPackage.cmake, Python-free audits
├── include/ecc_placeopt/            # Public C++ headers (config, flows, analysis, parasitics, opt, clock, legalizer)
├── src/                             # Core placement, parasitics, analysis, opt, clock, legalizer, flows
├── app/
│   ├── main.cpp                     # Standalone CLI entry point (`ecc-placeopt`)
│   ├── cuda_driver_init.c           # Host NVIDIA driver preload helper for CUDA installs
│   └── tools/                       # Optional dev/evaluation binaries (ECC_PLACEOPT_BUILD_DEV_TOOLS=ON)
├── thirdparty/                      # Vendored C/C++ deps (Limbo/LEMON, FLUTE, Xplace GPUGR, json, CUB, lap)
├── tests/                           # CTest unit, flow, CLI parity, and Python-free audit suite
├── tools/                           # Release packaging (`package_release.sh`), Docker FHS builder, check scripts
└── docs/                            # Production guides + historical migration notes
```

## Related Guides

- [CLI & Configuration Reference](cli-and-config.md)
- [CapTable 3D RC Guide](captbl-3d-rc.md)
- [Migration from `ecc-dreamplace` & `ecc-sizer`](migration-from-dreamplace-sizer.md)
- [Build, Test & Packaging Guide](build-and-packaging.md)
- [GPU Support & Device Boundaries](gpu-support.md)
