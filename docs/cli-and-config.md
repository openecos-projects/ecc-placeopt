# CLI & Configuration Reference (`v0.1.0`)

`ecc-placeopt` exposes a single standalone binary with both unified single-process P&R modes and standalone step-compatible modes. Run `ecc-placeopt --help` for the complete built-in flag summary and `ecc-placeopt --version` for build provenance.

---

## Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | Success (including `--help`, `-h`, `--version`, clean `--stop-after <stage>`, or skipped empty `macro_placement`) |
| `1` | Runtime or flow failure (details logged to stderr and recorded in `failure_reason` of `--telemetry-json` / `--ppa`) |
| `2` | CLI syntax error, missing required arguments, invalid parameter values, or unsupported `--mode` |

---

## Modes (`--mode`)

### Unified Single-Process Modes (`EccTools::ieco`)

| Mode | Default Stage Span | Description |
| --- | --- | --- |
| `unified_flow` | `preplace` → `detailed_route` | Full single-process physical flow (GP, PhySyn, Midplace, Fine GP + In-Loop ConeOpt, Legalize/Opt, iCTS, Post-CTS, GR, Post-GR, iRT DR) |
| `place_opt_unified` | `preplace` → `legalize` | Placement, physical synthesis, routability, legalization, DP, and pre-CTS closure |
| `ccopt_unified` | `cts` → `post_cts` | Useful-skew CTS realization and Post-CTS timing/hold closure |
| `route_opt_unified` | `global_route` → `detailed_route` | 3D GR, Post-GR setup/hold/DRV/VT/useful-skew closure, and detailed routing |

### Standalone Step-Compatible Modes

| Mode | Required Inputs | Description |
| --- | --- | --- |
| `macro_placement` | `--config`, `--db-config`, `--def`, `--design` | Macro-only placement; writes frozen macro Tcl with `--macro-tcl` |
| `placement` | `--config`, `--db-config`, `--def`, `--design` | Analytical global placement, legalization, and detailed placement |
| `legalization` | `--config`, `--db-config`, `--def`, `--design` | Geometry-only Abacus legalization (preserves netlist/timing) |
| `diff_sizing` | `--config`, `--db-config`, `--def`, `--design` | Standalone differentiable/discrete gate sizing |
| `diff_opt` | `--config`, `--db-config`, `--def`, `--design` | Standalone joint differentiable sizing & buffering |

---

## Core CLI Flags

### Required & Output Arguments
- `--mode <mode>`: Execution mode (see table above).
- `--db-config <db.json>`: ECC design database configuration (tech LEF, cell LEFs, optional default libs/SDC).
- `--def <input.def>`: Input DEF file.
- `--design <name>`: Top module name.
- `--config <dreamplace.json>`: Placement engine configuration JSON (required for non-unified modes and for `unified_flow` starting before `legalize`).
- `--output-def <out.def>`, `--output-verilog <out.v>`: Final output DEF and gate-level Verilog. When `--checkpoint-dir` also writes `final.{def,v}`, final artifacts are materialized via hardlink/copy without duplicate serialization.
- `--macro-tcl <out.tcl>`: Fixed-macro placement Tcl (`macro_placement` mode).
- `--result-dir <dir>`: Working directory for placement engine scratch artifacts.
- `--ppa <ppa.json>`: Summary PPA / telemetry output JSON.
- `--telemetry-json <telemetry.json>`: Per-stage unified flow telemetry JSON.
- `--set key=<json>` (repeatable): Override any `dreamplace.json` parameter (supports nested `global_place_stages.<i>.<field>=<val>`).

### Stage Checkpoints (`unified_flow` modes)
- `--stop-after <stage>`: Stop cleanly after `preplace`, `coarse_place`, `midplace`, `legalize`, `cts`, `post_cts`, `global_route`, `post_gr`, or `detailed_route`.
- `--resume-from <stage>`: Resume directly at the named stage from the input DEF.
- `--checkpoint-dir <dir>`: Write per-stage `<stage>.def` and `<stage>.v` checkpoints (omit in production runs to avoid intermediate disk I/O).

### Timing, Libraries & 3D CapTable RC
- `--sta-backend <ista_inc|opensta>`: Incremental STA backend (`opensta` requires `IECO_ENABLE_OPENSTA=ON` in `ecc-tools`).
- `--sta-threads <N>`: OpenSTA thread count.
- `--sta-delay-calc <dmp_ceff_elmore|arnoldi>`: OpenSTA delay calculator (requires `--sta-backend opensta`).
- `--lib <typ.lib>` (repeatable): Primary/late-corner Liberty files (overrides `db.json`).
- `--link-lib <ref.lib>` (repeatable): Additional OpenSTA link-only Liberty files.
- `--min-lib <min.lib>` (repeatable): Early/hold-corner Liberty files for dual-corner optimization.
- `--sdc <design.sdc>`, `--min-sdc <hold.sdc>`: Late and optional early-corner SDC constraints.
- `--test-sdc <setup.sdc>`, `--test-min-sdc <hold.sdc>`: Optional test-mode SDC pair for Post-GR hold guard.
- `--dont-use <glob>` (repeatable): Wildcard cell exclusion patterns (e.g. `*DLY*`).
- `--spef <setup.spef>`, `--min-spef <hold.spef>`: Authoritative SPEF (`.spef` or `.spef.gz`).
- `--sizer-config <sizer.json>`: Unified RC, CapTable, temperature, margin, and `dont_use` JSON (see schema below).
- `--captbl <late.captbl>`: Late/setup-corner `.captbl` file for the 3D Electrostatic CapTable RC Model (`CapTable3DModel`).
- `--early-captbl <early.captbl>`: Early/hold-corner `.captbl` (both R and C).
- `--early-res-captbl <early_res.captbl>`: Early/hold-corner `.captbl` applied to resistance only (recommended default for hold signoff correlation).
- `--late-temp-c <celsius>` (default `25.0`), `--early-temp-c <celsius>` (default `-40.0`): Metal sheet-resistance temperature scaling.
- `--hold-margin <ns>`, `--slew-margin <frac|pct>`, `--cap-margin <frac|pct>`, `--max-fanout <N>`, `--max-utilization <ratio>` (default `0.96`).

### Placement, Physical Synthesis & In-Loop ConeOpt
- `--s4-dmetric-mainline <0|1>` (default `1`): Coalesced smooth-Steiner StarTdp + D-metric legalization.
- `--enable-fast-egr <0|1>` (default `1`), `--disable-gp-routability <0|1>` (default `0`): 3D FastEGR/ExactEgr GP L-shape & inflation routability.
- `--enable-coarse-fine-split <0|1>` (default `1`), `--deferred-midplace-opt <0|1>` (default `1`): Split Coarse GP → Physical-Lens Resyn → lightweight HFN Midplace → cold Fine GP.
- `--enable-midplace-lowstack-resyn <0|1>`, `--phase2-engine <skip|abc|physyn>`, `--phase2-max-cones <N>`, `--phase2-shadow <0|1>`.
- `--enable-two-tier-hfn <0|1>`, `--enable-preplace-drv <0|1>`, `--enable-midplace-resyn <0|1>`.
- `--s5b1-cone-opt <0|1>`, `--s5b1-cone-opt-windows <N>`, `--s5b1-cone-opt-area-budget <frac>`, `--s5b1-buffering <0|1>`.

### CTS, Routing & Post-GR
- `--cts-config <cts.json>`, `--cts-work-dir <dir>`: Native `iCTS` configuration and working directory.
- `--enable-pre-cts-useful-skew <0|1>` (default `1`), `--pre-cts-uskew-max-pull-ps <ps>`, `--pre-cts-uskew-max-push-ps <ps>`.
- `--enable-useful-skew <0|1>` (default `1`), `--enable-post-cts-opt <0|1>`, `--enable-hold-repair <0|1>` (default `1`).
- `--gr-router <exact_egr|fast_egr|irt>` (default `exact_egr`), `--early-exact-egr <0|1>` (default `1`).
- `--min-route-layer <name|idx>`, `--max-route-layer <name|idx>`.
- `--rt-config <routing.json>`, `--rt-threads <N>`, `--rt-temp-dir <dir>`.
- `--enable-detailed-route <0|1>`, `--dr-mode <fresh|resident|verified-native-gr>` (default `fresh`).

---

## Configuration Schemas

### Precedence Rule
Explicit CLI flags **always** override `--sizer-config` JSON values, which in turn override built-in defaults.

### `--sizer-config` (`sizer_ecc.json` / Unified RC Config)
```json
{
  "captbl": "/path/to/Cworst.captbl",
  "early_res_captbl": "/path/to/Cbest.captbl",
  "late_temp_c": 25.0,
  "early_temp_c": -40.0,
  "max_fanout": 32,
  "max_utilization": 0.96,
  "min_route_layer": "MET2",
  "max_route_layer": "MET5",
  "dont_use": ["*DLY*", "*SDFF*"],
  "setup_stage": {
    "slew_margin": 0.0,
    "cap_margin": 0.0,
    "placement_wire_rc": {
      "resistance_ohm_per_um": 0.85,
      "capacitance_pf_per_um": 0.00018
    },
    "global_routing_rc": {
      "layers": {
        "MET2": { "resistance_ohm_per_um": 0.90, "capacitance_pf_per_um": 0.00017 }
      },
      "vias": {
        "VIA1": { "resistance_ohm": 4.5 }
      }
    }
  },
  "hold_stage": {
    "hold_margin": 0.05,
    "global_routing_rc": { "layers": {}, "vias": {} }
  }
}
```

### `--telemetry-json` Output Schema
```json
{
  "design_name": "top_module",
  "completed": true,
  "stopped_after": "",
  "total_wall_ms": 123456.7,
  "stages": [
    {
      "stage": "post_gr",
      "wall_ms": 42000.0,
      "setup_wns_ps": -12.4,
      "setup_tns_ps": -85.1,
      "hold_wns_ps": 3.2,
      "hold_tns_ps": 0.0,
      "drv_slew": 0,
      "drv_cap": 0,
      "drv_fanout": 0,
      "legal": true,
      "legal_violations": 0,
      "alive_insts": 24500,
      "area_um2": 51200.4,
      "wirelength_dbu": 310220400,
      "gr_overflow": 0.0
    }
  ]
}
```

---

## Environment Variables

| Variable | Description |
| --- | --- |
| `ECC_PLACEOPT_SHARE_DIR` | Override `<prefix>/share/ecc-placeopt` resource directory |
| `ECC_PLACEOPT_FLUTE_LUT_DIR` | Override ICCAD2015 FLUTE lookup table directory |
| `ECC_PLACEOPT_XPLACE_FLUTE_DIR` | Override Xplace GPUGR FLUTE lookup table directory |
| `ECC_PLACEOPT_CUDA_DRIVER_LIBRARY` | Override host `libcuda.so.1` path for the CUDA launcher |
