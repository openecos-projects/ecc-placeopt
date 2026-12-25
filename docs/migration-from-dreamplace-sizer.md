# Migration Guide: Replacing `ecc-dreamplace` & `ecc-sizer` with `ecc-placeopt`

`ecc-placeopt` `v0.1.0` completely replaces both legacy Python **`ecc-dreamplace`** and external **`ecc-sizer`** in [**ECOS Chip Compiler (ECC)**](https://github.com/openecos-projects/ecc). This guide maps every legacy step, configuration file, build dependency, and integration boundary to its clean `ecc-placeopt` replacement.

---

## 1. Legacy Steps vs. `ecc-placeopt` Replacement Contract

Legacy ECC ran 7 separate subprocess/Python steps with ~15 intermediate DEF/Verilog disk handoffs (`PREPLACE → PLACEMENT → DIFF_SIZING → CTS → LEGALIZATION → TIMING_OPT (setup Sizer + DreamPlace TDP + hold Sizer + DreamPlace Leg) → ROUTING`).

`ecc-placeopt` supports **two adoption paths**:

### Path A: Single-Process Unified P&R Lane (Recommended)

Replaces `PREPLACE`, `PLACEMENT`, `DIFF_SIZING`, `CTS`, `LEGALIZATION`, `TIMING_OPT`, and `ROUTING` with one in-memory `ecc-placeopt --mode unified_flow` invocation:

```bash
ecc-placeopt --mode unified_flow \
  --config <step>/config/dreamplace_ecc.json \
  --db-config <ws>/config/db_ecc.json \
  --sizer-config <ws>/config/sizer_ecc.json \
  --cts-config <ws>/config/cts_ecc.json \
  --rt-config <ws>/config/routing_ecc.json \
  --def <post_floorplan.def> \
  --design <top_module> \
  --sta-backend opensta \
  --sta-threads <N> \
  --rt-threads <N> \
  --min-lib <min.lib> \
  --captbl <Cworst.captbl> \
  --early-res-captbl <Cbest.captbl> \
  --early-temp-c -40 \
  --min-route-layer <MIN_LAYER> \
  --max-route-layer <MAX_LAYER> \
  --output-def <out.def> \
  --output-verilog <out.v> \
  --telemetry-json <telemetry.json>
```

### Path B: Drop-In Per-Step Replacement (Incremental Migration)

| Legacy ECC Step (`ToolName`) | Legacy Engine | `ecc-placeopt` Drop-In Replacement |
| --- | --- | --- |
| `MACRO_PLACEMENT` (`DREAMPLACE`) | Python `DreamplaceModule.run_macro_placement()` | `ecc-placeopt --mode macro_placement --config <dp.json> --db-config <db.json> --def <in.def> --design <top> --result-dir <work> --output-def <out.def> --macro-tcl <macro.tcl> --ppa <ppa.json>` |
| `PREPLACE` (`SIZER`) | `ecc-sizer` preplace pass | `ecc-placeopt --mode unified_flow --stop-after preplace ...` (or folded into `place_opt_unified`) |
| `PLACEMENT` (`DREAMPLACE`) | Python `DreamplaceModule.run_placement()` | `ecc-placeopt --mode place_opt_unified ...` (or legacy-compatible `--mode placement`) |
| `DIFF_SIZING` / `DIFF_OPT` (`DREAMPLACE`) | Python `run_diff_sizing` / `run_diff_opt` | **Superseded** by ExactEgr + OpenSTA In-Loop / Post-Placement ConeOpt inside `place_opt_unified` / `unified_flow` (standalone `--mode diff_sizing` / `diff_opt` retained for backwards compatibility) |
| `LEGALIZATION` (`DREAMPLACE`) | Python `DreamplaceModule.run_legalization()` | `ecc-placeopt --mode legalization --config <dp.json> --db-config <db.json> --def <in.def> --design <top> --result-dir <work> --output-def <out.def>` |
| `TIMING_OPT` (`SIZER` + `DREAMPLACE`) | Multi-pass `ecc-sizer` (setup + TDP + `-hold_only` + DRV retry + Leg) | `ecc-placeopt --mode ccopt_unified` (post-CTS) and `--mode route_opt_unified` (GR + Post-GR dual-corner setup/hold/DRV/useful-skew) |

---

## 2. Config & Artifact Mapping

| Legacy Input / Output | `ecc-placeopt` Mapping |
| --- | --- |
| `config/db_ecc.json` | `--db-config config/db_ecc.json` (unchanged schema) |
| `config/dreamplace_ecc.json` | `--config <step>/config/dreamplace_ecc.json` (unchanged schema; `--set key=val` overrides supported) |
| `config/sizer_ecc.json` | `--sizer-config config/sizer_ecc.json` (directly consumes `setup_stage`, `hold_stage`, `dont_use`, plus new optional `captbl`, `early_res_captbl`, `late_temp_c`, `early_temp_c`, `max_fanout`, `max_utilization`, `min_route_layer`, `max_route_layer`) |
| `sizer_setup.env_file` / `hold.env_file` / `*.cmd_file` / `*.rc_file` | **Eliminated** — replaced directly by `--sizer-config`, `--lib`, `--min-lib`, `--sdc`, `--captbl`, `--early-res-captbl` |
| `sizer.def.gz` / `sizer.v.gz` staging ping-pong | **Eliminated** — all setup/DP/hold/legalize edits stay in-memory inside `ieco::EcoSession` |
| `macro_location.tcl` | `--macro-tcl <path>` (identical format) |
| `final_ppa.json` & step metrics | `--ppa <path>` and `--telemetry-json <path>` (structured JSON with per-stage `wall_ms`, WNS/TNS, hold, DRV, legality, overflow) |

---

## 3. Packaging & Dependency Cleanup in `ecc`

When switching `ecc` from `ecc-dreamplace` + `ecc-sizer` to `ecc-placeopt`:

1. **`ecc/pyproject.toml`**:
   - Remove `"ecc-dreamplace==..."` from dependencies, `[tool.uv.sources]`, and workspace members (`chipcompiler/thirdparty/ecc-dreamplace`).
2. **`ecc/flake.nix`**:
   - Replace the `ecc-dreamplace` flake input and `ecc-sizer` runtime dependency with `ecc-placeopt` (built against `ecc-tools` with `-DIECO_ENABLE_OPENSTA=ON` when OpenSTA timing is enabled).
3. **`ecc/chipcompiler/pyinstaller_utils.py`**:
   - Remove `chipcompiler/thirdparty/ecc-dreamplace` and `chipcompiler/thirdparty/ecc-sizer` exclusions; bundle `<prefix>/bin/ecc-placeopt`, `lib/ecc-placeopt/`, and `share/ecc-placeopt/` under `_MEIPASS/ecc-placeopt/`.
4. **Adapter Module (`chipcompiler/tools/ecc_placeopt/`)**:
   - Locate `ecc-placeopt` in deterministic priority order:
     1. `ECC_PLACEOPT_BINARY`
     2. `CHIPCOMPILER_ECC_PLACEOPT_ROOT/bin/ecc-placeopt`
     3. Bundled `_MEIPASS/ecc-placeopt/bin/ecc-placeopt`
     4. `PATH` / active environment `<sys.prefix>/bin/ecc-placeopt`
   - Invoke `ecc-placeopt` via `subprocess.run`, check exit code (`0` = ok, `1` = flow failure, `2` = CLI/config error), and ingest `--telemetry-json` / `--ppa` directly into ECC's step metrics & diagnostics.
   - Remove `chipcompiler/tools/ecc_dreamplace/` and `chipcompiler/tools/ecc_sizer/` once the unified adapter passes ECC regression suites.
