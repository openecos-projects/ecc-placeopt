# 3D Electrostatic CapTable RC Model (`CapTable3DModel`)

`CapTable3DModel` (`include/ecc_placeopt/parasitics/captbl_3d_model.hpp`, `src/parasitics/captbl_3d_model.cpp`) provides flow-wide, PDK-agnostic 3D electrostatic RC extraction directly from standard `.captbl` files and native **`OPEN_CAPTAB 1.0`** (`.captab`) files across every stage of `unified_flow` (Midplace, In-Loop ConeOpt, Legalize, Pre-CTS, CTS, Post-CTS, Global Route, and Post-GR).

---

## Supported Formats (Auto-Detected)

`CapTable3DModel::loadFromFile()` / `parseFromString()` automatically detects the file format from its header, so `--captbl`, `--early-captbl`, and `--early-res-captbl` work identically on both formats:

1. **Native `OPEN_CAPTAB 1.0` (`.captab`)**:
   - Identified by header `FORMAT OPEN_CAPTAB 1.0` with `TEMP_C <T_nom>` (nominal temperature in °C).
   - **`BEGIN LAYER_RC` ... `END LAYER_RC`**:
     - `METAL <name> <min_w> <min_s> <gap_below> <gap_above|open> <r_sheet> [crt1 [crt2]]` — units: `um`, `ohm/sq`, `1/C`, `1/C^2`.
     - `VIA <name> <from> <to> <r_via> [c_via [crt1 [crt2]]]` — units: `ohm`, `fF/cut`, `1/C`, `1/C^2`.
   - **`BEGIN PREROUTE_CAP_TABLE` ... `END PREROUTE_CAP_TABLE`**:
     - Per-layer blocks (`LAYER <name>` ... `END LAYER`) with rows `<plate> <width> <space|inf> <c_ground> <c_below> <c_above> <c_lateral>` (`fF/um`, `c_total = c_ground + c_below + c_above + 2 * c_lateral`) across the four vertical plate configurations (`open`, `below`, `above`, `both`).
     - Evaluated directly via width and neighbor-track spacing (`s_j = j * P - W`) interpolation combined with bilinear 4-plate vertical grating shielding over `(s_below, s_above)`.
     - Characterized per-via `c_via` values are summed automatically in `viaCapF()`.
2. **Legacy `.captbl` (`PROCESS_VARIATION` + `BASIC_CAP_TABLE`)**:
   - Per-metal minimum width, minimum spacing, thickness, elevation (`height_um`), inter-layer dielectric gaps (`h_gap_below_um`, `h_gap_above_um`), and sheet resistance with quadratic thermal coefficients `(T_nom, ThermalC1, ThermalC2)`.
   - Minimum-width spacing rows `(space_um, cfrg_ff_per_um, cc_ff_per_um)`, 5-tier spacing tables `[minSp, 2x, 3x, 4x, iso]`, and automatic open-plate vs dual-plate vertical shielding floor detection.
   - Inter-layer via resistance from `VIA` blocks (with optional uniform cut-via cap fallback `via_cut_cap_ff`).

---

## Why `CapTable3DModel`?

Static 1D/2D `set_layer_rc` tables assume a single average wire density everywhere on the die, under-estimating coupling capacitance in dense routing regions and over-estimating it in sparse regions. `CapTable3DModel` computes spatially varying per-layer capacitance and resistance directly from:

1. **Parsed CapTable Physics (`.captbl` or `OPEN_CAPTAB 1.0` `.captab`)**:
   - Temperature-corrected sheet and via resistance `R(T) = R0 * (1 + crt1 * dT + crt2 * dT^2)` at drawn wire width (`R_sq(T) / W_drawn`).
   - Exact neighbor-track spacing interpolation (`s_j = j * P - W`) and 5-tier geometric spacing expectation (`u_sig = u^0.90`, `u_clk = u^2`).
   - Open-top vs dual-plate vertical shielding (4-plate bilinear blending for `OPEN_CAPTAB 1.0`; table-derived floors for `.captbl`).
   - Per-via resistance and cut-via capacitance (`R_via`, `C_via`).
2. **3D GCell Occupancy Field (`Grid3DUtil`)**:
   - Populated live from ExactEgr / iRT 3D global route demand and placement density, plus **`SPECIALNETS` power/ground (PG) metal stripe occupancy** so sparse signal regions still experience realistic PG coupling and shielding floors.
   - Inter-layer grating shielding `S_k = d_k / (d_k + (1 - d_k) * alpha_k)` using directional vertical gaps `H_{l,l-1}` and `H_{l,l+1}`.
3. **GR-to-DR Detour Calibration**:
   - Accounts for local detailed-routing detour/via expansion relative to global-route guides so Post-GR setup/DRV closure correlates cleanly with post-DR RCX signoff.

---

## Recommended Production Configuration

### Dual-Corner Setup + Hold (Recommended)

Pass the worst-case RC table (`.captbl` or `OPEN_CAPTAB 1.0` `.captab`) as `--captbl`, the best-case RC table as `--early-res-captbl` (resistance-only for conservative hold timing without under-predicting hold wire capacitance), and the cold hold temperature as `--early-temp-c`:

```bash
ecc-placeopt --mode unified_flow \
  ... \
  --captbl /path/to/pdk/rc/Cworst.captab \
  --early-res-captbl /path/to/pdk/rc/Cbest.captab \
  --late-temp-c 25 \
  --early-temp-c -40
```

Or declare the same fields in `--sizer-config` JSON:

```json
{
  "captbl": "/path/to/pdk/rc/Cworst.captab",
  "early_res_captbl": "/path/to/pdk/rc/Cbest.captab",
  "late_temp_c": 25.0,
  "early_temp_c": -40.0
}
```

### CLI Flag Reference

| Flag | Default | Behavior |
| --- | --- | --- |
| `--captbl <file>` | *(none)* | Primary (late/setup) `.captbl` or `OPEN_CAPTAB 1.0` `.captab` for both R and C |
| `--early-captbl <file>` | *(none)* | Early (hold) `.captbl` or `.captab` for both R and C |
| `--early-res-captbl <file>` | *(none)* | Early (hold) `.captbl` or `.captab` applied to resistance only (recommended over `--early-captbl` for hold margin safety) |
| `--late-temp-c <T>` | `25.0` | Setup-corner metal temperature in °C for sheet-resistance scaling `R(T) = R0 * (1 + c1*dT + c2*dT^2)` |
| `--early-temp-c <T>` | `-40.0` | Hold-corner metal temperature in °C |
| `--gr-setup-use-lef-rc <0\|1>` | `0` | Force Tech LEF unit RC on setup GR (legacy fallback) |

---

## Parasitic Source Fallback Hierarchy

`ParasiticEstimator` selects RC models in deterministic priority order:

1. **Authoritative SPEF** (`--spef` / `--min-spef`): Used verbatim when provided.
2. **3D Electrostatic CapTable RC Model (`CapTable3DModel`)**: Used across Placement, Midplace, In-Loop ConeOpt, Legalize, CTS, Post-CTS, and Post-GR whenever `--captbl` (or `sizer_ecc.json` `captbl`) is configured.
3. **Calibrated `sizer_ecc.json` Layer/Placement RC**: Used when no `.captbl` is provided (`setup_stage` / `hold_stage` `global_routing_rc` and `placement_wire_rc`).
4. **Tech LEF Unit RC**: Automatic fallback when neither `.captbl` nor `sizer_ecc.json` RC overrides are supplied.
