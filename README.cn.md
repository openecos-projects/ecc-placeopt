# ecc-placeopt

[![Release](https://img.shields.io/badge/Release-v0.1.0-brightgreen.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![Nix](https://img.shields.io/badge/Nix-Flake-5277C3.svg)](flake.nix)

[English Documentation](README.md)

**`ecc-placeopt`** 是面向 [**ECOS Chip Compiler (ECC)**](https://github.com/openecos-projects/ecc) 的独立、零 Python 依赖的 C++20 / CUDA 物理实现引擎。它通过单一内存态进程**全面替代旧版 Python `ecc-dreamplace` 与外部 `ecc-sizer`**，完整覆盖全局布局、物理综合（PhySyn）、拥塞驱动优化、合法化、详细布局、有用时钟偏斜 CTS、3D 全局布线、Post-CTS / Post-GR 时序与 Hold 收敛以及原生详细布线（iRT）交付。

引擎直接链接 LibTorch C++（CPU / CUDA 后端）与 **ECC-Tools** 原生 C++ 设计数据库及 `iECO` 会话（`EccTools::placeopt_native`、`EccTools::ieco`，支持可选 OpenSTA 时序后端），彻底消除对 Python、`pybind11` 和 `libtorch_python` 的运行时依赖。

---

## 核心特性（`v0.1.0`）

- **纯 C++20 运行时**：零 `libpython` / `pybind11` / `libtorch_python` 依赖（由 CTest 与安装后 ELF 审计强制校验）。
- **单进程统一物理实现流（`--mode unified_flow`）**：
  - **粗全局布局与物理综合（`PhySyn` / `PhyMap`）**：融合平滑 Steiner Star 时序驱动布局、带形式化等价性验证（CEC）的物理视角低栈重组以及两级高扇出网络（HFN）缓冲。
  - **精全局布局、在环 ConeOpt 与合法化**：FastEGR/ExactEgr 3D 拥塞膨胀、在环 ConeOpt 与 DRV/VT 优化、D-metric 与增量 Abacus 合法化以及时序驱动详细布局。
  - **时钟树综合与有用偏斜（Useful Skew）**：Pre-CTS 双向有用偏斜规划直连原生 `iCTS` 目标延迟、极性感知时钟缓冲与 Post-CTS 建立/保持时间与面积收敛。
  - **3D 静电 CapTable 寄生模型（`CapTable3DModel`）**：原生 `.captbl` 解析与 3D GCell 占用率建模、电源地（PG）金属条带占用修正、双角建立/保持温度缩放（`--captbl`、`--early-res-captbl`、`--late-temp-c`、`--early-temp-c`）及 GR→DR 绕线余量建模。
  - **Post-GR 时序/Hold 收敛与详细布线交付**：3D 增量 ExactEgr、双角 OpenSTA 建立/保持/DRV/VT/Useful-Skew 收敛，以及原生 `iRT` 详细布线（`--dr-mode fresh|resident|verified-native-gr`）。
- **分阶段与兼容模式**：
  - 统一子流程：`place_opt_unified`、`ccopt_unified`、`route_opt_unified`，支持 `--stop-after` / `--resume-from` 阶段断点与结构化 `--telemetry-json`。
  - 独立步骤兼容模式：`placement`、`legalization`、`macro_placement`（支持 `--macro-tcl`）、`diff_sizing`、`diff_opt`。
- **可重定位便携发布包**：`$ORIGIN` RPATH 清理、内置 FLUTE 查找表、可选全量依赖打包（`-DECC_PLACEOPT_BUNDLE_RUNTIME=ON`）与 glibc 打包（`-DECC_PLACEOPT_BUNDLE_GLIBC=ON`）、严格非 Nix 便携性审计及 `build-manifest.json` 溯源清单。

---

## 快速开始

### 1. 从源码编译（CPU Release）

```bash
cmake -S . -B build-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTorch_DIR=/path/to/libtorch/share/cmake/Torch \
  -DEccToolsPlaceopt_DIR=/path/to/ecc-tools-build/EccToolsPlaceopt

cmake --build build-cpu -j "$(nproc)"
ctest --test-dir build-cpu --output-on-failure
```

如需与 `ecc-tools` 联合源码构建，可传入 `-DECC_TOOLS_SOURCE_DIR=/path/to/ecc-tools`（启用可选 GPLv3 OpenSTA 时序后端时配合 `-DIECO_ENABLE_OPENSTA=ON`）。CUDA、Nix（`nix develop`）、Docker FHS 与独立压缩包发布（`./tools/package_release.sh`）详见 [构建与打包指南](docs/build-and-packaging.md)。

### 2. 运行统一 P&R 流程

```bash
ecc-placeopt --mode unified_flow \
  --config dreamplace_ecc.json \
  --db-config db_ecc.json \
  --sizer-config sizer_ecc.json \
  --cts-config cts_ecc.json \
  --rt-config routing_ecc.json \
  --def input.def \
  --design top_module \
  --sta-backend opensta \
  --sta-threads 8 \
  --rt-threads 8 \
  --min-lib corner_min.lib \
  --captbl Cworst.captbl \
  --early-res-captbl Cbest.captbl \
  --early-temp-c -40 \
  --min-route-layer MET2 \
  --max-route-layer MET5 \
  --output-def output/top_module.def \
  --output-verilog output/top_module.v \
  --telemetry-json output/telemetry.json
```

查看完整命令行选项与版本信息：

```bash
ecc-placeopt --help
ecc-placeopt --version
```

---

## 文档导航

- [架构总览](docs/architecture.md)
- [命令行与配置参考](docs/cli-and-config.md)
- [CapTable 3D RC 建模指南](docs/captbl-3d-rc.md)
- [从 `ecc-dreamplace` 与 `ecc-sizer` 迁移至 `ecc-placeopt`](docs/migration-from-dreamplace-sizer.md)
- [构建、测试与发布打包指南](docs/build-and-packaging.md)
- [GPU 支持与设备边界](docs/gpu-support.md)
- [更新日志 (CHANGELOG)](CHANGELOG.md)

---

## 许可证与第三方声明

`ecc-placeopt` 采用 **Apache License 2.0** 开源协议，详见 [LICENSE](LICENSE)。第三方组件与归属声明见 [NOTICE](NOTICE) 及 [thirdparty/README.md](thirdparty/README.md)。

> **可选 OpenSTA 后端说明**：当 `ecc-tools` 启用 `-DIECO_ENABLE_OPENSTA=ON` 构建时，链接的 OpenSTA 时序后端遵循 **GPLv3** 协议；关闭该选项时仅使用原生 `iSTA` 时序后端。
