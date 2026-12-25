# 第三方库与本地适配头

内核与配置代码依赖的第三方源码如下，随仓库提供以便独立开源构建（详见根目录 `NOTICE` 与 `LICENSE`）：

| 目录 | 来源 | 版本 | 许可证 | 使用者 |
| --- | --- | --- | --- | --- |
| `Limbo/` | ECC-DreamPlace `thirdparty/Limbo`（精简子集，见 `Limbo/ECC_VENDORED.md`） | Limbo `4cf5d2cd`，LEMON 1.3.1 | MIT；LEMON 为 Boost-1.0 | `macro_legalize`、`independent_set_matching` |
| `flute/` | ECC-DreamPlace `thirdparty/flute` | 参照提交 | FLUTE Attribution Assurance（见 `flute/LICENSE`） | `steiner_topo`、`rmst_wl`、`rc_timing`、`timing_propagation` |
| `lap/` | 本仓库自研 Apache-2.0 最小加权二分图匹配头文件 | 自研 | Apache-2.0 | `independent_set_matching`（替代原 GPL-2.0 `munkres-cpp` 接口） |
| `json/` | ECC-Tools `src/third_party/json`（参照提交 `ccf873a9`） | nlohmann/json 3.10.3 | MIT | `Params` 与配置读写 |
| `xplace/` | ECC-DreamPlace 子模块 `thirdparty/xplace`（`Xplace` 精简子集） | `UPSTREAM_COMMIT` | BSD-3-Clause；FLUTE 为 ISU BSD-3；lefdef 为 Apache-2.0 | P6 GPUGR（`ops/gpugr/xplace_router`） |
| `cub/` | `NVlabs/cub`（`cub/` 与许可文件） | `c3cceac1`（v1.8.0） | BSD-3-Clause | CUDA 内核（CUDA ≥ 11 优先使用工具链自带 CUB） |
| `x86-simd-sort/`、`numpy/` | 矢量化排序与数组辅助头文件 | — | BSD-3-Clause | `numpy_argsort` |

注：`flute/LICENSE` 含署名声明与商业使用通知条款，对外商业分发前请一并核对根目录 `NOTICE`。
