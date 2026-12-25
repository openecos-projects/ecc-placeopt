# GPU Build and Runtime Support

`ecc-placeopt` supports optional CUDA acceleration for analytical placement kernels, differentiable timing propagation, cell modeling, and GPU-accelerated detailed-placement passes (`k-reorder`, `independent set matching`, `global swap`).

## Execution Device Boundaries

| Stage / Operator | Execution Device |
| --- | --- |
| Pin positions, WA/LSE wirelength, HPWL, density / DCT / electric force, boundary projection | Follows placement tensor device (`cpu` or `cuda`) |
| L-shape translation/compaction, electric-field and endpoint gradients | CUDA (FLUTE tree construction and Steiner CPU backward bridge automatically across device transfers) |
| Scalar / sparse LUT timing propagation, cell/net AAT, hard/smooth scatter, slew, electrical terms | Follows `timing_propagation_device` (`inherit`, `cpu`, or `cuda`) |
| Piecewise cell model, size-interpolated pin model, action gradients and selection | CUDA (table fitting runs on CPU; lookup tables are cached per device) |
| Candidate / segment-count providers and virtual density | Differentiable portions follow placement/timing device; discrete selection and physical commits run on CPU |
| Database I/O (LEF/DEF/Liberty/SDC), FLUTE topology, legalization | CPU (batched device transfers on entry/exit) |
| Detailed placement (`k-reorder`, ISM, global swap) | Dispatches to CUDA kernels when tensors reside on GPU |
| Global routing (`gpugr_backend`) | `cpu_pr_maze` (CPU owner; `gpugr_backend=cuda` is explicitly rejected) |

## Configuration

Enable CUDA execution via placement configuration JSON:

```json
{
  "gpu": 1,
  "gpu_id": 0,
  "timing_propagation_device": "cuda",
  "gpugr_backend": "cpu_pr_maze"
}
```

- `timing_propagation_device="inherit"` tracks the active placement device.
- `gpu_id` is the logical GPU index after `CUDA_VISIBLE_DEVICES` filtering (for example, `CUDA_VISIBLE_DEVICES=4,5` with `"gpu_id": 1` selects physical GPU 5).
- For static-placement timing-driven flows (`"gpu": 0`), setting `"timing_propagation_device": "cuda"` still accelerates differentiable timing and sizing operators on GPU.

## Building with CUDA Enabled

Requires CUDA Toolkit 12.x and a C++11-ABI-compatible CUDA build of LibTorch (`Torch_DIR`), plus a matching C++20 host compiler (`CMAKE_CUDA_HOST_COMPILER`):

```bash
cmake -S . -B build-gpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DECC_PLACEOPT_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)" \
  -DTorch_DIR="<path-to-cuda-libtorch>/share/cmake/Torch" \
  -DEccToolsPlaceopt_DIR="<path-to-ecc-tools-build>/EccToolsPlaceopt"
cmake --build build-gpu -j "$(nproc)"
```

Verify CUDA kernels with CTest:

```bash
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-gpu -R '^cuda_' --output-on-failure
```

## Relocatable CUDA Driver Preload Wrapper

When `ECC_PLACEOPT_ENABLE_CUDA=ON`, `cmake --install` installs:

- `<prefix>/libexec/ecc-placeopt/ecc-placeopt` (real ELF executable)
- `<prefix>/lib/ecc-placeopt/libecc_cuda_driver_init.so` (built from `app/cuda_driver_init.c`)
- `<prefix>/bin/ecc-placeopt` (relocatable wrapper script)

At runtime, the wrapper checks for `/dev/nvidiactl` and the host `libcuda.so.1` (or an explicit `ECC_PLACEOPT_CUDA_DRIVER_LIBRARY` override) when `CUDA_VISIBLE_DEVICES` does not disable GPUs, and preloads the CUDA driver initializer before executing the binary. On CPU-only hosts without an NVIDIA driver, the wrapper passes through cleanly, and `--version` never triggers GPU driver probing.
