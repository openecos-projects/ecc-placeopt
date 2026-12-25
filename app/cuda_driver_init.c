/* Optional preload for a Nix ELF executable using the host NVIDIA driver.
 * Build: cc -shared -fPIC -O2 cuda_driver_init.c -Wl,--no-as-needed
 *        /path/to/host/libcuda.so.1 -ldl -o cuda_driver_init.so
 * The driver must be a DT_NEEDED dependency so its constructors run first.
 * Set ECC_PLACEOPT_CUDA_DRIVER_LIBRARY to the host libcuda.so.1 pathname.
 * This initializes the driver before the wheel's CUDA runtime resolves its
 * entry points. It does not retry, select a device or change computation.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

__attribute__((constructor)) static void initialize_host_cuda_driver(void) {
  const char *path = getenv("ECC_PLACEOPT_CUDA_DRIVER_LIBRARY");
  void *handle = dlopen(path ? path : "libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  int (*initialize)(unsigned) = handle ? (int (*)(unsigned))dlsym(handle, "cuInit") : NULL;
  if (!initialize) {
    fputs("CUDA bootstrap: cannot load host cuInit\n", stderr);
    return;
  }
  int result = initialize(0);
  if (result) fprintf(stderr, "CUDA bootstrap: cuInit failed (%d)\n", result);
}
