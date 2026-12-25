#pragma once

// Kernel DSOs upstream reused their C++ entry point names. CUDA static
// libraries are built in DreamPlaceCuda so one native process can own both
// implementations. The adapter dispatches on the live tensor's device.
#if ECC_PLACEOPT_HAS_CUDA
#define ECC_PLACEOPT_DISPATCH(tensor, function, ...) \
  ((tensor).is_cuda() ? ::DreamPlaceCuda::function(__VA_ARGS__) \
                      : ::DreamPlace::function(__VA_ARGS__))
#define ECC_PLACEOPT_DISPATCH_NAMED(tensor, cpu, cuda, ...) \
  ((tensor).is_cuda() ? ::DreamPlaceCuda::cuda(__VA_ARGS__) \
                      : ::DreamPlace::cpu(__VA_ARGS__))
#define ECC_PLACEOPT_NATIVE_DISPATCH(tensor, cpu, cuda, ...) \
  ((tensor).is_cuda() ? ::cuda(__VA_ARGS__) : ::cpu(__VA_ARGS__))
#else
#define ECC_PLACEOPT_DISPATCH(tensor, function, ...) ::DreamPlace::function(__VA_ARGS__)
#define ECC_PLACEOPT_DISPATCH_NAMED(tensor, cpu, cuda, ...) ::DreamPlace::cpu(__VA_ARGS__)
#define ECC_PLACEOPT_NATIVE_DISPATCH(tensor, cpu, cuda, ...) ::cpu(__VA_ARGS__)
#endif
