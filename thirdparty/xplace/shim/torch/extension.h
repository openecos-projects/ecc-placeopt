#pragma once
// ecc-placeopt: the vendored Xplace router and parser use only ATen/LibTorch
// C++ types from torch/extension.h; this shim drops its pybind11 part.
#include <torch/torch.h>
