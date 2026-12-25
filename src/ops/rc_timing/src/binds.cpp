#include <torch/torch.h> // Includes pybind11
#include <math.h>  // was included by Python.h

// Include headers for all operators
#include "rc_timing.hh"

// Define the module entry point
// TORCH_EXTENSION_NAME is defined during the build process (in setup.py)
