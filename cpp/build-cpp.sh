#!/bin/bash

# Ensure ONNX Runtime is installed
if ! brew list onnxruntime &>/dev/null; then
    echo "Installing ONNX Runtime..."
    brew install onnxruntime
fi

# Get Homebrew prefix
BREW_PREFIX=$(brew --prefix)

# Verify ONNX Runtime installation
if [ ! -f "${BREW_PREFIX}/opt/onnxruntime/include/onnxruntime/onnxruntime_cxx_api.h" ]; then
    echo "Error: ONNX Runtime headers not found"
    exit 1
fi

if [ ! -f "${BREW_PREFIX}/opt/onnxruntime/lib/libonnxruntime.dylib" ]; then
    echo "Error: ONNX Runtime library not found"
    exit 1
fi

# Create and enter build directory
rm -rf build
mkdir build && cd build

# Configure and build
cmake .. -DCMAKE_PREFIX_PATH="${BREW_PREFIX}/opt/onnxruntime"
make -j$(sysctl -n hw.ncpu)

# Return to original directory
cd ..

echo "Build complete!"