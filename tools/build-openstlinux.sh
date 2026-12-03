#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
if [ "$(uname -s)" != Linux ] || [ -z "${SDKTARGETSYSROOT:-}" ]; then
    printf '%s\n' 'Abre un Linux compatible y carga el environment-setup del SDK de la imagen.' >&2
    exit 2
fi

toolchain=${OE_CMAKE_TOOLCHAIN_FILE:-}
if [ -z "$toolchain" ] && [ -n "${OECORE_NATIVE_SYSROOT:-}" ]; then
    toolchain=$OECORE_NATIVE_SYSROOT/usr/share/cmake/OEToolchainConfig.cmake
fi
if [ ! -r "$toolchain" ]; then
    printf '%s\n' 'Indica la ruta del OEToolchainConfig.cmake del SDK con OE_CMAKE_TOOLCHAIN_FILE.' >&2
    exit 2
fi

cmake -S "$root/realtime" -B "$root/realtime/build-stm32" \
    -DCMAKE_TOOLCHAIN_FILE="$toolchain" -DCMAKE_BUILD_TYPE=Release \
    -DCV_DAW_CORTEX_A35=ON -DCV_DAW_WITH_RUBBERBAND="${CV_DAW_WITH_RUBBERBAND:-OFF}"
cmake --build "$root/realtime/build-stm32" --parallel "${CV_DAW_BUILD_JOBS:-2}"
