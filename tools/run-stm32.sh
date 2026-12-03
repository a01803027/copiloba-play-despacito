#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != aarch64 ]; then
    printf '%s\n' 'Este lanzador requiere Linux AArch64.' >&2
    exit 2
fi

build=${CV_DAW_BUILD_DIR:-$root/realtime/build-stm32}
engine=$build/cv-daw-engine
library=$build/libcv_daw_ipc.so
if [ ! -x "$engine" ] || [ ! -r "$library" ]; then
    printf 'Faltan el motor y la biblioteca IPC en %s\n' "$build" >&2
    exit 2
fi
cd "$root"
exec "${CV_DAW_PYTHON:-python3}" -m composer.performance \
    --no-window --engine "$engine" --library "$library" "$@"
