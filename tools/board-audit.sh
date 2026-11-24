#!/bin/sh
# Inventario de solo lectura. Continúa si la imagen no trae una herramienta.
set -u

probe() {
    printf '\n$'
    printf ' %s' "$@"
    printf '\n'
    if command -v "$1" >/dev/null 2>&1; then
        "$@" || printf 'Consulta incompleta (código %s)\n' "$?"
    else
        printf 'Herramienta ausente: %s\n' "$1"
    fi
}

probe uname -a
probe cat /etc/os-release
if [ -r /proc/device-tree/model ]; then
    printf 'Modelo: '
    tr -d '\000' </proc/device-tree/model
    printf '\n'
fi
probe cat /sys/devices/system/cpu/online
probe lscpu
probe free -h
probe df -h / /dev/shm
probe lsblk
probe id
probe ip -br addr
probe ip route
probe ss -lnt
probe cat /proc/asound/cards
probe aplay -l
probe aplay -L
probe v4l2-ctl --list-devices
probe gst-inspect-1.0 v4l2src
for camera in /dev/video*; do
    [ -c "$camera" ] || continue
    probe v4l2-ctl -d "$camera" --list-formats-ext
    probe v4l2-ctl -d "$camera" --list-ctrls-menus
done
probe x-linux-ai -v
if command -v ldconfig >/dev/null 2>&1; then
    printf '\nBibliotecas registradas relacionadas con audio e IA\n'
    ldconfig -p | grep -Ei 'asound|rubberband|tensorflow|vx_delegate|openvx|galcore|ethosu' || :
fi
for tool in python3 c++ cmake pkg-config; do
    probe "$tool" --version
done
probe python3 -c 'import importlib, sys
print(sys.executable)
for name in ("numpy", "cv2", "mediapipe", "tflite_runtime"):
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, "__version__", ""), getattr(module, "__file__", ""))
        if name == "cv2":
            print(*(line.strip() for line in module.getBuildInformation().splitlines()
                    if "GStreamer" in line or "v4l" in line), sep="\n")
        if name == "mediapipe":
            print("Tasks:", hasattr(module, "tasks"), "Solutions:", hasattr(module, "solutions"))
    except Exception as exc:
        print(name, type(exc).__name__, str(exc))'
probe sh -c 'printf "RTPRIO: "; ulimit -r; printf "MEMLOCK: "; ulimit -l'
probe cat /sys/kernel/realtime
probe cat /sys/devices/system/cpu/isolated
probe cat /proc/sys/kernel/sched_rt_runtime_us
probe sh -c 'grep -E "^(Cpus_allowed_list|CapEff):" /proc/self/status'
