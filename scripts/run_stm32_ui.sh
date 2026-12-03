#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
pipeline='v4l2src device=/dev/video7 ! video/x-raw,format=YUY2,width=320,height=240,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR ! queue max-size-buffers=1 leaky=downstream ! appsink drop=true max-buffers=1 sync=false'
exec taskset -c 0 python3 interfaz/interfaz.py --pose-backend stai-npu \
    --npu-model /usr/local/x-linux-ai/pose-estimation/models/yolov8n_pose/yolov8n_256_quant_pt_uf_pose_coco-st.nb \
    --gstreamer "$pipeline" --audio-cpu 1 --fifo-priority 90 \
    --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3 --wearable ble "$@"
