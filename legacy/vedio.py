import cv2
import os
import time
import json
import numpy as np

# ==============================
# 🔧 读取配置
# ==============================
with open("config1.json", "r") as f:
    config = json.load(f)

USE_CAMERA = config.get("USE_CAMERA", False)
CAMERA_IP_LIST = config.get("CAMERA_IP")
CAMERA_USER = config.get("CAMERA_USER")
CAMERA_PASS = config.get("CAMERA_PASS")
CAMERA_CHANNEL = config.get("CAMERA_CHANNEL", 1)
VIDEO_PATH_LIST = config.get("VIDEO_PATH")
OUTPUT_ROOT = config.get("OUTPUT_ROOT")
TARGET_FPS = 25

# ==============================
# 初始化视频源
# ==============================
caps = []
frame_ws = []
frame_hs = []

for i, cam_ip in enumerate(CAMERA_IP_LIST):
    if USE_CAMERA:
        rtsp_url = f"rtsp://{CAMERA_USER}:{CAMERA_PASS}@{cam_ip}/h264/ch{CAMERA_CHANNEL}/sub/av_stream"
        print(f"🎥 连接摄像头 {i}: {rtsp_url}")
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    else:
        print(f"🎬 读取视频文件 {i}: {VIDEO_PATH_LIST[i]}")
        cap = cv2.VideoCapture(VIDEO_PATH_LIST[i])

    if not cap.isOpened():
        print(f"❌ 无法打开视频源 {i}")
        exit()

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    frame_ws.append(w)
    frame_hs.append(h)
    caps.append(cap)

# ==============================
# 创建输出视频
# ==============================
output_dir = os.path.join(OUTPUT_ROOT, time.strftime("record_%Y%m%d_%H%M%S"))
os.makedirs(output_dir, exist_ok=True)

outs = []
for i in range(len(caps)):
    save_path = os.path.join(output_dir, f"camera_{i}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(save_path, fourcc, TARGET_FPS, (frame_ws[i], frame_hs[i]))
    outs.append(out)

print("✅ 开始录制两个摄像头的视频（按 Q 或 ESC 退出）...")

while True:
    for i, cap in enumerate(caps):
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((frame_hs[i], frame_ws[i], 3), dtype=np.uint8)
        outs[i].write(frame)
        cv2.imshow(f"Camera {i}", frame)

    if cv2.waitKey(1) & 0xFF in [ord('q'), 27]:
        break

# ==============================
# 释放资源
# ==============================
for cap in caps:
    cap.release()
for out in outs:
    out.release()
cv2.destroyAllWindows()
print(f"✅ 两路视频已保存到: {output_dir}")
