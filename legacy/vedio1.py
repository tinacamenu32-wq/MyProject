import cv2
import os
import time
import json
import numpy as np
import threading

# ==============================
# 🔧 读取配置
# ==============================
with open("config2.json", "r") as f:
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
# 🎥 摄像头读取线程类
# ==============================
class CameraThread(threading.Thread):
    def __init__(self, index, source):
        super().__init__()
        self.index = index
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.frame = None
        self.running = True
        if not self.cap.isOpened():
            print(f"❌ 无法打开视频源 {index}: {source}")
            self.running = False
        else:
            print(f"✅ 摄像头 {index} 已连接")

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame
            else:
                # 若丢帧，保持上一次的图像
                time.sleep(0.01)

    def get_frame(self):
        return self.frame

    def stop(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


# ==============================
# 初始化摄像头线程
# ==============================
threads = []
frame_ws, frame_hs = [], []

for i, cam_ip in enumerate(CAMERA_IP_LIST):
    if USE_CAMERA:
        rtsp_url = f"rtsp://{CAMERA_USER}:{CAMERA_PASS}@{cam_ip}/h264/ch{CAMERA_CHANNEL}/sub/av_stream"
        source = rtsp_url
    else:
        source = VIDEO_PATH_LIST[i]

    t = CameraThread(i, source)
    t.start()
    threads.append(t)

    # 临时打开一次读取分辨率
    cap_tmp = cv2.VideoCapture(source)
    w = int(cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    frame_ws.append(w)
    frame_hs.append(h)
    cap_tmp.release()

# ==============================
# 创建输出文件
# ==============================
output_dir = os.path.join(OUTPUT_ROOT, time.strftime("record_%Y%m%d_%H%M%S"))
os.makedirs(output_dir, exist_ok=True)

outs = []
for i in range(len(threads)):
    save_path = os.path.join(output_dir, f"camera_{i}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(save_path, fourcc, TARGET_FPS, (frame_ws[i], frame_hs[i]))
    outs.append(out)

print("🎬 开始录制（按 Q 或 ESC 退出）...")

# ==============================
# 主循环：同步采样录制
# ==============================
interval = 1.0 / TARGET_FPS
last_time = time.time()

while True:
    now = time.time()
    if now - last_time < interval:
        time.sleep(0.001)
        continue
    last_time = now

    for i, t in enumerate(threads):
        frame = t.get_frame()
        if frame is None:
            frame = np.zeros((frame_hs[i], frame_ws[i], 3), dtype=np.uint8)
            cv2.putText(frame, "Waiting for frame...", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        outs[i].write(frame)
        cv2.imshow(f"Camera {i}", frame)

    if cv2.waitKey(1) & 0xFF in [ord('q'), 27]:
        break

# ==============================
# 清理资源
# ==============================
for t in threads:
    t.stop()
for out in outs:
    out.release()
cv2.destroyAllWindows()

print(f"✅ 两路视频已保存到: {output_dir}")
