import cv2
import os
import time
import json
import numpy as np

# ==============================
# 读取配置
# ==============================
with open("config1.json", "r") as f:
    config = json.load(f)

USE_CAMERA = config.get("USE_CAMERA", False)
CAMERA_IP = config.get("CAMERA_IP")
CAMERA_USER = config.get("CAMERA_USER")
CAMERA_PASS = config.get("CAMERA_PASS")
CAMERA_CHANNEL = config.get("CAMERA_CHANNEL", 1)
VIDEO_PATH = config.get("VIDEO_PATH", None)
CAMERA_PARAM_FILE = config.get("CAMERA_PARAM_FILE")

# ==============================
# 构造 RTSP 地址（与原脚本保持一致）
# ==============================
rtsp_url = f"rtsp://{CAMERA_USER}:{CAMERA_PASS}@{CAMERA_IP}/h264/ch{CAMERA_CHANNEL}/sub/av_stream"

if USE_CAMERA:
    print(f"🎥 正在连接摄像头: {rtsp_url}")
    cap = cv2.VideoCapture(rtsp_url)
else:
    print(f"🎬 读取视频文件: {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ 无法打开视频源")
    exit()

# ==============================
# 加载或跳过去畸变参数
# ==============================
if not os.path.exists(CAMERA_PARAM_FILE):
    print("⚠️ 未检测到标定参数，当前视频将不去畸变")
    undistort = False
else:
    params = np.load(CAMERA_PARAM_FILE)
    print("📦 参数文件包含键:", params.files)
    camera_matrix = params['camera_matrix']
    dist_coeffs = params['dist_coeffs']
    undistort = True
    print(f"✅ 已加载相机标定参数: {CAMERA_PARAM_FILE}")

# ==============================
# 拍照保存目录
# ==============================
save_dir = "captured_images"
os.makedirs(save_dir, exist_ok=True)

print("📷 预览中... 按【空格】拍照，按【Q】退出")

# ==============================
# 主循环
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ 视频中断或结束")
        break

    # 去畸变
    if undistort:
        frame = cv2.undistort(frame, camera_matrix, dist_coeffs)

    cv2.imshow("Camera Preview", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = f"{save_dir}/{CAMERA_IP}.jpg"
        cv2.imwrite(path, frame)
        print(f"✅ 已保存: {path}")

    elif key == ord('q'):
        print("👋 结束")
        break

cap.release()
cv2.destroyAllWindows()
