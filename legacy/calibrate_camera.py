import cv2
import os
import time
import json
import glob
import numpy as np

# ==============================
# 🔧 读取配置
# ==============================
with open("config1.json", "r") as f:
    config = json.load(f)

USE_CAMERA = config.get("USE_CAMERA", False)
CAMERA_IP = config.get("CAMERA_IP_2")
CAMERA_USER = config.get("CAMERA_USER")
CAMERA_PASS = config.get("CAMERA_PASS")
CAMERA_CHANNEL = config.get("CAMERA_CHANNEL", 1)

# ==============================
# 📂 保存棋盘格照片目录
# ==============================
save_dir = "calibration2"
os.makedirs(save_dir, exist_ok=True)

# ==============================
# 😎 检查是否已有标定参数 → 可用于预览去畸变
# ==============================
CALIB_FILE = "camera_params_2.npz"
if os.path.exists(CALIB_FILE):
    params = np.load(CALIB_FILE)
    camera_matrix = params["camera_matrix"]
    dist_coeffs = params["dist_coeffs"]
    print(f"✅ 检测到已有标定参数，将对预览图去畸变: {CALIB_FILE}")

    def undistort_frame(frame):
        return cv2.undistort(frame, camera_matrix, dist_coeffs)
else:
    print("⚠️ 无标定参数，预览不去畸变")
    undistort_frame = lambda x: x

# ==============================
# 🎥 初始化视频源
# ==============================
if USE_CAMERA:
    rtsp_url = f"rtsp://{CAMERA_USER}:{CAMERA_PASS}@{CAMERA_IP}/h264/ch{CAMERA_CHANNEL}/sub/av_stream"
    print(f"🎥 连接摄像头: {rtsp_url}")
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
else:
    print("🎬 使用本地摄像头")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise Exception("❌ 无法打开摄像头，请检查配置和网络！")

print("\n✅ 摄像头已打开")
print("📸 按【空格】拍照 | ❌ 按【Q】退出")

count = 0

# ==============================
# 📸 拍摄棋盘图阶段
# ==============================
while count < 25:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ 摄像头掉线，重试中...")
        time.sleep(0.5)
        continue

    frame_show = undistort_frame(frame)
    cv2.putText(frame_show, f"Captured: {count}/25  | Press SPACE to save",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.imshow("Calibration Capture", frame_show)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        filename = os.path.join(save_dir, f"img_{count:03d}.jpg")
        cv2.imwrite(filename, frame)
        print(f"✅ 已保存 {filename}")
        count += 1

    elif key == ord('q'):
        print("👋 手动退出")
        cap.release()
        cv2.destroyAllWindows()
        exit()

print("\n🎯 已拍满 25 张，开始自动标定...\n")

# ==============================
# 🎯 开始标定
# ==============================
pattern_size = (9, 6)
square_size = 0.025

objp = np.zeros((pattern_size[0]*pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints, imgpoints = [], []
images = glob.glob(f"{save_dir}/*.jpg")

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, pattern_size)
    if ret:
        objpoints.append(objp)
        imgpoints.append(corners)

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None)

np.savez(CALIB_FILE, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)

print(f"✅ 相机标定完成！参数已保存: {CALIB_FILE}")
print("🎉 完成！可以用于去畸变 + 透视变换 + 多摄像头融合")
cv2.destroyAllWindows()
