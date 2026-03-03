from datetime import datetime

import cv2
import os
import time
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ultralytics import YOLO
import matplotlib.pyplot as plt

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
MODEL_PATH = config.get("MODEL_PATH")
OUTPUT_ROOT = config.get("OUTPUT_ROOT")
CONF_THRES = config.get("CONF_THRES", 0.6)
TARGET_FPS = config.get("TARGET_FPS", 10)
DETECT_CLASSES = config.get("DETECT_CLASSES", [0,1,2,7])
MAX_TRACK_SECONDS = config.get("MAX_TRACK_SECONDS",3)
PTS_SRC_RATIO_LIST = config.get("PTS_SRC_RATIO")
PTS_DST_LIST = config.get("PTS_DST")
CAMERA_PARAM_FILE_LIST = config.get("CAMERA_PARAM_FILE")

# ==============================
# 🔧 初始化视频源和相机参数
# ==============================
caps = []
camera_matrices = []
dist_coeffs_list = []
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
    caps.append(cap)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    frame_ws.append(w)
    frame_hs.append(h)

    # 相机标定
    param_file = CAMERA_PARAM_FILE_LIST[i]
    if not os.path.exists(param_file):
        print(f"⚡ 未检测到标定参数 {param_file}，请先标定")
        exit()
    params = np.load(param_file)
    camera_matrices.append(params['camera_matrix'])
    dist_coeffs_list.append(params['dist_coeffs'])
    print(f"✅ 已加载相机标定参数 {param_file}")

# 拼接后总尺寸
combined_w = sum(frame_ws)
combined_h = max(frame_hs)

# ==============================
# 去畸变函数
# ==============================
def undistort_frame(frame, camera_matrix, dist_coeffs):
    return cv2.undistort(frame, camera_matrix, dist_coeffs)


# ==============================
# 创建网格层（整数坐标网格，严格使用标注坐标）
# ==============================
def create_grid_layer(frame_w, frame_h, M_inv, pts_dst):
    grid_layer = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

    # 计算标注范围
    x_vals = [pt[0] for pt in pts_dst]
    y_vals = [pt[1] for pt in pts_dst]
    x_min, x_max = int(min(x_vals)), int(max(x_vals))
    y_min, y_max = int(min(y_vals)), int(max(y_vals))

    # 绘制整数网格点
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            px_h = np.array([x, y, 1], dtype=np.float32)
            p_dst = M_inv @ px_h
            px = int(p_dst[0] / p_dst[2])
            py = int(p_dst[1] / p_dst[2])
            if 0 <= px < frame_w and 0 <= py < frame_h:
                cv2.circle(grid_layer, (px, py), 3, (0, 255, 0), -1)
                cv2.putText(grid_layer, f"{x},{y}", (px + 2, py - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)

    # 绘制网格线（X方向）
    for x in range(x_min, x_max + 1):
        p1_h = np.array([x, y_min, 1], dtype=np.float32)
        p2_h = np.array([x, y_max, 1], dtype=np.float32)
        p1 = M_inv @ p1_h
        p2 = M_inv @ p2_h
        cv2.line(grid_layer, (int(p1[0] / p1[2]), int(p1[1] / p1[2])),
                 (int(p2[0] / p2[2]), int(p2[1] / p2[2])), (0, 200, 0), 1)

    # 绘制网格线（Y方向）
    for y in range(y_min, y_max + 1):
        p1_h = np.array([x_min, y, 1], dtype=np.float32)
        p2_h = np.array([x_max, y, 1], dtype=np.float32)
        p1 = M_inv @ p1_h
        p2 = M_inv @ p2_h
        cv2.line(grid_layer, (int(p1[0] / p1[2]), int(p1[1] / p1[2])),
                 (int(p2[0] / p2[2]), int(p2[1] / p2[2])), (0, 200, 0), 1)

    return grid_layer


# ==============================
# 计算透视矩阵
# ==============================
perspective_matrices = []
perspective_matrices_inv = []
grid_layers = []

for i in range(len(CAMERA_IP_LIST)):
    pts_src = np.array(PTS_SRC_RATIO_LIST[i], dtype=np.float32)
    w, h = frame_ws[i], frame_hs[i]
    pts_src_pixel = np.zeros_like(pts_src)
    pts_src_pixel[:,0] = pts_src[:,0]*w
    pts_src_pixel[:,1] = pts_src[:,1]*h
    pts_dst = np.array(PTS_DST_LIST[i], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts_src_pixel, pts_dst)
    perspective_matrices.append(M)
    perspective_matrices_inv.append(np.linalg.inv(M))
    grid_layers.append(create_grid_layer(w, h, perspective_matrices_inv[i], pts_dst))

# ==============================
# 初始化YOLO
# ==============================
model = YOLO(MODEL_PATH)
np.random.seed(42)
colors = np.random.randint(0,255,(500,3),dtype=np.uint8)

# ==============================
# 状态变量
# ==============================
track_history = {}
records = []
frame_id = 0
output_dir = os.path.join(OUTPUT_ROOT,time.strftime("detect_%Y%m%d_%H%M%S"))
os.makedirs(output_dir,exist_ok=True)
save_video_path = os.path.join(output_dir,"video.mp4")
current_csv_path = os.path.join(output_dir,"data.csv")
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(save_video_path,fourcc,TARGET_FPS,(combined_w,combined_h))
MAX_TRACK_INACTIVE_FRAMES = TARGET_FPS * MAX_TRACK_SECONDS
frame_interval = 1.0 / TARGET_FPS
last_process_time = 0

# ==============================
# 左下角固定坐标系
# ==============================
def draw_fixed_coordinate_axes(frame):
    cv2.arrowedLine(frame,(80,combined_h-80),(200,combined_h-80),(0,0,255),3)
    cv2.arrowedLine(frame,(80,combined_h-80),(80,combined_h-200),(255,0,0),3)
    cv2.putText(frame,"X",(210,combined_h-80),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
    cv2.putText(frame,"Y",(80,combined_h-210),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,0,0),2)

# ==============================
# 主循环
# ==============================
print("✅ 开始检测（按 Q 或 ESC 退出）...")
while True:
    frames = []
    for i, cap in enumerate(caps):
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((frame_hs[i], frame_ws[i],3),dtype=np.uint8)
        frame = undistort_frame(frame,camera_matrices[i],dist_coeffs_list[i])
        frame = cv2.addWeighted(frame,1.0,grid_layers[i],0.7,0)
        frames.append(frame)
    combined_frame = np.hstack(frames)

    current_time = time.time()
    if current_time - last_process_time >= frame_interval:
        last_process_time = current_time
        results = model.track(combined_frame,persist=True,tracker="bytetrack.yaml",
                              conf=CONF_THRES,classes=DETECT_CLASSES,iou=0.6)
        det = results[0]
        if det.boxes is not None:
            for box in det.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                track_id = int(box.id[0]) if box.id is not None else -1
                xyxy = box.xyxy[0].cpu().numpy()
                cx = int((xyxy[0]+xyxy[2])/2)
                cy = int(xyxy[3])
                label = model.names[cls_id] if model.names else str(cls_id)

                # 判断目标在摄像头区域
                cam_idx = 0 if cx < frame_ws[0] else 1
                local_cx = cx if cam_idx == 0 else cx - frame_ws[0]
                local_cy = cy
                pixel_h = np.array([local_cx, local_cy, 1],dtype=np.float32)
                dst_h = perspective_matrices[cam_idx] @ pixel_h
                X,Y = dst_h[0]/dst_h[2], dst_h[1]/dst_h[2]
                color = colors[track_id%len(colors)].tolist()

                if track_id not in track_history:
                    track_history[track_id]={"pts":[],"last_seen":frame_id}
                track_history[track_id]["pts"].append((cx,cy,frame_id,X,Y))
                track_history[track_id]["last_seen"]=frame_id
                if len(track_history[track_id]["pts"])>50:
                    track_history[track_id]["pts"].pop(0)

                records.append({
                    "frame": frame_id,
                    "track_id": track_id,
                    "label": label,
                    "confidence": round(conf,3),
                    "center_x_pixel": cx,
                    "center_y_pixel": cy,
                    "center_x_m": round(X,2),
                    "center_y_m": round(Y,2),
                    "world_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })

                cv2.rectangle(combined_frame,(int(xyxy[0]),int(xyxy[1])),
                              (int(xyxy[2]),int(xyxy[3])),color,2)
                cv2.putText(combined_frame,f"ID {track_id} {label}",(int(xyxy[0]),int(xyxy[1])-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
                cv2.putText(combined_frame,f"({X:.2f},{Y:.2f})m",(cx+5,cy-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,0),1)

    draw_fixed_coordinate_axes(combined_frame)

    # 删除超时 track
    track_ids_to_remove = [tid for tid,val in track_history.items() if frame_id - val["last_seen"] > MAX_TRACK_INACTIVE_FRAMES]
    for tid in track_ids_to_remove:
        del track_history[tid]

    # 绘制轨迹
    for tid,val in track_history.items():
        pts = val["pts"]
        for j in range(1,len(pts)):
            x1,y1,f1,X1,Y1 = pts[j-1]
            x2,y2,f2,X2,Y2 = pts[j]
            cv2.line(combined_frame,(x1,y1),(x2,y2),colors[tid%len(colors)].tolist(),2)

    frame_id += 1
    out.write(combined_frame)
    fps_display = 1.0 / max(time.time()-current_time,1e-6)
    cv2.putText(combined_frame,f"Objects: {len(track_history)}",(20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)
    cv2.putText(combined_frame,f"FPS: {fps_display:.2f}",(20,80),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)
    cv2.imshow("YOLO Detection Multi-Camera",combined_frame)
    if cv2.waitKey(1) & 0xFF in [ord('q'),27]:
        break


# ==============================
# 保存 CSV 时加入世界时间
# ==============================
if records:
    for rec in records:
        rec['world_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]  # 精确到毫秒
    df = pd.DataFrame(records)
    df.to_csv(current_csv_path, index=False)
    print(f"✅ CSV文件已保存: {current_csv_path}")

# ==============================
# 绘制平滑轨迹
# ==============================
df = pd.read_csv(current_csv_path)
track_ids = df['track_id'].unique()

# 随机颜色
np.random.seed(42)
colors_plot = {tid: np.random.rand(3,) for tid in track_ids}

plt.figure(figsize=(10, 10))
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("Object Trajectories (Smoothed)")
plt.grid(True, linestyle='--', alpha=0.5)

for tid in track_ids:
    df_tid = df[df['track_id'] == tid].sort_values('frame')
    x = df_tid['center_x_m'].values
    y = df_tid['center_y_m'].values
    color = colors_plot[tid]

    # === 🚀 平滑轨迹（修复窗口长度问题） ===
    if len(x) > 5:
        # window_len 必须为奇数且 <= len(x)
        window_len = min(len(x) if len(x) % 2 == 1 else len(x)-1, 15)
        if window_len < 3:
            x_smooth, y_smooth = x, y
        else:
            x_smooth = savgol_filter(x, window_length=window_len, polyorder=2)
            y_smooth = savgol_filter(y, window_length=window_len, polyorder=2)
    else:
        x_smooth, y_smooth = x, y

    # 绘制轨迹线
    plt.plot(x_smooth, y_smooth, '-', color=color, label=f'ID {tid}', linewidth=1.8, alpha=0.9)

    # 绘制方向箭头
    if len(x_smooth) > 1:
        step = max(1, len(x_smooth) // 15)
        plt.quiver(
            x_smooth[:-1:step],
            y_smooth[:-1:step],
            np.diff(x_smooth)[::step],
            np.diff(y_smooth)[::step],
            angles='xy',
            scale_units='xy',
            scale=1,
            color=color,
            alpha=0.8,
            width=0.004,
        )

    # 起点与终点
    plt.scatter(x_smooth[0], y_smooth[0], color='green', s=60, marker='o', edgecolors='black', zorder=5)
    plt.text(x_smooth[0], y_smooth[0], "Start", fontsize=9, color='black', ha='right', va='bottom', weight='bold')
    plt.scatter(x_smooth[-1], y_smooth[-1], color='red', s=60, marker='o', edgecolors='black', zorder=5)
    plt.text(x_smooth[-1], y_smooth[-1], "End", fontsize=9, color='black', ha='left', va='top', weight='bold')

# 优化坐标范围和网格
x_min, x_max = plt.xlim()
y_min, y_max = plt.ylim()
if (x_max - x_min) < 6:
    cx = (x_max + x_min) / 2
    x_min, x_max = cx - 3, cx + 3
if (y_max - y_min) < 6:
    cy = (y_max + y_min) / 2
    y_min, y_max = cy - 3, cy + 3
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(np.arange(np.floor(x_min), np.ceil(x_max) + 1, 1))
plt.yticks(np.arange(np.floor(y_min), np.ceil(y_max) + 1, 1))
plt.legend(loc='best', fontsize=8)
plt.tight_layout()

# 保存轨迹图
trajectory_plot_path = os.path.join(output_dir, "trajectory_smooth.png")
plt.savefig(trajectory_plot_path, dpi=300)
plt.show()
print(f"✅ 平滑轨迹图已保存: {trajectory_plot_path}")