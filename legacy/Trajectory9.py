import cv2
import os
import time
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from ultralytics import YOLO
import matplotlib.pyplot as plt
import threading
from datetime import datetime, timezone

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
DETECT_CLASSES = config.get("DETECT_CLASSES", [0, 1, 2, 7])
MAX_TRACK_SECONDS = config.get("MAX_TRACK_SECONDS", 3)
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
    # 兼容键名
    if 'camera_matrix' in params.files:
        camera_matrices.append(params['camera_matrix'])
    else:
        k = next((k for k in params.files if 'mtx' in k or 'camera' in k), None)
        camera_matrices.append(params[k])
    if 'dist_coeffs' in params.files:
        dist_coeffs_list.append(params['dist_coeffs'])
    else:
        k2 = next((k for k in params.files if 'dist' in k), None)
        dist_coeffs_list.append(params[k2])
    print(f"✅ 已加载相机标定参数 {param_file}")

combined_w = sum(frame_ws)
combined_h = max(frame_hs)

# ==============================
# 去畸变函数
# ==============================
def undistort_frame(frame, camera_matrix, dist_coeffs):
    try:
        return cv2.undistort(frame, camera_matrix, dist_coeffs)
    except Exception:
        return frame

# ==============================
# 创建网格层函数
# ==============================
def create_grid_layer(frame_w, frame_h, M_inv, pts_dst):
    grid_layer = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    x_vals = [pt[0] for pt in pts_dst]
    y_vals = [pt[1] for pt in pts_dst]
    x_min, x_max = int(min(x_vals)), int(max(x_vals))
    y_min, y_max = int(min(y_vals)), int(max(y_vals))
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            px_h = np.array([x, y, 1], dtype=np.float32)
            p_dst = M_inv @ px_h
            px = int(p_dst[0]/p_dst[2])
            py = int(p_dst[1]/p_dst[2])
            if 0<=px<frame_w and 0<=py<frame_h:
                cv2.circle(grid_layer,(px,py),2,(0,255,0),-1)
    return grid_layer

# ==============================
# 透视矩阵与网格层
# ==============================
perspective_matrices = []
perspective_matrices_inv = []
grid_layers = []

for i in range(len(CAMERA_IP_LIST)):
    pts_src = np.array(PTS_SRC_RATIO_LIST[i], dtype=np.float32)
    w,h = frame_ws[i], frame_hs[i]
    pts_src_pixel = np.zeros_like(pts_src)
    pts_src_pixel[:,0] = pts_src[:,0]*w
    pts_src_pixel[:,1] = pts_src[:,1]*h
    pts_dst = np.array(PTS_DST_LIST[i], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts_src_pixel, pts_dst)
    perspective_matrices.append(M)
    perspective_matrices_inv.append(np.linalg.inv(M))
    grid_layers.append(create_grid_layer(w,h,perspective_matrices_inv[i], pts_dst))

# ==============================
# 初始化YOLO
# ==============================
model = YOLO(MODEL_PATH)
np.random.seed(42)
colors = np.random.randint(0,255,(500,3),dtype=np.uint8)

# ==============================
# 摄像头读取线程
# ==============================
class CameraReader(threading.Thread):
    def __init__(self, cap, idx, cam_w, cam_h, camera_matrix, dist_coeffs, grid_layer):
        super().__init__()
        self.cap = cap
        self.idx = idx
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.grid_layer = grid_layer
        self.lock = threading.Lock()
        self.latest_frame = None
        self.running = True
        self.daemon = True

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            frame = undistort_frame(frame, self.camera_matrix, self.dist_coeffs)
            if self.grid_layer is not None and (self.grid_layer.shape[1]==frame.shape[1] and self.grid_layer.shape[0]==frame.shape[0]):
                frame_overlay = cv2.addWeighted(frame,1.0,self.grid_layer,0.7,0)
            else:
                frame_overlay = frame
            with self.lock:
                self.latest_frame = frame_overlay.copy()
        try: self.cap.release()
        except Exception: pass
    def stop(self):
        self.running=False

camera_readers = []
for i, cap in enumerate(caps):
    cr = CameraReader(cap, i, frame_ws[i], frame_hs[i], camera_matrices[i], dist_coeffs_list[i], grid_layers[i])
    cr.start()
    camera_readers.append(cr)

# ==============================
# 状态变量
# ==============================
track_history = {}
records = []
frame_id = 0
output_dir = os.path.join(OUTPUT_ROOT, datetime.now(timezone.utc).strftime("detect_%Y%m%d_%H%M%S_UTC"))
os.makedirs(output_dir, exist_ok=True)
save_video_path = os.path.join(output_dir,"video.mp4")
current_csv_path = os.path.join(output_dir,"data.csv")
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(save_video_path, fourcc, TARGET_FPS, (combined_w, combined_h))
MAX_TRACK_INACTIVE_FRAMES = TARGET_FPS * MAX_TRACK_SECONDS

# ==============================
# 帧获取函数
# ==============================
def get_latest_combined_frame():
    frames = []
    for cr in camera_readers:
        with cr.lock:
            if cr.latest_frame is None:
                black = np.zeros((cr.cam_h, cr.cam_w, 3), dtype=np.uint8)
                frames.append(black)
            else:
                frames.append(cr.latest_frame.copy())
    if frames:
        return np.hstack(frames)
    return None

# ==============================
# 检测线程
# ==============================
class DetectionThread(threading.Thread):
    def __init__(self, model, frame_getter, results_callback):
        super().__init__()
        self.model = model
        self.frame_getter = frame_getter
        self.results_callback = results_callback
        self.running=True
        self.daemon=True

    def run(self):
        while self.running:
            frame = self.frame_getter()
            if frame is None:
                time.sleep(0.005)
                continue
            results = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                                       conf=CONF_THRES, classes=DETECT_CLASSES, iou=0.6)
            if self.results_callback:
                self.results_callback(results)

# ==============================
# 检测结果回调
# ==============================
def handle_detection_results(results):
    global track_history, records, frame_id
    det = results[0]
    combined_frame = get_latest_combined_frame()
    cam_frame_times = [datetime.now(timezone.utc)]*len(camera_readers)
    if det.boxes is not None:
        for box in det.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            track_id = int(box.id[0]) if box.id is not None else -1
            xyxy = box.xyxy[0].cpu().numpy()
            cx = int((xyxy[0]+xyxy[2])/2)
            cy = int(xyxy[3])

            cam_idx = 0
            acc_w = 0
            for idx_w,w in enumerate(frame_ws):
                acc_w+=w
                if cx<acc_w: cam_idx=idx_w; break
            local_cx = cx - sum(frame_ws[:cam_idx])
            pixel_h = np.array([local_cx,cy,1],dtype=np.float32)
            dst_h = perspective_matrices[cam_idx]@pixel_h
            X,Y = float(dst_h[0]/dst_h[2]), float(dst_h[1]/dst_h[2])

            color = colors[track_id%len(colors)].tolist()
            if track_id not in track_history:
                track_history[track_id]={"pts":[],"last_seen":frame_id}
            detect_time_utc = datetime.now(timezone.utc)
            cam_frame_time_utc = cam_frame_times[cam_idx]
            track_history[track_id]["pts"].append((cx,cy,frame_id,X,Y,detect_time_utc.isoformat()))
            track_history[track_id]["last_seen"]=frame_id
            if len(track_history[track_id]["pts"])>200:
                track_history[track_id]["pts"].pop(0)

            records.append({
                "utc_time":detect_time_utc.isoformat(),
                "camera_index":cam_idx,
                "camera_frame_time_utc":cam_frame_time_utc.isoformat(),
                "frame":frame_id,
                "track_id":track_id,
                "label":model.names[cls_id] if model.names else str(cls_id),
                "confidence":round(conf,3),
                "center_x_pixel":int(cx),
                "center_y_pixel":int(cy),
                "center_x_m":round(X,2),
                "center_y_m":round(Y,2)
            })
            # 绘制框
            if combined_frame is not None:
                cv2.rectangle(combined_frame,(int(xyxy[0]),int(xyxy[1])),
                              (int(xyxy[2]),int(xyxy[3])),color,2)
                cv2.putText(combined_frame,f"ID {track_id}",(int(xyxy[0]),int(xyxy[1]-10)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
                cv2.putText(combined_frame,f"({X:.2f},{Y:.2f})m",(cx+5,cy-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,0),1)
    frame_id+=1

# ==============================
# 启动检测线程
# ==============================
detection_thread = DetectionThread(model,get_latest_combined_frame,handle_detection_results)
detection_thread.start()

# ==============================
# 显示与视频写入主循环
# ==============================
def draw_fixed_coordinate_axes(frame):
    cv2.arrowedLine(frame,(80,combined_h-80),(200,combined_h-80),(0,0,255),3)
    cv2.arrowedLine(frame,(80,combined_h-80),(80,combined_h-200),(255,0,0),3)
    cv2.putText(frame,"X",(210,combined_h-80),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
    cv2.putText(frame,"Y",(80,combined_h-210),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,0,0),2)

try:
    while True:
        combined_frame = get_latest_combined_frame()
        if combined_frame is None:
            continue

        # 绘制轨迹
        to_delete=[]
        for tid,val in track_history.items():
            if frame_id - val["last_seen"]>MAX_TRACK_INACTIVE_FRAMES:
                to_delete.append(tid)
        for tid in to_delete:
            del track_history[tid]

        for tid,val in track_history.items():
            pts=val["pts"]
            for j in range(1,len(pts)):
                x1,y1,_,_,_,_ = pts[j-1]
                x2,y2,_,_,_,_ = pts[j]
                cv2.line(combined_frame,(int(x1),int(y1)),(int(x2),int(y2)),
                         colors[tid%len(colors)].tolist(),2)

        draw_fixed_coordinate_axes(combined_frame)
        out.write(combined_frame)
        cv2.imshow("YOLO Multi-Camera", combined_frame)
        key = cv2.waitKey(1)&0xFF
        if key in [ord('q'),27]:
            break
finally:
    detection_thread.running=False
    detection_thread.join()
    for cr in camera_readers:
        cr.stop()
        cr.join()
    out.release()
    cv2.destroyAllWindows()

    # 保存CSV
    if records:
        df=pd.DataFrame(records)
        cols=["utc_time","camera_index","camera_frame_time_utc","frame","track_id","label",
              "confidence","center_x_pixel","center_y_pixel","center_x_m","center_y_m"]
        df=df[cols]
        df.to_csv(current_csv_path,index=False)
        print(f"✅ CSV已保存: {current_csv_path}")
