import cv2
import os
import time
import numpy as np
from ultralytics import YOLO
import json
import pymysql
import pymysql.err
from perspective_transform import get_perspective_transform

# 确保工作目录切换到脚本所在目录（解决相对路径问题）
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ============================================
# 🔧 读取配置
# ============================================
with open("config1.json", "r") as f:
    config = json.load(f)

USE_CAMERA = config.get("USE_CAMERA", False)
CAMERA_IP = config.get("CAMERA_IP")
CAMERA_USER = config.get("CAMERA_USER")
CAMERA_PASS = config.get("CAMERA_PASS")
CAMERA_CHANNEL = config.get("CAMERA_CHANNEL", 1)
VIDEO_PATH = config.get("VIDEO_PATH")
MODEL_PATH = config.get("MODEL_PATH")
CONF_THRES = config.get("CONF_THRES", 0.6)
TARGET_FPS = config.get("TARGET_FPS", 10)
DETECT_CLASSES = config.get("DETECT_CLASSES", [0, 1, 2, 7])
MAX_TRACK_SECONDS = config.get("MAX_TRACK_SECONDS", 3)
CAMERA_PARAM_FILE = config.get("CAMERA_PARAM_FILE")
PTS_SRC_RATIO = np.array(config.get("PTS_SRC_RATIO"), dtype=np.float32)
X_LENGTH_M = config.get("X_LENGTH_M", 2)
Y_LENGTH_M = config.get("Y_LENGTH_M", 2)
SAVE_INTERVAL = config.get("SAVE_INTERVAL", 10)
mysql_cfg = config["MYSQL"]

# ============================================
# 📏 相机标定
# ============================================
if not os.path.exists(CAMERA_PARAM_FILE):
    camera_matrix = np.eye(3)
    dist_coeffs = np.zeros((5, 1))
else:
    params = np.load(CAMERA_PARAM_FILE)
    camera_matrix = params["camera_matrix"]
    dist_coeffs = params["dist_coeffs"]

def undistort_frame(frame):
    if np.allclose(camera_matrix, np.eye(3)):
        return frame
    return cv2.undistort(frame, camera_matrix, dist_coeffs)

# ============================================
# 🎥 视频源
# ============================================
if USE_CAMERA:
    rtsp_url = f"rtsp://{CAMERA_USER}:{CAMERA_PASS}@{CAMERA_IP}/h264/ch{CAMERA_CHANNEL}/sub/av_stream"
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
else:
    # 支持本地摄像头：若 VIDEO_PATH 是数字字符串则作为摄像头索引
    try:
        cam_idx = int(VIDEO_PATH)
        print(f"📷 使用本地摄像头 {cam_idx}")
        cap = cv2.VideoCapture(cam_idx)
    except (ValueError, TypeError):
        cap = cv2.VideoCapture(VIDEO_PATH)

frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

# ============================================
# 🔧 四点透视
# ============================================
pts_src_pixel = np.zeros_like(PTS_SRC_RATIO)
pts_src_pixel[:, 0] = PTS_SRC_RATIO[:, 0] * frame_w
pts_src_pixel[:, 1] = PTS_SRC_RATIO[:, 1] * frame_h

pts_dst = np.float32([
    [0, 0],
    [X_LENGTH_M, 0],
    [X_LENGTH_M, Y_LENGTH_M],
    [0, Y_LENGTH_M]
])

M = get_perspective_transform(pts_src_pixel, pts_dst)
M_inv = np.linalg.inv(M)

def pixel_to_real(px, py):
    p = np.array([px, py, 1], dtype=np.float32)
    dst = M @ p
    return dst[0] / dst[2], dst[1] / dst[2]

# ============================================
# 🔧 网格生成（只显示整数点和整数线）
# ============================================
def create_grid_layer(frame_w, frame_h):
    grid_layer = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

    # 绘制整数网格点
    for x in range(int(X_LENGTH_M) + 1):
        for y in range(int(Y_LENGTH_M) + 1):
            px_h = np.array([x, y, 1], dtype=np.float32)
            p_dst = M_inv @ px_h
            px = int(p_dst[0] / p_dst[2])
            py = int(p_dst[1] / p_dst[2])
            if 0 <= px < frame_w and 0 <= py < frame_h:
                cv2.circle(grid_layer, (px, py), 4, (0, 255, 0), -1)
                cv2.putText(grid_layer, f"{x},{y}", (px + 2, py - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    # 绘制整数网格线（X方向）
    for x in range(int(X_LENGTH_M) + 1):
        p1_h = np.array([x, 0, 1], dtype=np.float32)
        p2_h = np.array([x, Y_LENGTH_M, 1], dtype=np.float32)
        p1 = M_inv @ p1_h
        p2 = M_inv @ p2_h
        cv2.line(grid_layer,
                 (int(p1[0]/p1[2]), int(p1[1]/p1[2])),
                 (int(p2[0]/p2[2]), int(p2[1]/p2[2])),
                 (0, 200, 0), 1)

    # 绘制整数网格线（Y方向）
    for y in range(int(Y_LENGTH_M) + 1):
        p1_h = np.array([0, y, 1], dtype=np.float32)
        p2_h = np.array([X_LENGTH_M, y, 1], dtype=np.float32)
        p1 = M_inv @ p1_h
        p2 = M_inv @ p2_h
        cv2.line(grid_layer,
                 (int(p1[0]/p1[2]), int(p1[1]/p1[2])),
                 (int(p2[0]/p2[2]), int(p2[1]/p2[2])),
                 (0, 200, 0), 1)

    return grid_layer

# ============================================
# 🔥 YOLO
# ============================================
model = YOLO(MODEL_PATH)
np.random.seed(42)
colors = np.random.randint(0, 255, (500, 3), dtype=np.uint8)

# ============================================
# 🗄️ MySQL
# ============================================
def get_db_conn():
    while True:
        try:
            return pymysql.connect(
                host=mysql_cfg["HOST"],
                port=mysql_cfg["PORT"],
                user=mysql_cfg["USER"],
                password=mysql_cfg["PASSWORD"],
                database=mysql_cfg["DB"],
                charset="utf8mb4"
            )
        except Exception as e:
            print("数据库连接失败，重试中:", e)
            time.sleep(2)

def init_table():
    conn = get_db_conn()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detect_result (
            id INT AUTO_INCREMENT PRIMARY KEY,
            frame INT,
            track_id INT,
            label VARCHAR(50),
            confidence FLOAT,
            center_x_pixel FLOAT,
            center_y_pixel FLOAT,
            center_x_m FLOAT,
            center_y_m FLOAT,
            timestamp DATETIME
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS first_appearance_photo (
            id INT AUTO_INCREMENT PRIMARY KEY,
            track_id INT UNIQUE,
            label VARCHAR(50),
            frame INT,
            timestamp DATETIME,
            photo LONGBLOB
        )
    """)
    conn.commit()
    conn.close()

init_table()
mysql_cache = []
LAST_SAVE_TIME = time.time()

def save_cache_to_mysql():
    global mysql_cache
    if not mysql_cache:
        return
    conn = get_db_conn()
    cursor = conn.cursor()
    cursor.executemany("""
        INSERT INTO detect_result
        (frame, track_id, label, confidence,
         center_x_pixel, center_y_pixel,
         center_x_m, center_y_m, timestamp)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """, mysql_cache)
    conn.commit()
    conn.close()
    mysql_cache.clear()

# ============================================
# 🔧 初始化 track_id_counter 从数据库最大值开始
# ============================================
track_id_counter = 0
def init_track_id_counter():
    global track_id_counter
    conn = get_db_conn()
    cursor = conn.cursor()
    cursor.execute("SELECT MAX(track_id) FROM detect_result")
    max1 = cursor.fetchone()[0] or 0
    cursor.execute("SELECT MAX(track_id) FROM first_appearance_photo")
    max2 = cursor.fetchone()[0] or 0
    track_id_counter = max(max1, max2)
    conn.close()

init_track_id_counter()

# ============================================
# 🔧 IOU 跟踪
# ============================================
active_tracks = {}

def bbox_iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xi1 = max(x1 - w1 / 2, x2 - w2 / 2)
    yi1 = max(y1 - h1 / 2, y2 - h2 / 2)
    xi2 = min(x1 + w1 / 2, x2 + w2 / 2)
    yi2 = min(y1 + h1 / 2, y2 + h2 / 2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0

def assign_track_id(cx, cy, w, h):
    global track_id_counter
    for tid, bbox in active_tracks.items():
        if bbox_iou([cx, cy, w, h], bbox) > 0.3:
            active_tracks[tid] = [cx, cy, w, h]
            return tid
    track_id_counter += 1
    active_tracks[track_id_counter] = [cx, cy, w, h]
    return track_id_counter

# ============================================
# 📸 首次出现记录
# ============================================
FIRST_APPEARANCE_FOLDER = "first_sighting_photos"
os.makedirs(FIRST_APPEARANCE_FOLDER, exist_ok=True)
first_sighting_recorded = set()

# ============================================
# 🔧 滤波功能
# ============================================
last_positions = {}  # track_id -> (X_real, Y_real)
MAX_MOVE_PER_FRAME = 1.5  # 米，每帧最大移动距离

def is_point_valid(track_id, X_real, Y_real, foot_x, foot_y):
    # 场地边界滤波
    if not (0 <= X_real <= X_LENGTH_M) or not (0 <= Y_real <= Y_LENGTH_M):
        return False
    if not (0 <= foot_x < frame_w) or not (0 <= foot_y < frame_h):
        return False
    # 异常跳动滤波
    if track_id in last_positions:
        last_X, last_Y = last_positions[track_id]
        dist = np.sqrt((X_real - last_X) ** 2 + (Y_real - last_Y) ** 2)
        if dist > MAX_MOVE_PER_FRAME:
            return False
    # 更新最后位置
    last_positions[track_id] = (X_real, Y_real)
    return True

# ============================================
# 🔄 主循环
# ============================================
frame_id = 0
frame_interval = 1.0 / TARGET_FPS
last_process_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    frame = undistort_frame(frame)

    # ===== 绘制网格 =====
    grid_layer = create_grid_layer(frame_w, frame_h)
    frame = cv2.addWeighted(frame, 1.0, grid_layer, 0.5, 0)

    if time.time() - last_process_time >= frame_interval:
        last_process_time = time.time()

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONF_THRES,
            classes=DETECT_CLASSES
        )[0]

        if results.boxes is None:
            continue

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < CONF_THRES:
                continue

            cx, cy, w, h = box.xywh[0].tolist()
            foot_x = cx
            foot_y = cy + h / 2
            track_id = assign_track_id(cx, cy, w, h)
            X_real, Y_real = pixel_to_real(foot_x, foot_y)

            # ---------- 滤波 ----------
            if not is_point_valid(track_id, X_real, Y_real, foot_x, foot_y):
                continue

            # ---------- 首次出现保存图像 ----------
            if track_id not in first_sighting_recorded:
                x1 = max(0, int(cx - w / 2))
                y1 = max(0, int(cy - h / 2))
                x2 = min(frame_w, int(cx + w / 2))
                y2 = min(frame_h, int(cy + h / 2))
                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2]
                    ok, buf = cv2.imencode(".jpg", crop)
                    if ok:
                        conn = get_db_conn()
                        cursor = conn.cursor()
                        try:
                            cursor.execute("""
                                INSERT INTO first_appearance_photo
                                (track_id,label,frame,timestamp,photo)
                                VALUES (%s,%s,%s,%s,%s)
                            """, (
                                track_id,
                                model.names[cls],
                                frame_id,
                                time.strftime("%Y-%m-%d %H:%M:%S"),
                                buf.tobytes()
                            ))
                            conn.commit()
                            first_sighting_recorded.add(track_id)
                            cv2.imwrite(
                                os.path.join(FIRST_APPEARANCE_FOLDER, f"id_{track_id}.jpg"),
                                crop
                            )
                        except pymysql.err.IntegrityError:
                            first_sighting_recorded.add(track_id)
                        finally:
                            conn.close()

            # ---------- 结果缓存 ----------
            mysql_cache.append((
                frame_id,
                track_id,
                model.names[cls],
                conf,
                foot_x,
                foot_y,
                X_real,
                Y_real,
                time.strftime("%Y-%m-%d %H:%M:%S")
            ))

            cv2.circle(frame, (int(foot_x), int(foot_y)), 4, (0, 0, 255), -1)

    if time.time() - LAST_SAVE_TIME >= SAVE_INTERVAL:
        save_cache_to_mysql()
        LAST_SAVE_TIME = time.time()

    cv2.imshow("YOLO Foot + Grid + First Shot", frame)
    if cv2.waitKey(1) in [27, ord("q")]:
        break

cap.release()
cv2.destroyAllWindows()
save_cache_to_mysql()
