#!/usr/bin/env python3
"""
单摄像头数据采集系统 GUI
中央视频预览 + 底部控制栏 + 设置/标定弹窗
"""

import sys
import os
import json
import time
import glob
import shutil
import hashlib
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import cv2

# 离线环境：设置 YOLO_OFFLINE=true，ultralytics 导入秒过
import os as _os
_os.environ['YOLO_OFFLINE'] = 'true'

from ultralytics import YOLO

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QDialog, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox,
    QGroupBox, QGridLayout, QProgressBar, QStatusBar, QMessageBox, QFileDialog,
    QComboBox, QDialogButtonBox, QPlainTextEdit, QListWidget, QListWidgetItem, QSizePolicy,
    QStackedWidget, QSlider,
)
from PyQt5.QtCore import Qt, QObject, QThread, pyqtSignal, QTimer, QMutex, QMutexLocker, QRectF, QPointF
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont, QTextCursor

# ============================================================
# 工作目录切换
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

from perspective_transform import get_perspective_transform

def _generate_chessboard_png() -> bytes:
    """生成 9×6 棋盘格 PNG 字节数据（内置，不依赖外部文件）"""
    img = np.ones((6 * 30 + 80, 9 * 30 + 80), dtype=np.uint8) * 255
    for i in range(6):
        for j in range(9):
            if (i + j) % 2 == 0:
                x, y = 40 + j * 30, 40 + i * 30
                img[y:y+30, x:x+30] = 0
    _, buf = cv2.imencode('.png', img)
    return buf.tobytes()

_CHESSBOARD_PNG = None
def get_chessboard_png() -> bytes:
    global _CHESSBOARD_PNG
    if _CHESSBOARD_PNG is None:
        _CHESSBOARD_PNG = _generate_chessboard_png()
    return _CHESSBOARD_PNG

# ============================================================
# 预加载 YOLO 模型（禁止联网下载，只使用本地文件）
# ============================================================
_yolo_model_cache = None
_yolo_model_path = None

def get_yolo_model(model_path: str = "yolov8n.pt"):
    """获取 YOLO 模型（首次加载后缓存复用，仅使用本地文件不联网）"""
    global _yolo_model_cache, _yolo_model_path
    if _yolo_model_cache is not None and _yolo_model_path == model_path:
        return _yolo_model_cache
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}\n请确保已下载 YOLO 模型文件")
    _yolo_model_cache = YOLO(model_path, task='detect')
    _yolo_model_path = model_path
    return _yolo_model_cache

# ============================================================
# 常量
# ============================================================
CONFIG_FILE = "config_data/config1.json"
CAMERAS_FILE = "config_data/cameras.json"
CALIB_DIR = "calibration2"
CAPTURED_DIR = "captured_images"
FIRST_SIGHT_DIR = "first_sighting_photos"
CALIB_RESULT_FILE = "calibration_data/camera_params_2.npz"
CALIB_DATA_DIR = "calibration_data"

def resolve_calib_path(calib_path: str) -> str:
    """解析标定文件路径：先检查原路径，再尝试 calibration_data/ 目录下"""
    if not calib_path:
        return ""
    if os.path.exists(calib_path):
        return calib_path
    # 尝试在 calibration_data/ 下查找（兼容只存文件名的旧数据）
    alt = os.path.join(CALIB_DATA_DIR, os.path.basename(calib_path))
    if os.path.exists(alt):
        return alt
    return calib_path  # 都不存在，返回原始路径供调用方报告错误

# 默认摄像头 profile 模板
DEFAULT_CAMERA_PROFILE = {
    "use_camera": False,
    "camera_ip": "192.168.1.2",
    "camera_user": "admin",
    "camera_pass": "Mb123456",
    "camera_channel": 1,
    "video_path": "0",
    "calib_file": "",
    "pts_src_ratio": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
    "x_length_m": 6,
    "y_length_m": 6
}
CHESSBOARD_SIZE = (9, 6)
CHESSBOARD_SQUARE = 0.025

POINT_NAMES = ["1.坐标原点(左下)", "2.右下点", "3.右上点", "4.左上点"]

DEFAULT_CONFIG = {
    "USE_CAMERA": False,
    "CAMERA_IP": "192.168.1.2",
    "CAMERA_USER": "admin",
    "CAMERA_PASS": "Mb123456",
    "CAMERA_CHANNEL": 1,
    "VIDEO_PATH": "output/test_video.mp4",
    "MODEL_PATH": "yolov8n.pt",
    "OUTPUT_ROOT": "output",
    "CONF_THRES": 0.6,
    "TARGET_FPS": 25,
    "DETECT_CLASSES": [0, 1, 2, 7],
    "MAX_TRACK_SECONDS": 3,
    "PTS_SRC_RATIO": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
    "X_LENGTH_M": 6,
    "Y_LENGTH_M": 6,
    "CAMERA_PARAM_FILE": "calibration_data/camera_params_1.npz",
    "MYSQL": {
        "HOST": "127.0.0.1",
        "PORT": 3306,
        "USER": "root",
        "PASSWORD": "123456",
        "DB": "yolo_result"
    },
    "SAVE_INTERVAL": 10
}


# ============================================================
# ConfigManager（与之前相同）
# ============================================================
class ConfigManager:
    _instance = None
    def __init__(self):
        self._mutex = QMutex()
        self._data = DEFAULT_CONFIG.copy()
        self.load()
    @classmethod
    def instance(cls):
        if cls._instance is None: cls._instance = cls()
        return cls._instance
    def load(self):
        with QMutexLocker(self._mutex):
            if os.path.exists(CONFIG_FILE):
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    self._deep_merge(self._data, loaded)
    def save(self):
        with QMutexLocker(self._mutex):
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=4, ensure_ascii=False)
    def _deep_merge(self, base, override):
        for k, v in override.items():
            if k in base and isinstance(base[k], dict) and isinstance(v, dict):
                self._deep_merge(base[k], v)
            else:
                base[k] = v
    def get(self, key, default=None):
        with QMutexLocker(self._mutex): return self._data.get(key, default)
    def set(self, key, value):
        with QMutexLocker(self._mutex): self._data[key] = value
    @property
    def data(self):
        with QMutexLocker(self._mutex): return self._data.copy()


# ============================================================
# CameraRegistry — 相机注册表（cameras.json）
# ============================================================
class CameraRegistry:
    """管理多个摄像头 profile，每个 profile 绑定自己的标定文件和透视参数"""
    _instance = None

    def __init__(self):
        self._mutex = QMutex()
        self._data = {"cameras": {}, "active": ""}
        self.load()

    @classmethod
    def instance(cls):
        if cls._instance is None: cls._instance = cls()
        return cls._instance

    def load(self):
        with QMutexLocker(self._mutex):
            if os.path.exists(CAMERAS_FILE):
                with open(CAMERAS_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if "cameras" in loaded:
                        self._data["cameras"] = loaded["cameras"]
                    self._data["active"] = loaded.get("active", "")

    def save(self):
        with QMutexLocker(self._mutex):
            with open(CAMERAS_FILE, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=4, ensure_ascii=False)

    # ---- 相机 CRUD ----
    def list_cameras(self) -> list:
        """返回所有已注册摄像头名称列表"""
        with QMutexLocker(self._mutex):
            return list(self._data["cameras"].keys())

    def get_camera(self, name: str) -> Optional[dict]:
        with QMutexLocker(self._mutex):
            return self._data["cameras"].get(name, None)

    def add_camera(self, name: str, profile: dict = None):
        with QMutexLocker(self._mutex):
            if name not in self._data["cameras"]:
                self._data["cameras"][name] = profile or DEFAULT_CAMERA_PROFILE.copy()
            # 如果是第一个相机，自动设为 active
            if not self._data["active"]:
                self._data["active"] = name

    def remove_camera(self, name: str):
        with QMutexLocker(self._mutex):
            self._data["cameras"].pop(name, None)
            if self._data["active"] == name:
                remaining = list(self._data["cameras"].keys())
                self._data["active"] = remaining[0] if remaining else ""

    def update_camera(self, name: str, updates: dict):
        with QMutexLocker(self._mutex):
            if name in self._data["cameras"]:
                self._data["cameras"][name].update(updates)

    # ---- 活跃摄像头 ----
    def get_active_name(self) -> str:
        with QMutexLocker(self._mutex):
            return self._data.get("active", "")

    def set_active(self, name: str):
        with QMutexLocker(self._mutex):
            if name in self._data["cameras"]:
                self._data["active"] = name

    def get_active_profile(self) -> Optional[dict]:
        name = self.get_active_name()
        return self.get_camera(name)

    # ---- 同步到 ConfigManager（保持 config1.json 兼容）----
    def sync_active_to_config(self, cfg: ConfigManager):
        """将活跃摄像头的参数同步到 ConfigManager 和 config1.json"""
        profile = self.get_active_profile()
        if not profile:
            return
        cfg.set("USE_CAMERA", profile.get("use_camera", False))
        cfg.set("CAMERA_IP", profile.get("camera_ip", ""))
        cfg.set("CAMERA_USER", profile.get("camera_user", ""))
        cfg.set("CAMERA_PASS", profile.get("camera_pass", ""))
        cfg.set("CAMERA_CHANNEL", profile.get("camera_channel", 1))
        cfg.set("VIDEO_PATH", profile.get("video_path", "0"))
        cfg.set("CAMERA_PARAM_FILE", profile.get("calib_file", ""))
        cfg.set("PTS_SRC_RATIO", profile.get("pts_src_ratio", [[0,0]]*4))
        cfg.set("X_LENGTH_M", profile.get("x_length_m", 6))
        cfg.set("Y_LENGTH_M", profile.get("y_length_m", 6))
        cfg.save()

    def sync_config_to_active(self, cfg: ConfigManager):
        """反向：将 ConfigManager 中的参数同步到活跃摄像头 profile"""
        name = self.get_active_name()
        if not name:
            return
        self.update_camera(name, {
            "use_camera": cfg.get("USE_CAMERA", False),
            "camera_ip": cfg.get("CAMERA_IP", ""),
            "camera_user": cfg.get("CAMERA_USER", ""),
            "camera_pass": cfg.get("CAMERA_PASS", ""),
            "camera_channel": cfg.get("CAMERA_CHANNEL", 1),
            "video_path": cfg.get("VIDEO_PATH", "0"),
            "calib_file": cfg.get("CAMERA_PARAM_FILE", ""),
            "pts_src_ratio": cfg.get("PTS_SRC_RATIO", [[0,0]]*4),
            "x_length_m": cfg.get("X_LENGTH_M", 6),
            "y_length_m": cfg.get("Y_LENGTH_M", 6),
        })
        self.save()

    def has_any_camera(self) -> bool:
        with QMutexLocker(self._mutex):
            return len(self._data["cameras"]) > 0


# ============================================================
# 日志信号总线
# ============================================================
class LogSignalBus(QObject):
    message = pyqtSignal(str)
    _instance = None
    def __init__(self): super().__init__()
    @classmethod
    def instance(cls):
        if cls._instance is None: cls._instance = cls()
        return cls._instance
    @classmethod
    def log(cls, msg: str):
        ts = datetime.now().strftime("[%H:%M:%S]")
        cls.instance().message.emit(f"{ts} {msg}")


# ============================================================
# CameraThread
# ============================================================
class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, config: ConfigManager):
        super().__init__()
        self._config = config
        self._running = False
        self._cap: Optional[cv2.VideoCapture] = None

    def run(self):
        self._running = True
        cfg = self._config
        use_camera = cfg.get("USE_CAMERA", False)
        try:
            if use_camera:
                ip = cfg.get("CAMERA_IP", "")
                user = cfg.get("CAMERA_USER", "admin")
                passwd = cfg.get("CAMERA_PASS", "")
                ch = cfg.get("CAMERA_CHANNEL", 1)
                urls = [
                    f"rtsp://{user}:{passwd}@{ip}:554/h264/ch{ch}/sub/av_stream",
                    f"rtsp://{user}:{passwd}@{ip}/h264/ch{ch}/sub/av_stream",
                    f"rtsp://{user}:{passwd}@{ip}:554/Streaming/Channels/{ch}01",
                ]
                opened = False
                for rtsp in urls:
                    LogSignalBus.log(f"尝试连接: {rtsp}")
                    result = [None]
                    def _try(url):
                        cap = cv2.VideoCapture(url)
                        if cap.isOpened():
                            ret, frame = cap.read()
                            if ret and frame is not None: result[0] = cap; return
                        cap.release()
                    from threading import Thread as _Thr
                    t = _Thr(target=_try, args=(rtsp,), daemon=True); t.start()
                    t.join(timeout=4)
                    if result[0] is not None:
                        self._cap = result[0]; opened = True
                        LogSignalBus.log(f"已连接: {rtsp}"); break
                if not opened:
                    self.error_occurred.emit(f"无法连接摄像头 {ip}\n\n请检查:\n1. IP 是否正确\n2. 摄像头是否在线（可 ping {ip}）\n3. 用户名密码是否正确")
                    return
            else:
                vp = cfg.get("VIDEO_PATH", "0")
                try:
                    idx = int(vp)
                    LogSignalBus.log(f"使用本地摄像头 {idx}")
                    self._cap = cv2.VideoCapture(idx)
                except (ValueError, TypeError):
                    if not os.path.exists(vp):
                        self.error_occurred.emit(f"视频源不存在: {vp}")
                        return
                    LogSignalBus.log(f"使用视频文件: {vp}")
                    self._cap = cv2.VideoCapture(vp)
            if not self._cap.isOpened():
                self.error_occurred.emit("无法打开视频源")
                return
            cam_file = resolve_calib_path(cfg.get("CAMERA_PARAM_FILE", ""))
            if os.path.exists(cam_file):
                params = np.load(cam_file)
                self._camera_matrix = params["camera_matrix"]
                self._dist_coeffs = params["dist_coeffs"]
                self._do_undistort = True
                LogSignalBus.log(f"已加载去畸变参数: {cam_file}")
            else:
                self._do_undistort = False
            while self._running:
                ret, frame = self._cap.read()
                if not ret:
                    if not use_camera:
                        try:
                            int(cfg.get("VIDEO_PATH", "0"))
                            break
                        except (ValueError, TypeError):
                            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                    self.msleep(100)
                    continue
                if self._do_undistort:
                    frame = cv2.undistort(frame, self._camera_matrix, self._dist_coeffs)
                self.frame_ready.emit(frame.copy())
                self.msleep(30)
        except Exception as e:
            self.error_occurred.emit(str(e))
            traceback.print_exc()
        finally:
            self._release()

    def _release(self):
        if self._cap: self._cap.release(); self._cap = None
    def stop(self):
        self._running = False


# ============================================================
# CalibrationWorker
# ============================================================
class CalibrationWorker(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(bool, str)

    def __init__(self, image_dir: str, output_file: str):
        super().__init__()
        self._image_dir = image_dir
        self._output_file = output_file

    def run(self):
        try:
            pattern = CHESSBOARD_SIZE
            square = CHESSBOARD_SQUARE
            objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
            objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
            objpoints, imgpoints = [], []
            images = sorted(glob.glob(f"{self._image_dir}/*.jpg"))
            if len(images) < 5:
                self.finished.emit(False, f"图片数量不足 ({len(images)} < 5)，请至少采集5张不同角度的棋盘格照片")
                return
            self.progress.emit(0, f"开始标定，共 {len(images)} 张图片...")
            for i, fname in enumerate(images):
                img = cv2.imread(fname)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                ret, corners = cv2.findChessboardCorners(gray, pattern, None)
                if ret:
                    corners_sub = cv2.cornerSubPix(
                        gray, corners, (11, 11), (-1, -1),
                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                    objpoints.append(objp)
                    imgpoints.append(corners_sub)
                    self.progress.emit(i + 1, f"✓ {os.path.basename(fname)} — 检测成功")
                else:
                    self.progress.emit(i + 1, f"✗ {os.path.basename(fname)} — 未检测到棋盘格")
            if len(objpoints) < 5:
                self.finished.emit(False, f"有效棋盘格图片不足 ({len(objpoints)} < 5)，请重新采集")
                return
            self.progress.emit(-1, "正在计算标定参数...")
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None)
            np.savez(self._output_file, camera_matrix=mtx, dist_coeffs=dist)
            total_error = 0
            for i in range(len(objpoints)):
                projected, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
                total_error += cv2.norm(imgpoints[i], projected, cv2.NORM_L2) / len(projected)
            mean_error = total_error / len(objpoints)
            msg = (f"标定完成！\nRMS 误差: {mean_error:.4f} px\n"
                   f"焦距: fx={mtx[0,0]:.1f}, fy={mtx[1,1]:.1f}\n"
                   f"光心: cx={mtx[0,2]:.1f}, cy={mtx[1,2]:.1f}\n已保存至: {self._output_file}")
            self.finished.emit(True, msg)
        except Exception as e:
            self.finished.emit(False, f"标定异常: {e}")
            traceback.print_exc()


# ============================================================
# DetectionWorker（包含 YOLO + 跟踪 + 透视变换 + MySQL 完整管线，与 Trajectory1-4.py 一致）
# ============================================================
class DetectionWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    stats_updated = pyqtSignal(dict)
    log_message = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    detection_started = pyqtSignal()
    detection_stopped = pyqtSignal()

    def __init__(self, config: ConfigManager, video_path_override: str = None):
        super().__init__()
        self._config = config
        self._video_path_override = video_path_override
        self._running = False
        self._show_preview = True
        self._write_db = True
        self._save_video = False
        self._stats = {"fps": 0, "active_tracks": 0, "total_detections": 0,
                       "cache_size": 0, "db_connected": False, "elapsed": "00:00"}

    @property
    def show_preview(self): return self._show_preview
    @show_preview.setter
    def show_preview(self, v): self._show_preview = v
    @property
    def stats(self): return self._stats.copy()

    def run(self):
        self._running = True
        cfg = self._config
        try:
            # ---------- 视频源 ----------
            if self._video_path_override:
                vp = self._video_path_override
                self.log_message.emit(f"使用上传视频: {vp}")
                cap = cv2.VideoCapture(vp)
                use_camera = False
            else:
                use_camera = cfg.get("USE_CAMERA", False)
                if use_camera:
                    ip = cfg.get("CAMERA_IP", "")
                    user = cfg.get("CAMERA_USER", "admin")
                    passwd = cfg.get("CAMERA_PASS", "")
                    ch = cfg.get("CAMERA_CHANNEL", 1)
                    urls = [
                        f"rtsp://{user}:{passwd}@{ip}:554/h264/ch{ch}/sub/av_stream",
                        f"rtsp://{user}:{passwd}@{ip}/h264/ch{ch}/sub/av_stream",
                        f"rtsp://{user}:{passwd}@{ip}:554/Streaming/Channels/{ch}01",
                    ]
                    opened = False
                    for rtsp in urls:
                        self.log_message.emit(f"尝试连接: {rtsp}")
                        result = [None]
                        def _try(u):
                            c = cv2.VideoCapture(u)
                            if c.isOpened():
                                r, f = c.read()
                                if r and f is not None: result[0] = c; return
                            c.release()
                        from threading import Thread as _Thr
                        t = _Thr(target=_try, args=(rtsp,), daemon=True); t.start()
                        t.join(timeout=4)
                        if result[0] is not None:
                            cap = result[0]; opened = True
                            self.log_message.emit(f"已连接: {rtsp}"); break
                    if not opened:
                        msg = f"无法连接摄像头 {ip}，请检查 IP/用户名/密码"
                        self.log_message.emit(f"❌ {msg}")
                        self.error_occurred.emit(msg)
                        self._running = False; self.detection_stopped.emit(); return
                else:
                    vp = cfg.get("VIDEO_PATH", "0")
                    try:
                        idx = int(vp)
                        self.log_message.emit(f"使用本地摄像头 {idx}")
                        cap = cv2.VideoCapture(idx)
                    except (ValueError, TypeError):
                        if not os.path.exists(vp):
                            msg = f"视频源不存在: {vp}"
                            self.log_message.emit(f"❌ {msg}")
                            self.error_occurred.emit(msg)
                            self._running = False; self.detection_stopped.emit(); return
                        self.log_message.emit(f"使用视频文件: {vp}")
                        cap = cv2.VideoCapture(vp)

            if not cap.isOpened():
                msg = "无法打开视频源，请检查摄像头连接或视频文件路径"
                self.log_message.emit(f"❌ {msg}")
                self.error_occurred.emit(msg)
                self._running = False; self.detection_stopped.emit(); return

            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

            # ---------- 去畸变 ----------
            cam_file = resolve_calib_path(cfg.get("CAMERA_PARAM_FILE", ""))
            if os.path.exists(cam_file):
                params = np.load(cam_file)
                camera_matrix = params["camera_matrix"]
                dist_coeffs = params["dist_coeffs"]
                do_undistort = True
                self.log_message.emit(f"✅ 已加载去畸变参数: {cam_file}")
            else:
                camera_matrix = np.eye(3); dist_coeffs = np.zeros((5, 1))
                do_undistort = False

            # ---------- 透视变换 ----------
            pts_ratio = np.array(cfg.get("PTS_SRC_RATIO"), dtype=np.float32)
            pts_all_zero = np.all(np.abs(pts_ratio) < 1e-6)
            if pts_all_zero:
                self.log_message.emit("⚠ 未标定透视区域，物理坐标将为零，请先进行透视标定")
                M_matrix = np.eye(3); M_inv = np.eye(3)
                X_LEN = 1; Y_LEN = 1
            else:
                pts_src = np.zeros_like(pts_ratio)
                pts_src[:, 0] = pts_ratio[:, 0] * frame_w
                pts_src[:, 1] = pts_ratio[:, 1] * frame_h
                X_LEN = cfg.get("X_LENGTH_M", 6); Y_LEN = cfg.get("Y_LENGTH_M", 6)
                pts_dst = np.float32([[0, 0], [X_LEN, 0], [X_LEN, Y_LEN], [0, Y_LEN]])
                M_matrix = get_perspective_transform(pts_src, pts_dst)
                M_inv = np.linalg.inv(M_matrix)
                self.log_message.emit(f"✅ 透视变换矩阵已计算 (场地: {X_LEN}x{Y_LEN}m)")

            # ---------- YOLO（使用预加载缓存，避免重复下载）----------
            self.log_message.emit("加载 YOLO 模型...")
            model = get_yolo_model(cfg.get("MODEL_PATH", "yolov8n.pt"))
            np.random.seed(42)
            colors = np.random.randint(0, 255, (500, 3), dtype=np.uint8)
            conf_thres = cfg.get("CONF_THRES", 0.6)
            target_fps = cfg.get("TARGET_FPS", 25)
            detect_classes = cfg.get("DETECT_CLASSES", [0, 1, 2, 7])
            save_interval = cfg.get("SAVE_INTERVAL", 10)
            self.log_message.emit("✅ YOLO 模型就绪")
            self.detection_started.emit()

            # ---------- 检测视频保存 ----------
            video_writer = None
            if self._save_video:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                video_dir = os.path.join("videos", f"detect_{ts}")
                os.makedirs(video_dir, exist_ok=True)
                video_path = os.path.join(video_dir, "detect_output.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(video_path, fourcc, target_fps, (frame_w, frame_h))
                if video_writer.isOpened():
                    self.log_message.emit(f"检测视频保存至: {video_path}")
                else:
                    self.log_message.emit("⚠ 无法创建检测视频文件")

            # ---------- MySQL ----------
            mysql_cfg = cfg.get("MYSQL", {})
            db_conn = None
            def get_db():
                nonlocal db_conn
                if not self._write_db: return None
                while self._running:
                    try:
                        if db_conn is None or not db_conn.open:
                            db_conn = __import__('pymysql').connect(
                                host=mysql_cfg.get("HOST","127.0.0.1"),
                                port=mysql_cfg.get("PORT",3306),
                                user=mysql_cfg.get("USER","root"),
                                password=mysql_cfg.get("PASSWORD","123456"),
                                database=mysql_cfg.get("DB","yolo_result"),
                                charset="utf8mb4")
                        return db_conn
                    except Exception as e:
                        self.log_message.emit(f"数据库连接失败，重试中: {e}")
                        db_conn = None; time.sleep(2)

            import pymysql
            if self._write_db:
                conn = get_db()
                if conn:
                    cur = conn.cursor()
                    cur.execute("""CREATE TABLE IF NOT EXISTS detect_result (
                        id INT AUTO_INCREMENT PRIMARY KEY, frame INT, track_id INT,
                        label VARCHAR(50), confidence FLOAT,
                        center_x_pixel FLOAT, center_y_pixel FLOAT,
                        center_x_m FLOAT, center_y_m FLOAT,
                        x_length_m FLOAT DEFAULT 6.0, y_length_m FLOAT DEFAULT 6.0,
                        video_path VARCHAR(500) DEFAULT '',
                        timestamp DATETIME)""")
                    cur.execute("""CREATE TABLE IF NOT EXISTS first_appearance_photo (
                        id INT AUTO_INCREMENT PRIMARY KEY, track_id INT UNIQUE,
                        label VARCHAR(50), frame INT, timestamp DATETIME, photo LONGBLOB)""")
                    conn.commit(); conn.close()
                    self.log_message.emit("✅ MySQL 表已就绪")

            # ---------- track_id 起始 ----------
            track_id_counter = 0
            if self._write_db:
                conn = get_db()
                if conn:
                    cur = conn.cursor()
                    cur.execute("SELECT COALESCE(MAX(track_id),0) FROM detect_result")
                    m1 = cur.fetchone()[0] or 0
                    cur.execute("SELECT COALESCE(MAX(track_id),0) FROM first_appearance_photo")
                    m2 = cur.fetchone()[0] or 0
                    track_id_counter = max(m1, m2); conn.close()
                self.log_message.emit(f"track_id 起始: {track_id_counter + 1}")

            active_tracks = {}; last_positions = {}; first_recorded = set()
            smooth_buf = {}  # track_id -> [(x,y), ...]  滑动窗口去噪
            SMOOTH_N = 5     # 滑动窗口大小
            mysql_cache = []; last_save_time = time.time(); frame_id = 0; MAX_MOVE = 1.5
            os.makedirs(FIRST_SIGHT_DIR, exist_ok=True)

            def bbox_iou(b1, b2):
                x1,y1,w1,h1=b1; x2,y2,w2,h2=b2
                xi1=max(x1-w1/2,x2-w2/2); yi1=max(y1-h1/2,y2-h2/2)
                xi2=min(x1+w1/2,x2+w2/2); yi2=min(y1+h1/2,y2+h2/2)
                inter=max(0,xi2-xi1)*max(0,yi2-yi1)
                union=w1*h1+w2*h2-inter
                return inter/union if union>0 else 0

            def build_grid():
                grid = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
                for x in range(int(X_LEN)+1):
                    for y in range(int(Y_LEN)+1):
                        ph=np.array([x,y,1],dtype=np.float32); pd=M_inv@ph
                        px,py=int(pd[0]/pd[2]),int(pd[1]/pd[2])
                        if 0<=px<frame_w and 0<=py<frame_h:
                            cv2.circle(grid,(px,py),4,(0,255,0),-1)
                for x in range(int(X_LEN)+1):
                    p1=M_inv@np.array([x,0,1],dtype=np.float32); p2=M_inv@np.array([x,Y_LEN,1],dtype=np.float32)
                    cv2.line(grid,(int(p1[0]/p1[2]),int(p1[1]/p1[2])),(int(p2[0]/p2[2]),int(p2[1]/p2[2])),(0,200,0),1)
                for y in range(int(Y_LEN)+1):
                    p1=M_inv@np.array([0,y,1],dtype=np.float32); p2=M_inv@np.array([X_LEN,y,1],dtype=np.float32)
                    cv2.line(grid,(int(p1[0]/p1[2]),int(p1[1]/p1[2])),(int(p2[0]/p2[2]),int(p2[1]/p2[2])),(0,200,0),1)
                return grid

            grid_layer = build_grid()
            frame_interval = 1.0 / max(1, target_fps)
            last_process_time = 0; fps_counter = 0; fps_timer = time.time(); start_time = time.time()

            while self._running:
                ret, frame = cap.read()
                if not ret:
                    if self._video_path_override:
                        break
                    if not use_camera:
                        try: int(cfg.get("VIDEO_PATH","0")); break
                        except (ValueError,TypeError): cap.set(cv2.CAP_PROP_POS_FRAMES,0); continue
                    self.msleep(100); continue
                frame_id += 1
                if do_undistort: frame = cv2.undistort(frame, camera_matrix, dist_coeffs)
                # 网格叠加到 frame 上（与原脚本一致，先叠加再送检测）
                frame = cv2.addWeighted(frame, 1.0, grid_layer, 0.5, 0)

                if time.time() - last_process_time >= frame_interval:
                    last_process_time = time.time(); fps_counter += 1
                    results = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                          conf=conf_thres, classes=detect_classes)[0]
                    if results.boxes is None:
                        if frame_id == 1 or frame_id % 100 == 0:
                            self.log_message.emit(f"⏳ 帧{frame_id}: YOLO 未检出任何目标 (conf>{conf_thres})")
                        continue
                    # 有检测结果
                    raw_box_count = len(results.boxes)
                    if frame_id <= 3 or frame_id % 50 == 0:
                        self.log_message.emit(f"帧{frame_id}: 原始检出 {raw_box_count} 个目标")
                    for box in results.boxes:
                            cls = int(box.cls[0]); conf = float(box.conf[0])
                            if conf < conf_thres: continue
                            cx, cy, w_, h_ = box.xywh[0].tolist()
                            foot_x, foot_y = cx, cy + h_/2
                            tid = None
                            for etid, bbox in active_tracks.items():
                                if bbox_iou([cx,cy,w_,h_], bbox) > 0.3:
                                    active_tracks[etid] = [cx,cy,w_,h_]; tid = etid; break
                            if tid is None:
                                track_id_counter += 1; tid = track_id_counter
                                active_tracks[tid] = [cx,cy,w_,h_]
                            ph=np.array([foot_x,foot_y,1],dtype=np.float32); dst_=M_matrix@ph
                            X_real, Y_real = dst_[0]/dst_[2], dst_[1]/dst_[2]

                            # ---- 先画框（所有检出都画，不限场地）----
                            x1=int(cx-w_/2); y1=int(cy-h_/2); x2=int(cx+w_/2); y2=int(cy+h_/2)
                            color=colors[tid%500].tolist()
                            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                            cv2.putText(frame,f"ID:{tid} {model.names[cls]} {conf:.2f}",
                                        (x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1)
                            cv2.circle(frame,(int(foot_x),int(foot_y)),4,color,-1)

                            # ---- 滤波（只影响入库，不影响显示）----
                            valid = True
                            if not (0 <= X_real <= X_LEN and 0 <= Y_real <= Y_LEN):
                                valid = False
                            elif not (0 <= foot_x < frame_w and 0 <= foot_y < frame_h):
                                valid = False
                            elif tid in last_positions:
                                lx,ly=last_positions[tid]
                                if np.sqrt((X_real-lx)**2+(Y_real-ly)**2) > MAX_MOVE: valid = False
                            if not valid: continue
                            last_positions[tid] = (X_real, Y_real)

                            # ---- 滑动窗口平滑去噪 ----
                            if tid not in smooth_buf:
                                smooth_buf[tid] = []
                            smooth_buf[tid].append((X_real, Y_real))
                            if len(smooth_buf[tid]) > SMOOTH_N:
                                smooth_buf[tid].pop(0)
                            buf = smooth_buf[tid]
                            sX = sum(p[0] for p in buf) / len(buf)
                            sY = sum(p[1] for p in buf) / len(buf)

                            # ---- 入库（使用平滑后的坐标）----
                            if self._write_db and tid not in first_recorded:
                                x1c=max(0,int(cx-w_/2)); y1c=max(0,int(cy-h_/2))
                                x2c=min(frame_w,int(cx+w_/2)); y2c=min(frame_h,int(cy+h_/2))
                                if x2c>x1c and y2c>y1c:
                                    crop=frame[y1c:y2c,x1c:x2c]; ok,buf=cv2.imencode(".jpg",crop)
                                    if ok:
                                        cv2.imwrite(os.path.join(FIRST_SIGHT_DIR,f"id_{tid}.jpg"),crop)
                                        try:
                                            conn=get_db()
                                            if conn:
                                                cur=conn.cursor()
                                                try:
                                                    cur.execute("INSERT INTO first_appearance_photo (track_id,label,frame,timestamp,photo) VALUES (%s,%s,%s,%s,%s)",
                                                                (tid,model.names[cls],frame_id,datetime.now().strftime("%Y-%m-%d %H:%M:%S"),buf.tobytes()))
                                                    conn.commit()
                                                except pymysql.err.IntegrityError: pass
                                                finally: conn.close()
                                        except Exception: pass
                                        first_recorded.add(tid)
                            if self._write_db:
                                mysql_cache.append((frame_id,tid,model.names[cls],conf,
                                                    foot_x,foot_y,sX,sY,
                                                    X_LEN, Y_LEN,
                                                    video_path if video_writer else "",
                                                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

                    now_ts = time.time()
                    if self._write_db and now_ts - last_save_time >= save_interval and mysql_cache:
                        try:
                            conn=get_db()
                            if conn:
                                cur=conn.cursor()
                                cur.executemany("INSERT INTO detect_result (frame,track_id,label,confidence,center_x_pixel,center_y_pixel,center_x_m,center_y_m,x_length_m,y_length_m,video_path,timestamp) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",mysql_cache)
                                conn.commit(); conn.close()
                                self._stats["cache_size"]=0
                        except Exception as e: self.log_message.emit(f"DB 写入异常: {e}")
                        mysql_cache.clear(); last_save_time = now_ts

                if time.time() - fps_timer >= 1.0:
                    elapsed=int(time.time()-start_time)
                    self._stats.update({"fps":fps_counter,"active_tracks":len(active_tracks),
                        "total_detections":frame_id,"cache_size":len(mysql_cache),
                        "db_connected":self._write_db,"elapsed":f"{elapsed//60:02d}:{elapsed%60:02d}"})
                    self.stats_updated.emit(self._stats)
                    fps_counter=0; fps_timer=time.time()

                if video_writer is not None:
                    video_writer.write(frame)
                if self._show_preview: self.frame_ready.emit(frame.copy())

            if video_writer is not None:
                video_writer.release()
                self.log_message.emit(f"检测视频已保存")
            cap.release()
            if self._write_db and mysql_cache:
                try:
                    conn=get_db()
                    if conn:
                        cur=conn.cursor()
                        cur.executemany("INSERT INTO detect_result (frame,track_id,label,confidence,center_x_pixel,center_y_pixel,center_x_m,center_y_m,x_length_m,y_length_m,video_path,timestamp) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",mysql_cache)
                        conn.commit(); conn.close()
                        self.log_message.emit(f"✅ 剩余 {len(mysql_cache)} 条数据已写入数据库")
                except Exception as e: self.log_message.emit(f"最终 DB 写入失败: {e}")
            self.log_message.emit("检测已停止"); self.detection_stopped.emit()

        except Exception as e:
            self.log_message.emit(f"❌ 检测异常: {e}")
            traceback.print_exc(); self.detection_stopped.emit()

    def stop(self):
        self._running = False


# ============================================================
# RecordWorker
# ============================================================
class RecordWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    time_updated = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    recording_finished = pyqtSignal(str)

    def __init__(self, config: ConfigManager, output_path: str, do_undistort: bool = False):
        super().__init__()
        self._config = config; self._output_path = output_path; self._running = False
        self._do_undistort = do_undistort

    def run(self):
        self._running = True; cfg = self._config
        os.makedirs(os.path.dirname(self._output_path) or "videos", exist_ok=True)
        try:
            # 加载去畸变参数
            camera_matrix, dist_coeffs = None, None
            if self._do_undistort:
                cam_file = resolve_calib_path(cfg.get("CAMERA_PARAM_FILE", ""))
                if os.path.exists(cam_file):
                    p = np.load(cam_file)
                    camera_matrix, dist_coeffs = p["camera_matrix"], p["dist_coeffs"]
                    LogSignalBus.log(f"录制时启用去畸变: {cam_file}")
                else:
                    LogSignalBus.log("未找到标定文件，录制不去畸变")

            use_camera = cfg.get("USE_CAMERA", False)
            if use_camera:
                ip=cfg.get("CAMERA_IP",""); user=cfg.get("CAMERA_USER","admin")
                passwd=cfg.get("CAMERA_PASS",""); ch=cfg.get("CAMERA_CHANNEL",1)
                urls=[f"rtsp://{user}:{passwd}@{ip}:554/h264/ch{ch}/sub/av_stream",
                      f"rtsp://{user}:{passwd}@{ip}/h264/ch{ch}/sub/av_stream",
                      f"rtsp://{user}:{passwd}@{ip}:554/Streaming/Channels/{ch}01"]
                opened=False
                for rtsp in urls:
                    result=[None]
                    def _try(u):
                        c=cv2.VideoCapture(u)
                        if c.isOpened():
                            r,f=c.read()
                            if r and f is not None: result[0]=c; return
                        c.release()
                    from threading import Thread as _Thr
                    t=_Thr(target=_try, args=(rtsp,), daemon=True); t.start()
                    t.join(timeout=4)
                    if result[0] is not None: cap=result[0]; opened=True; break
                if not opened: self.error_occurred.emit(f"无法连接摄像头 {ip}，请检查 IP/用户名/密码"); return
                passwd=""; user=""; ch=1
            else:
                vp=cfg.get("VIDEO_PATH","0")
                try: idx=int(vp); cap=cv2.VideoCapture(idx)
                except (ValueError,TypeError): cap=cv2.VideoCapture(vp)
            if not cap.isOpened(): self.error_occurred.emit("无法打开视频源"); return
            fps=cap.get(cv2.CAP_PROP_FPS) or 25
            fw=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            fh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            writer=cv2.VideoWriter(self._output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (fw,fh))
            if not writer.isOpened(): self.error_occurred.emit("无法创建视频文件"); cap.release(); return
            LogSignalBus.log(f"开始录制: {self._output_path}")
            start_time=time.time()
            frame_count = 0
            while self._running:
                ret,frame=cap.read()
                if not ret: break
                if camera_matrix is not None:
                    frame = cv2.undistort(frame, camera_matrix, dist_coeffs)
                writer.write(frame)
                # 每3帧才发一次预览，降低 GUI 线程压力，确保按钮可点击
                frame_count += 1
                if frame_count % 3 == 0:
                    self.frame_ready.emit(frame.copy())
                elapsed=int(time.time()-start_time)
                self.time_updated.emit(f"{elapsed//3600:02d}:{(elapsed%3600)//60:02d}:{elapsed%60:02d}")
                self.msleep(10)
            writer.release(); cap.release()
            LogSignalBus.log(f"录制完成: {self._output_path}")
            self.recording_finished.emit(self._output_path)
        except Exception as e:
            self.error_occurred.emit(str(e)); traceback.print_exc()

    def stop(self):
        self._running = False


# ============================================================
# PerspectiveWidget（复用在 PerspectiveDialog 中）
# ============================================================
class PerspectiveWidget(QWidget):
    point_added = pyqtSignal(int, float, float)

    def __init__(self):
        super().__init__()
        self._pixmap: Optional[QPixmap] = None
        self._points: list = []
        self._names = POINT_NAMES
        self.setMinimumSize(500, 350)
        self.setStyleSheet("background-color: #1e1e1e; border: 1px solid #555;")
        self.setCursor(Qt.CrossCursor)

    def set_image(self, path_or_pixmap):
        if isinstance(path_or_pixmap, str): self._pixmap = QPixmap(path_or_pixmap)
        else: self._pixmap = path_or_pixmap
        self._points.clear(); self.update()

    def clear_points(self):
        self._points.clear(); self.update()

    def get_points_ratio(self):
        return [[round(x, 4), round(y, 4)] for x, y in self._points]

    def get_display_rect(self) -> QRectF:
        if self._pixmap is None: return QRectF()
        pw, ph = self._pixmap.width(), self._pixmap.height()
        ww, wh = self.width(), self.height()
        scale = min(ww / pw, wh / ph) if pw > 0 and ph > 0 else 1.0
        dw, dh = pw * scale, ph * scale
        dx, dy = (ww - dw) / 2, (wh - dh) / 2
        return QRectF(dx, dy, dw, dh)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        if self._pixmap is None:
            painter.setPen(QColor(150,150,150))
            f=painter.font(); f.setPointSize(12); painter.setFont(f)
            painter.drawText(self.rect(), Qt.AlignCenter, "请加载参考图片")
            painter.end(); return
        r = self.get_display_rect()
        painter.drawPixmap(r, self._pixmap, QRectF(0,0,self._pixmap.width(),self._pixmap.height()))
        for i, (rx, ry) in enumerate(self._points):
            px = r.x() + rx * r.width(); py = r.y() + ry * r.height()
            painter.setPen(QPen(QColor(0,255,0) if i<3 else QColor(255,200,0), 3))
            painter.setBrush(QColor(255,0,0,80))
            painter.drawEllipse(QPointF(px,py), 8, 8)
            painter.setPen(QColor(0,255,255))
            f=painter.font(); f.setPointSize(11); f.setBold(True); painter.setFont(f)
            painter.drawText(QPointF(px+14,py-10), self._names[i])
        for i in range(len(self._points), 4):
            painter.setPen(QColor(100,100,100))
            f=painter.font(); f.setPointSize(10); f.setBold(False); painter.setFont(f)
            hint_y = r.bottom() + 22 + i*22
            painter.drawText(QPointF(r.left()+5, hint_y), f"○ {self._names[i]} — 待点击")
        if len(self._points) == 4:
            painter.setPen(QPen(QColor(0,255,0,150), 2, Qt.DashLine))
            pts=[QPointF(r.x()+rx*r.width(), r.y()+ry*r.height()) for rx,ry in self._points]
            for i in range(4): painter.drawLine(pts[i], pts[(i+1)%4])
        painter.end()

    def mousePressEvent(self, event):
        if self._pixmap is None or len(self._points) >= 4: return
        r = self.get_display_rect()
        if not r.contains(event.pos()): return
        rel_x = (event.pos().x() - r.x()) / r.width()
        rel_y = (event.pos().y() - r.y()) / r.height()
        rel_x = round(max(0.0, min(1.0, rel_x)), 4)
        rel_y = round(max(0.0, min(1.0, rel_y)), 4)
        self._points.append((rel_x, rel_y))
        self.point_added.emit(len(self._points)-1, rel_x, rel_y)
        self.update()


# ============================================================
# CameraCalibDialog — 新建摄像头标定（上传棋盘格图片 → 生成 npz）
# ============================================================
class CameraCalibDialog(QDialog):
    """新建摄像头：填写连接信息 → 上传棋盘格标定 → 自动创建 profile 关联标定文件"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("新建摄像头")
        self.resize(600, 650)
        self.setMinimumSize(500, 550)
        self._image_paths = []
        self._calib_done = False
        self._output_file = ""
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # ---- 基本信息 ----
        gb_info = QGroupBox("摄像头信息")
        gi = QGridLayout(gb_info); gi.setSpacing(6)
        gi.addWidget(QLabel("名称:"), 0, 0)
        self._edt_name = QLineEdit(""); self._edt_name.setPlaceholderText("唯一标识，如: 门口摄像头-192.168.1.2"); gi.addWidget(self._edt_name, 0, 1)

        gi.addWidget(QLabel("类型:"), 1, 0)
        self._cmb_type = QComboBox(); self._cmb_type.addItems(["本地摄像头", "RTSP 摄像头"]); gi.addWidget(self._cmb_type, 1, 1)
        self._cmb_type.currentIndexChanged.connect(self._on_type_changed)

        # RTSP 字段
        self._lbl_ip = QLabel("IP 地址:"); gi.addWidget(self._lbl_ip, 2, 0)
        self._edt_ip = QLineEdit("192.168.1.2"); gi.addWidget(self._edt_ip, 2, 1)
        self._lbl_user = QLabel("用户名:"); gi.addWidget(self._lbl_user, 3, 0)
        self._edt_user = QLineEdit("admin"); gi.addWidget(self._edt_user, 3, 1)
        self._lbl_pass = QLabel("密码:"); gi.addWidget(self._lbl_pass, 4, 0)
        self._edt_pass = QLineEdit(""); self._edt_pass.setEchoMode(QLineEdit.Password); gi.addWidget(self._edt_pass, 4, 1)
        self._lbl_ch = QLabel("通道:"); gi.addWidget(self._lbl_ch, 5, 0)
        self._spn_ch = QSpinBox(); self._spn_ch.setRange(1,16); gi.addWidget(self._spn_ch, 5, 1)

        # 本地/视频字段
        self._lbl_path = QLabel("视频源:"); gi.addWidget(self._lbl_path, 2, 0)
        self._edt_path = QLineEdit("0"); self._edt_path.setPlaceholderText("摄像头索引或视频路径"); gi.addWidget(self._edt_path, 2, 1)
        self._lbl_path.setVisible(True); self._edt_path.setVisible(True)
        # RTSP 默认隐藏
        self._on_type_changed(0)

        layout.addWidget(gb_info)

        # ---- 标定开关 ----
        self._chk_calib = QCheckBox("进行摄像头标定（去畸变）")
        self._chk_calib.setChecked(True)
        self._chk_calib.setToolTip("勾选后上传棋盘格照片进行标定，生成 .npz 参数文件用于去畸变")
        self._chk_calib.toggled.connect(self._on_calib_toggled)
        layout.addWidget(self._chk_calib)

        # ---- 标定图片（默认显示）----
        self._gb_calib = QGroupBox("摄像头标定（棋盘格照片→生成.npz参数文件）")
        gc = QVBoxLayout(self._gb_calib)
        hint = QLabel("上传 ≥5 张不同角度的 9×6 棋盘格照片")
        hint.setStyleSheet("color:#888; font-size:11px;"); gc.addWidget(hint)
        self._list = QListWidget()
        self._list.setMaximumHeight(80)
        self._list.setStyleSheet("background-color:#1e1e1e; color:#aaa; font-size:10px;"); gc.addWidget(self._list)
        br = QHBoxLayout()
        btn_add = QPushButton("添加照片"); btn_add.clicked.connect(self._add_images); br.addWidget(btn_add)
        btn_clear = QPushButton("清空"); btn_clear.clicked.connect(self._clear); br.addWidget(btn_clear)
        self._btn_calib = QPushButton("开始标定"); self._btn_calib.clicked.connect(self._run_calibration); br.addWidget(self._btn_calib)
        btn_dl = QPushButton("下载棋盘格"); btn_dl.setToolTip("下载标准 9×6 棋盘格图片，打印后用于标定")
        btn_dl.clicked.connect(self._download_chessboard); br.addWidget(btn_dl)
        br.addStretch(); gc.addLayout(br)
        self._progress = QProgressBar(); self._progress.setVisible(False); gc.addWidget(self._progress)
        self._status = QLabel(""); self._status.setStyleSheet("color:#aaa; font-size:10px;"); gc.addWidget(self._status)
        layout.addWidget(self._gb_calib)

        # 按钮
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("注册摄像头")
        btns.button(QDialogButtonBox.Cancel).setText("取消")
        btns.accepted.connect(self._register)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _on_type_changed(self, idx):
        is_rtsp = (idx == 1)
        for w in [self._lbl_ip, self._edt_ip, self._lbl_user, self._edt_user,
                   self._lbl_pass, self._edt_pass, self._lbl_ch, self._spn_ch]:
            w.setVisible(is_rtsp)
        for w in [self._lbl_path, self._edt_path]:
            w.setVisible(not is_rtsp)

    def _on_calib_toggled(self, checked):
        self._gb_calib.setVisible(checked)
        if not checked:
            self._calib_done = False
            self._output_file = ""
            self._status.setText("已跳过标定，将不使用去畸变")

    def _add_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择棋盘格图片", "",
                                                 "图片 (*.jpg *.jpeg *.png *.bmp);;所有 (*)")
        for f in files:
            if f not in self._image_paths:
                self._image_paths.append(f); self._list.addItem(os.path.basename(f))
        self._status.setText(f"已选 {len(self._image_paths)} 张")

    def _clear(self):
        self._image_paths.clear(); self._list.clear(); self._status.setText("")

    def _download_chessboard(self):
        """导出棋盘格图片供用户打印"""
        path, _ = QFileDialog.getSaveFileName(self, "保存棋盘格", "chessboard_9x6.png",
                                               "PNG (*.png);;所有 (*)")
        if path:
            with open(path, 'wb') as f:
                f.write(get_chessboard_png())
            QMessageBox.information(self, "已保存", f"棋盘格已保存到:\n{path}\n\n请打印后用于摄像头标定")

    def _run_calibration(self):
        name = self._edt_name.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请输入摄像头名称"); return
        if len(self._image_paths) < 5:
            QMessageBox.warning(self, "提示", f"至少需要 5 张，当前 {len(self._image_paths)} 张"); return

        # 复制到临时目录
        tmp_dir = f"calib_{name}"
        os.makedirs(tmp_dir, exist_ok=True)
        for i, src in enumerate(self._image_paths):
            ext = os.path.splitext(src)[1] or ".jpg"
            shutil.copy2(src, os.path.join(tmp_dir, f"img_{i:03d}{ext}"))

        self._output_file = f"calibration_data/camera_params_{name}.npz"
        os.makedirs("calibration_data", exist_ok=True)
        self._status.setText("正在标定..."); self._progress.setVisible(True); self._progress.setMaximum(0)
        self._worker = CalibrationWorker(tmp_dir, self._output_file)
        self._worker.progress.connect(lambda i, m: self._status.setText(m))
        self._worker.finished.connect(self._on_calib_done)
        self._worker.start()

    def _on_calib_done(self, success, msg):
        self._progress.setVisible(False)
        if success:
            self._calib_done = True
            self._status.setText(f"✅ {msg.split(chr(10))[0]}")
            QMessageBox.information(self, "标定完成", msg)
        else:
            self._status.setText("标定失败"); self._calib_done = False
            QMessageBox.warning(self, "标定失败", msg)

    def _register(self):
        name = self._edt_name.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请输入摄像头名称"); return

        reg = CameraRegistry.instance()
        if name in reg.list_cameras():
            reply = QMessageBox.question(self, "已存在", f"摄像头「{name}」已存在，是否覆盖？",
                                         QMessageBox.Yes | QMessageBox.No)
            if reply != QMessageBox.Yes:
                return

        is_rtsp = (self._cmb_type.currentIndex() == 1)
        profile = {
            "use_camera": is_rtsp,
            "camera_ip": self._edt_ip.text().strip(),
            "camera_user": self._edt_user.text().strip(),
            "camera_pass": self._edt_pass.text(),
            "camera_channel": self._spn_ch.value(),
            "video_path": self._edt_path.text().strip() if not is_rtsp else "",
            "calib_file": self._output_file if self._calib_done else "",
            "pts_src_ratio": [[0.0,0.0],[0.0,0.0],[0.0,0.0],[0.0,0.0]],
            "x_length_m": 6,
            "y_length_m": 6,
        }
        reg.add_camera(name, profile)
        reg.set_active(name)
        reg.sync_active_to_config(ConfigManager.instance())
        reg.save()
        calib_info = self._output_file if self._calib_done else "跳过（不使用去畸变）"
        LogSignalBus.log(f"已注册摄像头: {name} | 标定: {calib_info}")
        self.accept()


# ============================================================
# PerspectiveDialog — 透视标定弹窗
# ============================================================
class PerspectiveDialog(QDialog):
    def __init__(self, config: ConfigManager, parent=None):
        super().__init__(parent)
        self._cfg = config
        self._reg = CameraRegistry.instance()
        self.setWindowTitle("透视标定 — 点选4个场地角点")
        self.resize(900, 650)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        self._pwidget = PerspectiveWidget()
        self._pwidget.point_added.connect(self._on_point)
        layout.addWidget(self._pwidget, 1)

        # 坐标显示
        row = QHBoxLayout()
        self._coord_lbs = []
        for i in range(4):
            lb = QLabel(f"点{i+1}: —"); lb.setStyleSheet("font-family:monospace;font-size:11px;padding:2px 8px;color:#ccc;")
            row.addWidget(lb); self._coord_lbs.append(lb)
        layout.addLayout(row)

        # 按钮
        btn_row = QHBoxLayout()
        btn_load = QPushButton("加载参考图片")
        btn_load.clicked.connect(self._load_image)
        btn_row.addWidget(btn_load)
        btn_capture = QPushButton("从相机拍照")
        btn_capture.clicked.connect(self._from_camera)
        btn_row.addWidget(btn_capture)
        btn_reset = QPushButton("重置")
        btn_reset.clicked.connect(self._pwidget.clear_points)
        btn_row.addWidget(btn_reset)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        hint = QLabel("按顺序点击：1.坐标原点(左下) → 2.右下 → 3.右上 → 4.左上")
        hint.setStyleSheet("color:#888;font-size:11px;")
        layout.addWidget(hint)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Cancel).setText("取消")
        btns.accepted.connect(self._save)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _load_image(self):
        p,_ = QFileDialog.getOpenFileName(self, "选择参考图", "", "图片 (*.jpg *.jpeg *.png *.bmp);;所有 (*)")
        if p: self._pwidget.set_image(p)

    def _from_camera(self):
        """打开一个临时摄像头预览窗口拍照"""
        QMessageBox.information(self, "提示",
            "将打开摄像头预览窗口。\n按 空格键 拍照，按 Q 退出。\n照片将自动保存到 captured_images/ 并加载。")
        cfg = self._cfg
        os.makedirs(CAPTURED_DIR, exist_ok=True)
        use_camera = cfg.get("USE_CAMERA", False)
        if use_camera:
            ip=cfg.get("CAMERA_IP",""); user=cfg.get("CAMERA_USER","admin")
            passwd=cfg.get("CAMERA_PASS",""); ch=cfg.get("CAMERA_CHANNEL",1)
            rtsp=f"rtsp://{user}:{passwd}@{ip}:554/h264/ch{ch}/sub/av_stream"
            cap=cv2.VideoCapture(rtsp)
        else:
            vp=cfg.get("VIDEO_PATH","0")
            try: idx=int(vp); cap=cv2.VideoCapture(idx)
            except (ValueError,TypeError): cap=cv2.VideoCapture(vp)
        if not cap.isOpened():
            QMessageBox.warning(self,"错误","无法打开相机"); return

        cam_file = resolve_calib_path(cfg.get("CAMERA_PARAM_FILE",""))
        do_undistort = False
        if os.path.exists(cam_file):
            p=np.load(cam_file); camera_matrix=p["camera_matrix"]; dist_coeffs=p["dist_coeffs"]; do_undistort=True

        while True:
            ret, frame = cap.read()
            if not ret: break
            if do_undistort: frame = cv2.undistort(frame, camera_matrix, dist_coeffs)
            cv2.imshow("按空格拍照, Q退出", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                fname = os.path.join(CAPTURED_DIR, f"{cfg.get('CAMERA_IP','camera')}.jpg")
                cv2.imwrite(fname, frame)
                self._pwidget.set_image(fname)
                LogSignalBus.log(f"已保存参考图: {fname}")
                break
            elif key == ord('q'): break
        cap.release(); cv2.destroyAllWindows()

    def _on_point(self, idx, rx, ry):
        self._coord_lbs[idx].setText(f"点{idx+1}: [{rx:.4f}, {ry:.4f}]")

    def _save(self):
        pts = self._pwidget.get_points_ratio()
        if len(pts) != 4:
            QMessageBox.warning(self, "不完整", "请点选全部4个角点")
            return
        # 保存到当前活跃摄像头的 profile
        active = self._reg.get_active_name()
        if active:
            self._reg.update_camera(active, {"pts_src_ratio": pts})
            self._reg.save()
            self._reg.sync_active_to_config(self._cfg)
            LogSignalBus.log(f"已为摄像头「{active}」保存 PTS_SRC_RATIO: {pts}")
        else:
            self._cfg.set("PTS_SRC_RATIO", pts)
            self._cfg.save()
            LogSignalBus.log(f"PTS_SRC_RATIO 已保存到 config: {pts}")
        self.accept()


# ============================================================
# VideoPlayerDialog — Qt 原生视频播放器
# ============================================================
class VideoPlayerDialog(QDialog):
    def __init__(self, video_path: str, parent=None):
        super().__init__(parent)
        self._path = video_path
        self._cap = cv2.VideoCapture(video_path)
        self._total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 25
        self._fidx = 0
        self._paused = False
        self._timer = QTimer()
        self._timer.timeout.connect(self._next_frame)
        self.setWindowTitle(f"视频播放 - {os.path.basename(video_path)}")
        self.resize(960, 640)
        self.setMinimumSize(640, 400)
        self._setup_ui()
        self._timer.start(int(1000 / self._fps))

    def _setup_ui(self):
        self.setStyleSheet("background-color: #1a1a1a;")
        layout = QVBoxLayout(self); layout.setContentsMargins(4,4,4,4); layout.setSpacing(4)

        self._lbl_frame = QLabel("加载中...")
        self._lbl_frame.setAlignment(Qt.AlignCenter)
        self._lbl_frame.setMinimumSize(640, 360)
        self._lbl_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self._lbl_frame, 1)

        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self._btn_play = QPushButton("暂停"); self._btn_play.clicked.connect(self._toggle_pause)
        ctrl.addWidget(self._btn_play)

        self._slider = QSlider(Qt.Horizontal); self._slider.setRange(0, self._total)
        self._slider.sliderMoved.connect(self._seek)
        ctrl.addWidget(self._slider, 1)

        self._lbl_info = QLabel(f"0/{self._total}")
        self._lbl_info.setStyleSheet("color:#aaa; font-family:monospace;")
        ctrl.addWidget(self._lbl_info)

        btn_close = QPushButton("关闭"); btn_close.clicked.connect(self.close)
        ctrl.addWidget(btn_close)
        layout.addLayout(ctrl)

    def _next_frame(self):
        if self._paused: return
        ret, frame = self._cap.read()
        if not ret:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._fidx = 0
            self._timer.stop()
            self._btn_play.setText("重新播放")
            return
        self._fidx += 1
        self._slider.setValue(self._fidx)
        self._lbl_info.setText(f"{self._fidx}/{self._total}")
        # 显示
        h = self._lbl_frame.height(); w = self._lbl_frame.width()
        if h > 10 and w > 10:
            fh, fw = frame.shape[:2]
            scale = min(w/fw, h/fh, 1.0)
            nw, nh = int(fw*scale), int(fh*scale)
            if nw > 1 and nh > 1:
                rgb = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)
                h2, w2, ch = rgb.shape
                qimg = QImage(rgb.data, w2, h2, w2*ch, QImage.Format_RGB888).copy()
                self._lbl_frame.setPixmap(QPixmap.fromImage(qimg))

    def _toggle_pause(self):
        self._paused = not self._paused
        self._btn_play.setText("播放" if self._paused else "暂停")

    def _seek(self, pos):
        self._fidx = pos
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, pos)

    def closeEvent(self, event):
        self._timer.stop()
        self._cap.release()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self._toggle_pause()
        elif event.key() == Qt.Key_Left:
            self._seek(max(0, self._fidx - int(self._fps * 2)))
        elif event.key() == Qt.Key_Right:
            self._seek(min(self._total, self._fidx + int(self._fps * 2)))
        else:
            super().keyPressEvent(event)


# ============================================================
# RecordedVideoDialog — 已录制视频列表
# ============================================================
class RecordedVideoDialog(QDialog):
    detect_requested = pyqtSignal(str)  # 请求对选中的视频进行检测

    def __init__(self, parent=None, show_detect_btn=False):
        super().__init__(parent)
        self.setWindowTitle("视频和照片")
        self.resize(600, 400)
        self._show_detect_btn = show_detect_btn
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        self._list = QListWidget()
        self._list.setStyleSheet("background-color:#1e1e1e; color:#ccc; font-size:12px;")
        layout.addWidget(self._list)
        btn_row = QHBoxLayout()
        btn_play = QPushButton("查看")
        btn_play.clicked.connect(self._play)
        btn_row.addWidget(btn_play)
        if self._show_detect_btn:
            btn_detect = QPushButton("检测此视频")
            btn_detect.setStyleSheet("QPushButton { background-color: #2a6d2a; } QPushButton:hover { background-color: #358535; }")
            btn_detect.clicked.connect(self._detect)
            btn_row.addWidget(btn_detect)
        btn_download = QPushButton("下载")
        btn_download.clicked.connect(self._download)
        btn_row.addWidget(btn_download)
        btn_upload = QPushButton("上传")
        btn_upload.clicked.connect(self._upload)
        btn_row.addWidget(btn_upload)
        btn_delete = QPushButton("删除")
        btn_delete.clicked.connect(self._delete)
        btn_row.addWidget(btn_delete)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        self._refresh()

    def _refresh(self):
        self._list.clear()
        if not os.path.exists("videos"):
            return
        for f in sorted(os.listdir("videos"), reverse=True):
            path = os.path.join("videos", f)
            if os.path.isdir(path):
                continue
            if f.startswith("record_") or f.startswith("photo_"):
                size = os.path.getsize(path)
                size_str = f"{size/1024/1024:.1f} MB" if size > 1024*1024 else f"{size/1024:.0f} KB"
                icon = "🎬" if f.startswith("record_") else "📷"
                item = QListWidgetItem(f"{icon} {f}  [{size_str}]")
                item.setData(Qt.UserRole, path)
                self._list.addItem(item)

    def _play(self):
        item = self._list.currentItem()
        if not item: return
        path = item.data(Qt.UserRole)
        if not path or not os.path.exists(path):
            return
        if path.endswith(".mp4"):
            VideoPlayerDialog(path, self).exec_()
        else:
            # 图片直接用系统预览
            import subprocess; subprocess.run(["open", path])

    def _detect(self):
        item = self._list.currentItem()
        if not item: return
        path = item.data(Qt.UserRole)
        if not path.endswith(".mp4"):
            QMessageBox.warning(self, "提示", "请选择一个视频文件")
            return
        self.detect_requested.emit(path)
        self.accept()

    def _download(self):
        item = self._list.currentItem()
        if not item: return
        path = item.data(Qt.UserRole)
        save_path, _ = QFileDialog.getSaveFileName(self, "保存到", os.path.basename(path))
        if save_path:
            import shutil; shutil.copy2(path, save_path)

    def _upload(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择文件", "",
            "媒体 (*.mp4 *.avi *.jpg *.jpeg *.png *.bmp);;所有 (*)")
        for f in files:
            name = os.path.basename(f)
            dst = os.path.join("videos", name)
            import shutil; shutil.copy2(f, dst)
        self._refresh()

    def _delete(self):
        item = self._list.currentItem()
        if not item: return
        path = item.data(Qt.UserRole)
        reply = QMessageBox.question(self, "确认", f"删除 {os.path.basename(path)}？",
                                      QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes and os.path.exists(path):
            os.remove(path)
            self._refresh()


# ============================================================
# AllCamerasDialog — 查看/编辑所有摄像头配置
# ============================================================
class AllCamerasDialog(QDialog):
    add_camera_requested = pyqtSignal()

    def __init__(self, reg: CameraRegistry, parent=None):
        super().__init__(parent)
        self._reg = reg
        self.setWindowTitle("所有摄像头")
        self.resize(550, 400)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        self._list = QListWidget()
        self._list.setStyleSheet("background-color:#1e1e1e; color:#ccc; font-size:12px;")
        layout.addWidget(self._list)
        btn_row = QHBoxLayout()
        btn_add = QPushButton("添加摄像头")
        btn_add.clicked.connect(self.add_camera_requested.emit)
        btn_row.addWidget(btn_add)
        btn_edit = QPushButton("编辑配置")
        btn_edit.clicked.connect(self._edit)
        btn_row.addWidget(btn_edit)
        btn_delete = QPushButton("删除")
        btn_delete.clicked.connect(self._delete)
        btn_row.addWidget(btn_delete)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        self._refresh()

    def _refresh(self):
        self._list.clear()
        for name in self._reg.list_cameras():
            p = self._reg.get_camera(name)
            use = "RTSP" if p.get("use_camera") else "本地"
            ip = p.get("camera_ip", "")
            calib = "已标定" if p.get("calib_file") else "未标定"
            pts = p.get("pts_src_ratio", [[0]]*4)
            has_pts = any(abs(r[0])>1e-6 or abs(r[1])>1e-6 for r in pts)
            persp = "已透视" if has_pts else "未透视"
            item = QListWidgetItem(f"{name}  [{use}]  IP:{ip}  {calib}  {persp}")
            item.setData(Qt.UserRole, name)
            self._list.addItem(item)

    def _edit(self):
        item = self._list.currentItem()
        if not item: return
        name = item.data(Qt.UserRole)
        profile = self._reg.get_camera(name)
        if not profile: return
        dlg = CameraEditDialog(name, profile, self)
        if dlg.exec_() == QDialog.Accepted:
            new_profile = dlg.get_profile()
            new_name = dlg.get_name()
            if new_name != name:
                self._reg.remove_camera(name)
                self._reg.add_camera(new_name, new_profile)
            else:
                self._reg.update_camera(name, new_profile)
            self._reg.set_active(new_name)
            self._reg.save()
            self._reg.sync_active_to_config(ConfigManager.instance())
            self._refresh()

    def _delete(self):
        item = self._list.currentItem()
        if not item: return
        name = item.data(Qt.UserRole)
        reply = QMessageBox.question(self, "确认", f"删除摄像头「{name}」？",
                                      QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self._reg.remove_camera(name)
            self._reg.save()
            self._refresh()


# ============================================================
# CameraEditDialog — 编辑单个摄像头配置
# ============================================================
class CameraEditDialog(QDialog):
    def __init__(self, name: str, profile: dict, parent=None):
        super().__init__(parent)
        self._name = name
        self._profile = profile.copy()
        self.setWindowTitle(f"编辑摄像头 - {name}")
        self.resize(400, 350)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        g = QGridLayout(); g.setSpacing(6)
        p = self._profile
        g.addWidget(QLabel("名称:"), 0, 0)
        self._edt_name = QLineEdit(self._name); g.addWidget(self._edt_name, 0, 1)
        g.addWidget(QLabel("类型:"), 1, 0)
        self._cmb_type = QComboBox(); self._cmb_type.addItems(["本地", "RTSP"]); self._cmb_type.setCurrentIndex(1 if p.get("use_camera") else 0); g.addWidget(self._cmb_type, 1, 1)
        g.addWidget(QLabel("IP:"), 2, 0); self._edt_ip = QLineEdit(p.get("camera_ip","")); g.addWidget(self._edt_ip, 2, 1)
        g.addWidget(QLabel("用户名:"), 3, 0); self._edt_user = QLineEdit(p.get("camera_user","")); g.addWidget(self._edt_user, 3, 1)
        g.addWidget(QLabel("密码:"), 4, 0); self._edt_pass = QLineEdit(p.get("camera_pass",""))
        self._edt_pass.setEchoMode(QLineEdit.Password); g.addWidget(self._edt_pass, 4, 1)
        g.addWidget(QLabel("通道:"), 5, 0); self._spn_ch = QSpinBox(); self._spn_ch.setValue(p.get("camera_channel",1)); self._spn_ch.setRange(1,16); g.addWidget(self._spn_ch, 5, 1)
        g.addWidget(QLabel("视频源:"), 6, 0); self._edt_video = QLineEdit(p.get("video_path","")); g.addWidget(self._edt_video, 6, 1)
        g.addWidget(QLabel("标定文件:"), 7, 0)
        calib_row = QHBoxLayout()
        self._edt_calib = QLineEdit(p.get("calib_file","")); calib_row.addWidget(self._edt_calib)
        btn_browse = QPushButton("浏览"); btn_browse.setFixedWidth(60)
        btn_browse.clicked.connect(self._browse_calib)
        calib_row.addWidget(btn_browse)
        g.addLayout(calib_row, 7, 1)
        layout.addLayout(g)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Cancel).setText("取消")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _browse_calib(self):
        """浏览 calibration_data/ 目录下的 .npz 标定文件"""
        calib_dir = os.path.join(SCRIPT_DIR, "calibration_data")
        if os.path.isdir(calib_dir):
            start_dir = calib_dir
        else:
            start_dir = SCRIPT_DIR
        path, _ = QFileDialog.getOpenFileName(self, "选择标定文件", start_dir,
                                               "标定文件 (*.npz);;所有 (*)")
        if path:
            # 使用相对路径存储
            try:
                rel = os.path.relpath(path, SCRIPT_DIR)
                self._edt_calib.setText(rel)
            except ValueError:
                self._edt_calib.setText(path)

    def get_name(self) -> str:
        return self._edt_name.text().strip()

    def get_profile(self) -> dict:
        p = self._profile.copy()
        p["use_camera"] = self._cmb_type.currentIndex() == 1
        p["camera_ip"] = self._edt_ip.text()
        p["camera_user"] = self._edt_user.text()
        p["camera_pass"] = self._edt_pass.text()
        p["camera_channel"] = self._spn_ch.value()
        p["video_path"] = self._edt_video.text()
        p["calib_file"] = self._edt_calib.text()
        return p


# ============================================================
# MainWindow — 中央视频预览 + 底部控制栏
# ============================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._cfg = ConfigManager.instance()
        self._reg = CameraRegistry.instance()
        self._log_bus = LogSignalBus.instance()
        self._camera_thread: Optional[CameraThread] = None
        self._detect_worker: Optional[DetectionWorker] = None
        self._record_worker: Optional[RecordWorker] = None
        self._is_previewing = False
        self._is_detecting = False
        self._is_recording = False
        self._grid_was_checked = True
        self._is_persp_mode = False
        self._last_preview_frame: Optional[np.ndarray] = None
        self._grid_layer: Optional[np.ndarray] = None
        self._grid_dims: tuple = (0, 0)
        self._grid_params_hash: str = ""
        self._frame_rendering = False
        self._setup_ui()
        self._connect_log()
        self._init_camera_list()

    # ---------- UI 搭建 ----------
    def _setup_ui(self):
        self.setWindowTitle("单摄像头数据采集系统")
        self.resize(1100, 800)
        self.setMinimumSize(900, 650)

        # 全局暗色样式
        self.setStyleSheet("""
            QMainWindow { background-color: #2b2b2b; }
            QGroupBox { font-weight: bold; color: #ccc; border: 1px solid #555; border-radius: 4px; margin-top: 10px; padding-top: 10px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLabel { color: #ccc; }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background-color: #3c3c3c; color: #ddd; border: 1px solid #555; padding: 3px 5px; border-radius: 3px; }
            QPushButton { background-color: #444; color: #ddd; border: 1px solid #666; padding: 5px 14px; border-radius: 3px; }
            QPushButton:hover { background-color: #555; }
            QPushButton:disabled { background-color: #333; color: #777; }
            QCheckBox { color: #ccc; }
            QProgressBar { background-color: #3c3c3c; color: #4caf50; border: 1px solid #555; text-align: center; }
            QProgressBar::chunk { background-color: #4caf50; }
            QDialog { background-color: #2b2b2b; }
            QListWidget { background-color: #1e1e1e; color: #aaa; border: 1px solid #555; }
        """)

        central = QWidget()
        self.setCentralWidget(central)
        main_v = QVBoxLayout(central)
        main_v.setContentsMargins(8, 8, 8, 6)
        main_v.setSpacing(6)

        # ===== 顶部工具栏 =====
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("当前摄像头:"))
        self._cmb_cameras = QComboBox()
        self._cmb_cameras.setMinimumWidth(180)
        self._cmb_cameras.setToolTip("选择已注册的相机，自动加载其标定文件和透视参数")
        self._cmb_cameras.currentTextChanged.connect(self._on_camera_selected)
        toolbar.addWidget(self._cmb_cameras)

        self._lbl_calib_status = QLabel("")
        self._lbl_calib_status.setStyleSheet("color: #888; font-size: 11px;")
        toolbar.addWidget(self._lbl_calib_status)

        toolbar.addSpacing(10)

        btn_cameras = QPushButton("查看所有摄像头")
        btn_cameras.clicked.connect(self._show_all_cameras)
        toolbar.addWidget(btn_cameras)

        btn_persp = QPushButton("透视标定")
        btn_persp.setToolTip("为当前摄像头点选场地4个角点，建立像素→物理坐标映射")
        btn_persp.clicked.connect(self._open_perspective)
        toolbar.addWidget(btn_persp)

        btn_viewer = QPushButton("查看轨迹")
        btn_viewer.setToolTip("打开轨迹查看器，浏览数据库中已采集的轨迹和首次出现照片")
        btn_viewer.clicked.connect(self._open_trajectory_viewer)
        toolbar.addWidget(btn_viewer)

        btn_videos = QPushButton("视频和照片")
        btn_videos.setToolTip("查看已录制的视频和拍摄的照片")
        btn_videos.clicked.connect(self._open_video_list)
        toolbar.addWidget(btn_videos)

        toolbar.addStretch()
        main_v.addLayout(toolbar)

        # ===== 中央视频预览（QStackedWidget：普通预览 ↔ 透视标定）=====
        self._preview_stack = QStackedWidget()
        self._preview_stack.setMinimumSize(640, 400)
        self._preview_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # 第0页：普通预览
        self._preview = QLabel("视频预览区域\n\n请配置摄像头源后点击「开始预览」")
        self._preview.setAlignment(Qt.AlignCenter)
        self._preview.setStyleSheet(
            "background-color: #1a1a1a; border: 2px solid #444; border-radius: 6px; "
            "color: #666; font-size: 16px;"
        )
        self._preview_stack.addWidget(self._preview)  # index 0

        # 第1页：透视标定模式
        persp_page = QWidget()
        persp_layout = QVBoxLayout(persp_page)
        persp_layout.setContentsMargins(0, 0, 0, 0); persp_layout.setSpacing(4)

        self._persp_widget = PerspectiveWidget()
        self._persp_widget.point_added.connect(self._on_persp_point)
        persp_layout.addWidget(self._persp_widget, 1)

        # 透视模式下的控制条
        persp_ctrl = QWidget()
        persp_ctrl.setStyleSheet("background-color: #333; border-radius: 4px;")
        pc_layout = QHBoxLayout(persp_ctrl); pc_layout.setContentsMargins(8, 4, 8, 4); pc_layout.setSpacing(10)
        pc_layout.addWidget(QLabel("X 长度(m):"))
        self._spn_persp_x = QDoubleSpinBox(); self._spn_persp_x.setRange(0.5, 100); self._spn_persp_x.setDecimals(2); self._spn_persp_x.setValue(6)
        self._spn_persp_x.setFixedWidth(80); pc_layout.addWidget(self._spn_persp_x)
        pc_layout.addWidget(QLabel("Y 长度(m):"))
        self._spn_persp_y = QDoubleSpinBox(); self._spn_persp_y.setRange(0.5, 100); self._spn_persp_y.setDecimals(2); self._spn_persp_y.setValue(6)
        self._spn_persp_y.setFixedWidth(80); pc_layout.addWidget(self._spn_persp_y)

        self._lbl_persp_status = QLabel("按顺序点击4个角点")
        self._lbl_persp_status.setStyleSheet("color: #aaa; font-size: 11px;"); pc_layout.addWidget(self._lbl_persp_status)
        pc_layout.addStretch()

        btn_persp_save = QPushButton("保存"); btn_persp_save.clicked.connect(self._persp_save)
        btn_persp_save.setStyleSheet("background-color: #2a6d2a;"); pc_layout.addWidget(btn_persp_save)
        btn_persp_cancel = QPushButton("取消"); btn_persp_cancel.clicked.connect(self._persp_cancel)
        pc_layout.addWidget(btn_persp_cancel)
        persp_layout.addWidget(persp_ctrl)

        self._preview_stack.addWidget(persp_page)  # index 1
        main_v.addWidget(self._preview_stack, 1)

        # ===== 状态条 =====
        status_row = QHBoxLayout()
        self._lbl_status = QLabel("● 就绪")
        self._lbl_status.setStyleSheet("color: #4caf50; font-weight: bold; font-size: 12px;")
        status_row.addWidget(self._lbl_status)
        status_row.addSpacing(15)
        self._lbl_fps = QLabel("FPS: —"); status_row.addWidget(self._lbl_fps)
        self._lbl_tracks = QLabel("跟踪: —"); status_row.addWidget(self._lbl_tracks)
        self._lbl_dets = QLabel("检测: —"); status_row.addWidget(self._lbl_dets)
        self._lbl_time = QLabel("运行: 00:00"); status_row.addWidget(self._lbl_time)
        status_row.addStretch()
        self._lbl_record_time = QLabel(""); self._lbl_record_time.setStyleSheet("color: #ff4444; font-weight: bold; font-size: 14px;")
        status_row.addWidget(self._lbl_record_time)
        main_v.addLayout(status_row)

        # ===== 控制按钮 =====
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)

        self._btn_preview = QPushButton("开始预览")
        self._btn_preview.setStyleSheet(self._green_btn_style())
        self._btn_preview.clicked.connect(self._toggle_preview)
        ctrl_row.addWidget(self._btn_preview)

        self._btn_record = QPushButton("录制视频")
        self._btn_record.setStyleSheet(self._red_btn_style())
        self._btn_record.clicked.connect(self._toggle_record)
        self._btn_photo = QPushButton("拍照")
        self._btn_photo.setStyleSheet("QPushButton { font-size: 13px; padding: 6px 16px; background-color: #2a5a6d; color: white; border-radius: 4px; } QPushButton:hover { background-color: #356a80; } QPushButton:disabled { background-color: #444; color: #888; }")
        self._btn_photo.clicked.connect(self._take_photo)
        self._btn_photo.setEnabled(False)
        ctrl_row.addWidget(self._btn_photo)

        self._btn_record.setEnabled(False)
        ctrl_row.addWidget(self._btn_record)

        self._btn_detect = QPushButton("开始检测录入")
        self._btn_detect.setStyleSheet(self._green_btn_style())
        self._btn_detect.clicked.connect(self._toggle_detect)
        ctrl_row.addWidget(self._btn_detect)

        self._btn_upload_detect = QPushButton("上传视频检测")
        self._btn_upload_detect.setToolTip("选择本地视频文件进行离线检测识别")
        self._btn_upload_detect.clicked.connect(self._upload_video_detect)
        ctrl_row.addWidget(self._btn_upload_detect)

        self._chk_preview = QCheckBox("显示预览"); self._chk_preview.setChecked(True)
        ctrl_row.addWidget(self._chk_preview)
        self._chk_undistort = QCheckBox("录制去畸变"); self._chk_undistort.setChecked(True)
        self._chk_undistort.setToolTip("录制视频时应用相机标定去畸变")
        ctrl_row.addWidget(self._chk_undistort)
        self._chk_grid = QCheckBox("显示网格"); self._chk_grid.setChecked(True)
        self._chk_grid.setToolTip("在预览画面叠加物理坐标网格（需已标定透视区域）")
        ctrl_row.addWidget(self._chk_grid)
        self._chk_save_video = QCheckBox("保存检测视频"); self._chk_save_video.setChecked(True)
        self._chk_save_video.setToolTip("将检测画面（含框+网格）保存为视频文件到 videos/ 目录")
        ctrl_row.addWidget(self._chk_save_video)
        ctrl_row.addStretch()
        main_v.addLayout(ctrl_row)

        # ===== 日志 =====
        log_gb = QGroupBox("日志")
        log_gb.setCheckable(True)
        log_gb.setChecked(False)
        log_lay = QVBoxLayout(log_gb)
        log_lay.setContentsMargins(4,4,4,4)
        self._log_text = QPlainTextEdit()
        self._log_text.setReadOnly(True)
        self._log_text.setMaximumBlockCount(500)
        self._log_text.setStyleSheet(
            "background-color:#1a1a1a; color:#4caf50; font-family:'Menlo','Consolas','Courier New',monospace; font-size:11px; border:none;")
        self._log_text.setFixedHeight(100)
        log_lay.addWidget(self._log_text)
        main_v.addWidget(log_gb)

        # 状态栏
        self._status_bar = QStatusBar()
        self._status_bar.setStyleSheet("color:#aaa;")
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("就绪")

    @staticmethod
    def _green_btn_style():
        return ("QPushButton { font-size: 13px; padding: 6px 16px; background-color: #2a6d2a; color: white; border-radius: 4px; }"
                "QPushButton:hover { background-color: #358535; } QPushButton:disabled { background-color: #444; color: #888; }")

    @staticmethod
    def _red_btn_style():
        return ("QPushButton { font-size: 13px; padding: 6px 16px; background-color: #8b1a1a; color: white; border-radius: 4px; }"
                "QPushButton:hover { background-color: #a52020; } QPushButton:disabled { background-color: #444; color: #888; }")

    # ---------- 日志 ----------
    def _connect_log(self):
        self._log_bus.message.connect(self._append_log)
        LogSignalBus.log("GUI 启动完成")

    def _append_log(self, msg: str):
        self._log_text.appendPlainText(msg)
        c = self._log_text.textCursor(); c.movePosition(QTextCursor.End); self._log_text.setTextCursor(c)

    # ---------- 相机 Profile 管理 ----------
    def _init_camera_list(self):
        """启动时加载已注册摄像头列表"""
        cameras = self._reg.list_cameras()
        self._cmb_cameras.blockSignals(True)
        self._cmb_cameras.clear()
        if cameras:
            self._cmb_cameras.addItems(cameras)
            active = self._reg.get_active_name()
            if active in cameras:
                self._cmb_cameras.setCurrentText(active)
            else:
                self._cmb_cameras.setCurrentIndex(0)
            self._on_camera_selected(self._cmb_cameras.currentText())
        else:
            self._cmb_cameras.addItem("（未注册任何摄像头，请点击「新建摄像头」）")
            self._lbl_calib_status.setText("⚠ 无摄像头")
        self._cmb_cameras.blockSignals(False)

    def _refresh_camera_list(self):
        """刷新摄像头列表并保持选中"""
        current = self._cmb_cameras.currentText()
        self._cmb_cameras.blockSignals(True)
        self._cmb_cameras.clear()
        cameras = self._reg.list_cameras()
        self._cmb_cameras.addItems(cameras)
        if current in cameras:
            self._cmb_cameras.setCurrentText(current)
        elif cameras:
            self._cmb_cameras.setCurrentIndex(0)
        self._cmb_cameras.blockSignals(False)
        if cameras:
            self._on_camera_selected(self._cmb_cameras.currentText())

    def _on_camera_selected(self, name: str):
        """选中相机时自动同步其标定文件等参数到 config1.json"""
        if not name or name not in self._reg.list_cameras():
            return
        self._reg.set_active(name)
        self._reg.sync_active_to_config(self._cfg)
        profile = self._reg.get_camera(name)
        calib = profile.get("calib_file", "")
        pts = profile.get("pts_src_ratio", [[0,0]]*4)
        has_pts = any(abs(p[0]) > 1e-6 or abs(p[1]) > 1e-6 for p in pts)

        # 更新状态提示
        parts = []
        if calib:
            calib = resolve_calib_path(calib)
        if calib and os.path.exists(calib):
            parts.append(f"✅ 标定: {calib}")
        elif calib:
            parts.append(f"⚠ 标定文件缺失: {calib}")
        else:
            parts.append("— 无标定（不使用去畸变）")
        parts.append("✅ 透视已设" if has_pts else "⚠ 未设透视")
        self._lbl_calib_status.setText(" | ".join(parts))
        self._reg.save()
        LogSignalBus.log(f"切换到摄像头: {name} | 标定: {calib or '无'} | 透视: {'已设' if has_pts else '未设'}")

    def _show_all_cameras(self):
        """显示所有摄像头配置，支持编辑和添加"""
        dlg = AllCamerasDialog(self._reg, self)
        dlg.add_camera_requested.connect(self._open_camera_calib)
        dlg.exec_()
        self._refresh_camera_list()
        self._on_camera_selected(self._cmb_cameras.currentText())

    def _sync_active_to_config(self):
        """在预览/检测前，将当前摄像头 profile 同步到 config1.json"""
        name = self._cmb_cameras.currentText()
        if name in self._reg.list_cameras():
            self._reg.set_active(name)
            self._reg.sync_active_to_config(self._cfg)

    # ---------- 预览 ----------
    def _toggle_preview(self):
        if self._is_previewing:
            self._stop_preview()
        else:
            self._start_preview()

    def _start_preview(self):
        if self._is_detecting:
            QMessageBox.warning(self, "提示", "检测录入中，请先停止检测")
            return
        self._sync_active_to_config()
        self._camera_thread = CameraThread(self._cfg)
        self._camera_thread.frame_ready.connect(self._show_frame)
        self._camera_thread.error_occurred.connect(lambda m: (QMessageBox.warning(self, "错误", m), self._stop_preview()))
        self._camera_thread.start()
        self._is_previewing = True
        self._btn_preview.setText("⏹ 停止预览")
        self._btn_preview.setStyleSheet(self._red_btn_style())
        self._btn_photo.setEnabled(True)
        self._btn_record.setEnabled(True)
        self._lbl_status.setText("● 预览中")
        self._lbl_status.setStyleSheet("color: #4caf50; font-weight: bold; font-size: 12px;")

    def _stop_preview(self):
        if self._camera_thread:
            try: self._camera_thread.frame_ready.disconnect()
            except Exception: pass
            self._camera_thread.stop()
            # 不立即置 None，等线程自然退出防止 QThread 析构崩溃
        self._is_previewing = False
        self._btn_photo.setEnabled(False)
        self._btn_preview.setText("开始预览")
        self._btn_preview.setStyleSheet(self._green_btn_style())
        self._lbl_status.setText("● 就绪")
        self._lbl_status.setStyleSheet("color: #4caf50; font-weight: bold; font-size: 12px;")

    def _grid_needs_rebuild(self, fw, fh):
        pts = self._cfg.get("PTS_SRC_RATIO", [[0,0]]*4)
        params_key = hashlib.md5(json.dumps(pts).encode()).hexdigest()
        return (fw, fh) != self._grid_dims or params_key != self._grid_params_hash

    def _rebuild_grid(self, fw, fh):
        self._grid_layer = None
        self._grid_dims = (fw, fh)
        pts = self._cfg.get("PTS_SRC_RATIO", [[0,0]]*4)
        self._grid_params_hash = hashlib.md5(json.dumps(pts).encode()).hexdigest()

        all_zero = all(abs(p[0]) < 1e-6 and abs(p[1]) < 1e-6 for p in pts)
        if all_zero:
            return  # 未标定透视，不画网格

        X_LEN = self._cfg.get("X_LENGTH_M", 6)
        Y_LEN = self._cfg.get("Y_LENGTH_M", 6)
        pts_ratio = np.array(pts, dtype=np.float32)
        pts_src = np.zeros_like(pts_ratio)
        pts_src[:, 0] = pts_ratio[:, 0] * fw
        pts_src[:, 1] = pts_ratio[:, 1] * fh
        pts_dst = np.float32([[0, 0], [X_LEN, 0], [X_LEN, Y_LEN], [0, Y_LEN]])
        M_matrix = get_perspective_transform(pts_src, pts_dst)
        M_inv = np.linalg.inv(M_matrix)

        grid = np.zeros((fh, fw, 3), dtype=np.uint8)
        for x in range(int(X_LEN) + 1):
            for y in range(int(Y_LEN) + 1):
                ph = np.array([x, y, 1], dtype=np.float32)
                pd = M_inv @ ph
                px, py = int(pd[0] / pd[2]), int(pd[1] / pd[2])
                if 0 <= px < fw and 0 <= py < fh:
                    cv2.circle(grid, (px, py), 4, (0, 255, 0), -1)
        for x in range(int(X_LEN) + 1):
            p1 = M_inv @ np.array([x, 0, 1], dtype=np.float32)
            p2 = M_inv @ np.array([x, Y_LEN, 1], dtype=np.float32)
            cv2.line(grid, (int(p1[0] / p1[2]), int(p1[1] / p1[2])),
                     (int(p2[0] / p2[2]), int(p2[1] / p2[2])), (0, 200, 0), 1)
        for y in range(int(Y_LEN) + 1):
            p1 = M_inv @ np.array([0, y, 1], dtype=np.float32)
            p2 = M_inv @ np.array([X_LEN, y, 1], dtype=np.float32)
            cv2.line(grid, (int(p1[0] / p1[2]), int(p1[1] / p1[2])),
                     (int(p2[0] / p2[2]), int(p2[1] / p2[2])), (0, 200, 0), 1)
        self._grid_layer = grid

    def _show_frame(self, frame: np.ndarray):
        if frame is None:
            return
        try:
            # 保存最后一帧，透视标定使用
            self._last_preview_frame = frame.copy()
        except Exception:
            return
        if self._is_persp_mode:
            return

        # 跳过：上一帧还没渲染完时直接丢弃新帧
        if self._frame_rendering:
            return
        self._frame_rendering = True

        try:
            # 网格叠加
            if self._chk_grid.isChecked():
                fh, fw = frame.shape[:2]
                if self._grid_needs_rebuild(fw, fh):
                    self._rebuild_grid(fw, fh)
                if self._grid_layer is not None:
                    frame = cv2.addWeighted(frame, 1.0, self._grid_layer, 0.5, 0)

            h = self._preview.height() if self._preview else 0
            w = self._preview.width() if self._preview else 0
            if h < 10 or w < 10: return
            fh, fw = frame.shape[:2]
            if fh < 2 or fw < 2: return
            scale = min(w/fw, h/fh, 1.0)
            nw, nh = int(fw*scale), int(fh*scale)
            if nw < 2 or nh < 2: return
            resized = cv2.resize(frame, (nw, nh))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            h2, w2, ch = rgb.shape
            qimg = QImage(rgb.data, w2, h2, w2*ch, QImage.Format_RGB888).copy()
            if self._preview:
                self._preview.setPixmap(QPixmap.fromImage(qimg))
        except Exception:
            pass  # 静默忽略渲染错误，防止崩溃
        finally:
            self._frame_rendering = False

    # ---------- 录制 ----------
    def _toggle_record(self):
        if self._is_recording:
            self._stop_record()
        else:
            self._start_record()

    def _start_record(self):
        if not self._is_previewing:
            QMessageBox.warning(self, "提示", "请先开启预览再录制")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = f"videos/record_{ts}.mp4"
        LogSignalBus.log(f"开始录制: {video_path}")
        # 停止预览，更新 UI（先做，让用户看到反馈）
        self._stop_preview()
        # 录制时自动关闭网格
        self._grid_was_checked = self._chk_grid.isChecked()
        self._chk_grid.setChecked(False)
        self._is_recording = True
        self._btn_record.setEnabled(True)
        self._btn_record.setText("⏹ 停止录制")
        self._btn_record.setStyleSheet(self._red_btn_style())
        self._btn_preview.setEnabled(False)
        self._btn_detect.setEnabled(False)
        self._lbl_status.setText("录制中")
        self._lbl_status.setStyleSheet("color: #ff4444; font-weight: bold; font-size: 12px;")
        # 延迟 300ms 等相机释放，然后启动录制线程
        QTimer.singleShot(300, lambda: self._start_record_delayed(video_path))

    def _start_record_delayed(self, video_path: str):
        if not self._is_recording:
            return
        self._record_worker = RecordWorker(self._cfg, video_path, self._chk_undistort.isChecked())
        self._record_worker.frame_ready.connect(self._show_frame)
        self._record_worker.time_updated.connect(self._lbl_record_time.setText)
        self._record_worker.error_occurred.connect(lambda m: (QMessageBox.warning(self, "错误", m), self._stop_record()))
        self._record_worker.recording_finished.connect(self._on_record_finished)
        self._record_worker.start()

    def _stop_record(self):
        if not self._is_recording:
            return
        if self._record_worker:
            # 断开信号避免 worker 延迟退出时继续刷新 UI
            try: self._record_worker.frame_ready.disconnect()
            except Exception: pass
            try: self._record_worker.time_updated.disconnect()
            except Exception: pass
            try: self._record_worker.recording_finished.disconnect()
            except Exception: pass
            self._record_worker.stop()
            # 不立即置 None
        self._is_recording = False
        self._chk_grid.setChecked(self._grid_was_checked)
        self._btn_record.setText("录制视频")
        self._btn_record.setStyleSheet(self._red_btn_style())
        self._btn_preview.setEnabled(True)
        self._btn_detect.setEnabled(True)
        self._lbl_record_time.setText("")
        self._lbl_status.setText("● 就绪")
        self._lbl_status.setStyleSheet("color: #4caf50; font-weight: bold; font-size: 12px;")

    def _on_record_finished(self, path: str):
        self._stop_record()
        QMessageBox.information(self, "录制完成", f"视频已保存到:\n{path}")

    # ---------- 检测 ----------
    def _toggle_detect(self):
        if self._is_detecting:
            self._stop_detect()
        else:
            self._start_detect()

    def _check_perspective(self) -> bool:
        """检查当前摄像头是否已标定透视区域"""
        active = self._reg.get_active_name()
        if active:
            profile = self._reg.get_camera(active)
            pts = profile.get("pts_src_ratio", [[0,0]]*4) if profile else [[0,0]]*4
        else:
            pts = self._cfg.get("PTS_SRC_RATIO", [[0,0]]*4)
        all_zero = all(abs(p[0]) < 1e-6 and abs(p[1]) < 1e-6 for p in pts)
        if all_zero:
            box = QMessageBox(self)
            box.setWindowTitle("未标定透视区域")
            box.setText("当前摄像头尚未标定透视区域！\n\n如果不标定，物理坐标计算将不准确。\n\n是否现在进行透视标定？")
            btn_yes = box.addButton("去标定", QMessageBox.YesRole)
            btn_no = box.addButton("跳过", QMessageBox.NoRole)
            btn_cancel = box.addButton("取消", QMessageBox.RejectRole)
            box.exec_()
            clicked = box.clickedButton()
            if clicked == btn_yes:
                self._open_perspective()
                # 再次检查
                if active:
                    profile2 = self._reg.get_camera(active)
                    pts2 = profile2.get("pts_src_ratio", [[0,0]]*4) if profile2 else [[0,0]]*4
                else:
                    pts2 = self._cfg.get("PTS_SRC_RATIO", [[0,0]]*4)
                if all(abs(p[0]) < 1e-6 and abs(p[1]) < 1e-6 for p in pts2):
                    return False
            elif clicked == btn_cancel:
                return False
        return True

    def _start_detect(self):
        if self._is_recording:
            QMessageBox.warning(self, "提示", "录制中，请先停止录制")
            return
        if not self._check_perspective():
            return
        if self._is_previewing:
            self._stop_preview()

        self._sync_active_to_config()
        self._detect_worker = DetectionWorker(self._cfg)
        self._detect_worker.show_preview = self._chk_preview.isChecked()
        # 始终写入数据库
        self._detect_worker._save_video = self._chk_save_video.isChecked()
        self._detect_worker.frame_ready.connect(self._show_frame)
        self._detect_worker.stats_updated.connect(self._on_stats)
        self._detect_worker.log_message.connect(lambda m: LogSignalBus.log(m))
        self._detect_worker.error_occurred.connect(lambda m: QMessageBox.warning(self, "检测失败", m))
        self._detect_worker.detection_started.connect(self._on_detect_started)
        self._detect_worker.detection_stopped.connect(self._on_detect_stopped)
        self._detect_worker.start()

        self._btn_detect.setText("⏳ 加载模型中...")
        self._btn_detect.setEnabled(False)
        self._btn_preview.setEnabled(False)
        self._btn_record.setEnabled(False)
        self._btn_upload_detect.setEnabled(False)

    def _stop_detect(self):
        if not self._is_detecting:
            return
        if self._detect_worker:
            try: self._detect_worker.frame_ready.disconnect()
            except Exception: pass
            try: self._detect_worker.stats_updated.disconnect()
            except Exception: pass
            try: self._detect_worker.detection_started.disconnect()
            except Exception: pass
            try: self._detect_worker.detection_stopped.disconnect()
            except Exception: pass
            self._detect_worker.stop()
            # 不立即置 None
        self._is_detecting = False
        self._btn_detect.setText("开始检测录入")
        self._btn_detect.setStyleSheet(self._green_btn_style())
        self._btn_detect.setEnabled(True)
        self._btn_preview.setEnabled(True)
        self._btn_record.setEnabled(True)
        self._btn_upload_detect.setEnabled(True)
        self._lbl_status.setText("● 就绪")
        self._lbl_status.setStyleSheet("color: #4caf50; font-weight: bold; font-size: 12px;")
        self._lbl_fps.setText("FPS: —"); self._lbl_tracks.setText("跟踪: —")
        self._lbl_dets.setText("检测: —")

    def _on_detect_started(self):
        self._is_detecting = True
        self._btn_detect.setText("⏹ 停止检测")
        self._btn_detect.setStyleSheet(self._red_btn_style())
        self._btn_detect.setEnabled(True)
        self._lbl_status.setText("检测录入中")
        self._lbl_status.setStyleSheet("color: #ffaa00; font-weight: bold; font-size: 12px;")

    def _on_detect_stopped(self):
        self._stop_detect()

    def _on_stats(self, stats: dict):
        self._lbl_fps.setText(f"FPS: {stats.get('fps',0)}")
        self._lbl_tracks.setText(f"跟踪: {stats.get('active_tracks',0)}")
        self._lbl_dets.setText(f"检测: {stats.get('total_detections',0)}")
        self._lbl_time.setText(f"运行: {stats.get('elapsed','00:00')}")

    # ---------- 上传视频检测 ----------
    def _upload_video_detect(self):
        dlg = RecordedVideoDialog(self, show_detect_btn=True)
        dlg.detect_requested.connect(self._start_upload_detect)
        dlg.exec_()

    def _start_upload_detect(self, path: str):
        if not path or not os.path.exists(path):
            return
        if not self._check_perspective():
            return
        if self._is_previewing:
            self._stop_preview()
        if self._is_detecting:
            self._stop_detect()

        LogSignalBus.log(f"上传视频检测: {path}")
        self._detect_worker = DetectionWorker(self._cfg, video_path_override=path)
        self._detect_worker.show_preview = self._chk_preview.isChecked()
        # 始终写入数据库
        self._detect_worker._save_video = self._chk_save_video.isChecked()
        self._detect_worker.frame_ready.connect(self._show_frame)
        self._detect_worker.stats_updated.connect(self._on_stats)
        self._detect_worker.log_message.connect(lambda m: LogSignalBus.log(m))
        self._detect_worker.error_occurred.connect(lambda m: QMessageBox.warning(self, "检测失败", m))
        self._detect_worker.detection_started.connect(self._on_detect_started)
        self._detect_worker.detection_stopped.connect(self._on_detect_stopped)
        self._detect_worker.start()

        self._btn_detect.setText("⏳ 加载模型中...")
        self._btn_detect.setEnabled(False)
        self._btn_preview.setEnabled(False)
        self._btn_record.setEnabled(False)

    # ---------- 弹窗 ----------
    def _open_trajectory_viewer(self):
        from trajectory_viewer import TrajectoryViewer
        viewer = TrajectoryViewer(self)
        viewer.exec_()

    def _take_photo(self):
        """保存当前预览帧为照片"""
        if self._last_preview_frame is None:
            QMessageBox.warning(self, "提示", "请先开启预览")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"videos/photo_{ts}.jpg"
        cv2.imwrite(path, self._last_preview_frame)
        LogSignalBus.log(f"已拍照: {path}")

    def _open_video_list(self):
        """显示已录制视频和照片列表"""
        dlg = RecordedVideoDialog(self)
        dlg.exec_()

    def _open_video_player(self):
        """打开视频播放器"""
        default_dir = os.path.join(SCRIPT_DIR, "videos")
        path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", default_dir,
                                               "视频 (*.mp4 *.avi *.mkv *.mov);;所有 (*)")
        if path:
            dlg = VideoPlayerDialog(path, self)
            dlg.exec_()

    # 全局设置已移除

    def _open_camera_calib(self):
        dlg = CameraCalibDialog(self)
        if dlg.exec_() == QDialog.Accepted:
            self._refresh_camera_list()

    # ---------- 透视标定（内联模式）----------
    def _open_perspective(self):
        """在中央预览区直接进入透视标定模式"""
        was_previewing = self._is_previewing
        if self._is_previewing:
            self._stop_preview()

        # 始终从摄像头重新截一帧（无网格的原始画面）
        self._sync_active_to_config()
        cap = None
        raw_frame = None
        try:
            cfg = self._cfg
            if cfg.get("USE_CAMERA", False):
                ip = cfg.get("CAMERA_IP", ""); user = cfg.get("CAMERA_USER", "admin")
                passwd = cfg.get("CAMERA_PASS", ""); ch = cfg.get("CAMERA_CHANNEL", 1)
                rtsp = f"rtsp://{user}:{passwd}@{ip}:554/h264/ch{ch}/sub/av_stream"
                cap = cv2.VideoCapture(rtsp)
            else:
                vp = cfg.get("VIDEO_PATH", "0")
                try: idx = int(vp); cap = cv2.VideoCapture(idx)
                except (ValueError, TypeError): cap = cv2.VideoCapture(vp)
            if cap and cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    cam_file = resolve_calib_path(cfg.get("CAMERA_PARAM_FILE", ""))
                    if os.path.exists(cam_file):
                        p = np.load(cam_file)
                        frame = cv2.undistort(frame, p["camera_matrix"], p["dist_coeffs"])
                    raw_frame = frame
        except Exception: pass
        finally:
            if cap: cap.release()

        if raw_frame is None:
            QMessageBox.warning(self, "提示", "请先开启预览获取摄像头画面，再进行透视标定")
            return

        # 进入透视模式：把原始帧转成 QPixmap 加载到 PerspectiveWidget
        frame_rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        qimg = QImage(frame_rgb.data, w, h, w * ch, QImage.Format_RGB888).copy()
        self._persp_widget.set_image(QPixmap.fromImage(qimg))

        # 加载当前摄像头的场地尺寸
        active = self._reg.get_active_name()
        if active:
            profile = self._reg.get_camera(active)
            if profile:
                self._spn_persp_x.setValue(profile.get("x_length_m", 6))
                self._spn_persp_y.setValue(profile.get("y_length_m", 6))

        self._is_persp_mode = True
        self._was_previewing_before_persp = was_previewing
        self._preview_stack.setCurrentIndex(1)
        self._lbl_persp_status.setText("按顺序点击4个角点: 1.原点(左下)→2.右下→3.右上→4.左上")
        self._btn_preview.setEnabled(False)
        self._btn_detect.setEnabled(False)
        self._btn_record.setEnabled(False)
        self._btn_upload_detect.setEnabled(False)
        self._lbl_status.setText("透视标定模式")
        self._lbl_status.setStyleSheet("color: #ffaa00; font-weight: bold; font-size: 12px;")
        LogSignalBus.log("进入透视标定模式")

    def _on_persp_point(self, idx, rx, ry):
        self._lbl_persp_status.setText(f"已点选 {idx+1}/4: 点{idx+1}=[{rx:.4f},{ry:.4f}] | {POINT_NAMES[idx]}")

    def _persp_save(self):
        pts = self._persp_widget.get_points_ratio()
        if len(pts) != 4:
            QMessageBox.warning(self, "不完整", "请点选全部4个角点")
            return
        x_len = self._spn_persp_x.value()
        y_len = self._spn_persp_y.value()

        active = self._reg.get_active_name()
        if active:
            self._reg.update_camera(active, {
                "pts_src_ratio": pts,
                "x_length_m": x_len,
                "y_length_m": y_len,
            })
            self._reg.save()
            self._reg.sync_active_to_config(self._cfg)
            LogSignalBus.log(f"已为「{active}」保存透视: {pts} 场地: {x_len}x{y_len}m")
        else:
            self._cfg.set("PTS_SRC_RATIO", pts)
            self._cfg.set("X_LENGTH_M", x_len)
            self._cfg.set("Y_LENGTH_M", y_len)
            self._cfg.save()
            LogSignalBus.log(f"已保存透视: {pts} 场地: {x_len}x{y_len}m")

        self._exit_persp_mode()

    def _persp_cancel(self):
        self._exit_persp_mode()

    def _exit_persp_mode(self):
        self._is_persp_mode = False
        self._grid_dims = (0, 0)  # 强制重建网格
        self._preview_stack.setCurrentIndex(0)
        self._btn_preview.setEnabled(True)
        self._btn_detect.setEnabled(True)
        self._btn_record.setEnabled(True)
        self._btn_upload_detect.setEnabled(True)
        self._lbl_status.setText("● 就绪")
        self._lbl_status.setStyleSheet("color: #4caf50; font-weight: bold; font-size: 12px;")
        LogSignalBus.log("退出透视标定模式")

        # 恢复预览（如果之前是预览状态）
        if self._was_previewing_before_persp:
            self._start_preview()

        # 刷新状态
        name = self._cmb_cameras.currentText()
        if name in self._reg.list_cameras():
            self._on_camera_selected(name)

    # ---------- 关闭 ----------
    def closeEvent(self, event):
        try: LogSignalBus.log("正在关闭...")
        except Exception: pass
        self.hide()
        # 停止并等待所有线程退出，防止 QThread 析构崩溃
        for attr in ['_camera_thread', '_detect_worker', '_record_worker']:
            worker = getattr(self, attr, None)
            if worker is not None:
                try:
                    if worker.isRunning():
                        worker._running = False
                        if not worker.wait(3000):
                            worker.terminate()
                            worker.wait(500)
                except Exception:
                    pass
                try: setattr(self, attr, None)
                except Exception: pass
        try: cv2.destroyAllWindows()
        except Exception: pass
        event.accept()


# ============================================================
# 入口
# ============================================================
def main():
    # ---- 全局异常捕获，防止意外退出 ----
    def _global_excepthook(exc_type, exc_value, exc_tb):
        import traceback as tb
        err_msg = ''.join(tb.format_exception(exc_type, exc_value, exc_tb))
        print(err_msg, file=sys.stderr)
        LogSignalBus.log(f"❌ 未捕获异常: {exc_value}")
        # 弹窗提示用户
        try:
            QMessageBox.critical(None, "程序异常",
                f"发生未预期的错误，程序将继续运行：\n\n{exc_value}\n\n详情已输出到终端")
        except Exception:
            pass
        # 不退出，让 Qt 默认处理
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _global_excepthook

    app = QApplication(sys.argv)
    app.setApplicationName("TrajectoryCollector")

    # 全局深色主题（消除 macOS 白色标题栏）
    app.setStyle("Fusion")
    from PyQt5.QtGui import QPalette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(43, 43, 43))
    palette.setColor(QPalette.WindowText, QColor(204, 204, 204))
    palette.setColor(QPalette.Base, QColor(30, 30, 30))
    palette.setColor(QPalette.AlternateBase, QColor(43, 43, 43))
    palette.setColor(QPalette.Text, QColor(204, 204, 204))
    palette.setColor(QPalette.Button, QColor(60, 60, 60))
    palette.setColor(QPalette.ButtonText, QColor(204, 204, 204))
    palette.setColor(QPalette.Highlight, QColor(42, 109, 42))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)

    # 启动前预加载模型（和 Trajectory1-4.py 一样在主线程加载，丝滑不卡）
    cfg = ConfigManager.instance()
    model_path = cfg.get("MODEL_PATH", "yolov8n.pt")
    if os.path.exists(model_path):
        print(f"加载模型: {model_path} ...")
        get_yolo_model(model_path)
        print("模型就绪")
    else:
        print(f"警告: 模型文件不存在 {model_path}")

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
