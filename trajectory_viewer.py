#!/usr/bin/env python3
"""
轨迹查看器 —— 从 MySQL 数据库提取轨迹数据及首次出现照片并可视化
"""

import sys
import os
import numpy as np
import pymysql

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QSplitter, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QGroupBox, QGridLayout, QMessageBox,
    QLineEdit, QComboBox, QWidget, QSizePolicy, QProgressBar,
    QDateTimeEdit,
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer, QDateTime
from PyQt5.QtGui import QImage, QPixmap, QFont

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# 导入配置管理器
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
from gui_main import ConfigManager, LogSignalBus


# ============================================================
# TrajectoryViewer Dialog
# ============================================================
class TrajectoryViewer(QDialog):
    _sig_tracks = pyqtSignal(object)
    _sig_points = pyqtSignal(int, object)
    _sig_photo = pyqtSignal(int, object)
    _sig_error = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cfg = ConfigManager.instance()
        self._points_cache: dict = {}
        self._current_track = 0
        self._video_path = ""
        self.setWindowTitle("轨迹查看器")
        # 信号连接
        self._sig_tracks.connect(self._on_tracks_loaded)
        self._sig_points.connect(self._plot_track)
        self._sig_photo.connect(self._on_photo_loaded)
        self._sig_error.connect(lambda e: self._lbl_status.setText(f"❌ {e}"))
        self.resize(1200, 720)
        self.setMinimumSize(1000, 600)
        self._setup_ui()
        self._refresh_tracks()

    def _setup_ui(self):
        self.setStyleSheet("""
            QDialog { background-color: #2b2b2b; }
            QGroupBox { font-weight: bold; color: #ccc; border: 1px solid #555; border-radius: 4px; margin-top: 10px; padding-top: 10px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLabel { color: #ccc; }
            QLineEdit, QComboBox { background-color: #3c3c3c; color: #ddd; border: 1px solid #555; padding: 3px 5px; border-radius: 3px; }
            QPushButton { background-color: #444; color: #ddd; border: 1px solid #666; padding: 5px 14px; border-radius: 3px; }
            QPushButton:hover { background-color: #555; }
            QListWidget { background-color: #1e1e1e; color: #ccc; border: 1px solid #555; font-size: 11px; }
            QListWidget::item:selected { background-color: #2a6d2a; }
            QListWidget::item:hover { background-color: #3a3a3a; }
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # ---- 顶栏 ----
        top = QHBoxLayout()
        top.addWidget(QLabel("时间:"))
        self._dt_start = QDateTimeEdit(QDateTime.currentDateTime().addYears(-1))
        self._dt_start.setDisplayFormat("yyyy-MM-dd HH:mm")
        self._dt_start.setCalendarPopup(True)
        top.addWidget(self._dt_start)
        top.addWidget(QLabel("至"))
        self._dt_end = QDateTimeEdit(QDateTime.currentDateTime())
        self._dt_end.setDisplayFormat("yyyy-MM-dd HH:mm")
        self._dt_end.setCalendarPopup(True)
        top.addWidget(self._dt_end)

        self._cmb_filter = QComboBox()
        self._cmb_filter.addItems(["全部", "人", "自行车", "汽车", "摩托车", "卡车", "其他"])
        self._cmb_filter.currentTextChanged.connect(self._refresh_tracks)
        top.addWidget(QLabel("标签:")); top.addWidget(self._cmb_filter)

        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self._refresh_tracks)
        top.addWidget(btn_refresh)

        btn_delete = QPushButton("删除选中")
        btn_delete.setToolTip("删除当前选中的轨迹及其首次出现照片")
        btn_delete.clicked.connect(self._delete_track)
        btn_delete.setStyleSheet("QPushButton { background-color: #6b2020; } QPushButton:hover { background-color: #8b2828; }")
        top.addWidget(btn_delete)

        top.addStretch()
        main_layout.addLayout(top)

        # ---- 主体三栏 ----
        splitter = QSplitter(Qt.Horizontal)

        # 左: 轨迹列表
        left = QWidget()
        ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
        ll.addWidget(QLabel("轨迹列表"))
        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._on_track_selected)
        ll.addWidget(self._list)
        self._lbl_track_count = QLabel("共 0 条"); self._lbl_track_count.setStyleSheet("color: #888; font-size: 10px;")
        ll.addWidget(self._lbl_track_count)
        splitter.addWidget(left)

        # 中: 轨迹图
        center = QWidget()
        cl = QVBoxLayout(center); cl.setContentsMargins(0,0,0,0)
        self._fig = Figure(figsize=(5, 5), dpi=100, facecolor='#2b2b2b')
        self._ax = self._fig.add_subplot(111)
        self._ax.set_facecolor('#1e1e1e')
        self._ax.tick_params(colors='#aaa')
        self._ax.spines['bottom'].set_color('#555')
        self._ax.spines['left'].set_color('#555')
        self._ax.spines['top'].set_visible(False)
        self._ax.spines['right'].set_visible(False)
        self._ax.set_xlabel('X (米)', color='#aaa'); self._ax.set_ylabel('Y (米)', color='#aaa')
        self._ax.set_title('选择一条轨迹', color='#aaa', fontsize=12)
        self._canvas = FigureCanvas(self._fig)
        self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        cl.addWidget(self._canvas)
        splitter.addWidget(center)

        # 右: 照片 + 信息
        right = QWidget()
        rl = QVBoxLayout(right); rl.setContentsMargins(0,0,0,0)
        gb_photo = QGroupBox("首次出现照片")
        pl = QVBoxLayout(gb_photo)
        self._lbl_photo = QLabel("未选择")
        self._lbl_photo.setAlignment(Qt.AlignCenter)
        self._lbl_photo.setMinimumSize(200, 200)
        self._lbl_photo.setStyleSheet("background-color: #1a1a1a; border: 1px solid #555; color: #666;")
        pl.addWidget(self._lbl_photo)
        rl.addWidget(gb_photo)

        gb_info = QGroupBox("轨迹信息")
        gi = QGridLayout(gb_info); gi.setSpacing(4)
        gi.addWidget(QLabel("标签:"), 0, 0); self._lbl_info_label = QLabel("—"); gi.addWidget(self._lbl_info_label, 0, 1)
        gi.addWidget(QLabel("X范围:"), 3, 0); self._lbl_info_x = QLabel("—"); gi.addWidget(self._lbl_info_x, 3, 1)
        gi.addWidget(QLabel("Y范围:"), 4, 0); self._lbl_info_y = QLabel("—"); gi.addWidget(self._lbl_info_y, 4, 1)
        gi.addWidget(QLabel("首次出现:"), 5, 0); self._lbl_info_time = QLabel("—"); gi.addWidget(self._lbl_info_time, 5, 1)
        rl.addWidget(gb_info)

        self._btn_play_video = QPushButton("播放关联视频")
        self._btn_play_video.setEnabled(False)
        self._btn_play_video.setToolTip("播放该轨迹对应的检测视频")
        self._btn_play_video.clicked.connect(self._play_associated_video)
        self._btn_play_video.setStyleSheet("QPushButton { background-color: #2a5a2a; padding: 6px; } QPushButton:hover { background-color: #357035; } QPushButton:disabled { background-color: #444; }")
        rl.addWidget(self._btn_play_video)

        rl.addStretch()
        splitter.addWidget(right)

        splitter.setSizes([250, 550, 300])
        main_layout.addWidget(splitter, 1)

        # ---- 底栏 ----
        bottom = QHBoxLayout()
        self._progress = QProgressBar(); self._progress.setVisible(False); self._progress.setFixedWidth(200)
        bottom.addWidget(self._progress)
        bottom.addStretch()
        self._lbl_status = QLabel("就绪"); self._lbl_status.setStyleSheet("color: #888;")
        bottom.addWidget(self._lbl_status)
        main_layout.addLayout(bottom)

    # ---------- 数据加载 ----------
    def _refresh_tracks(self):
        self._list.clear(); self._points_cache.clear()
        self._lbl_track_count.setText("加载中...")
        start = self._dt_start.dateTime().toString("yyyy-MM-dd HH:mm:ss")
        end = self._dt_end.dateTime().toString("yyyy-MM-dd HH:mm:ss")
        self._run_db(lambda cur: cur.execute("""
            SELECT track_id, label, COUNT(*) AS cnt,
                   MIN(timestamp) AS first_time,
                   MIN(center_x_m) AS min_x, MAX(center_x_m) AS max_x,
                   MIN(center_y_m) AS min_y, MAX(center_y_m) AS max_y
            FROM detect_result
            WHERE timestamp >= %s AND timestamp <= %s
            GROUP BY track_id, label
            ORDER BY track_id
        """, (start, end)), self._on_tracks_loaded)

    def _run_db(self, query_fn, callback):
        mysql_cfg = self._cfg.get("MYSQL", {})
        def runner():
            try:
                conn = pymysql.connect(
                    host=mysql_cfg.get("HOST","127.0.0.1"), port=mysql_cfg.get("PORT",3306),
                    user=mysql_cfg.get("USER","root"), password=mysql_cfg.get("PASSWORD","123456"),
                    database=mysql_cfg.get("DB","yolo_result"), charset="utf8mb4", connect_timeout=5)
                cur = conn.cursor()
                query_fn(cur)
                rows = cur.fetchall()
                conn.close()
                # 回到 GUI 线程执行回调
                self._sig_tracks.emit(rows)
            except Exception as e:
                self._sig_error.emit(str(e))
        from threading import Thread
        Thread(target=runner, daemon=True).start()

    def _on_tracks_loaded(self, rows):
        self._list.clear()
        label_filter = self._cmb_filter.currentText()
        _label_map = {"人": "person", "自行车": "bicycle", "汽车": "car", "摩托车": "motorcycle", "卡车": "truck"}
        en_label = _label_map.get(label_filter, label_filter)
        filtered = rows if label_filter == "全部" else [r for r in rows if r[1] == en_label]
        self._lbl_track_count.setText(f"共 {len(filtered)} 条轨迹")
        for r in filtered:
            tid, label, cnt, first_time, min_x, max_x, min_y, max_y = r
            ts = first_time.strftime("%m-%d %H:%M") if first_time else ""
            _label_cn = {"person":"人","bicycle":"自行车","car":"汽车","motorcycle":"摩托车","truck":"卡车"}.get(label, label)
            item = QListWidgetItem(f"[{_label_cn}]  {ts}")
            item.setData(Qt.UserRole, tid)
            self._list.addItem(item)
        self._lbl_status.setText("就绪")

    # ---------- 删除轨迹 ----------
    def _delete_track(self):
        row = self._list.currentRow()
        if row < 0:
            QMessageBox.warning(self, "提示", "请先在左侧列表中选择一条轨迹")
            return
        item = self._list.item(row)
        tid = item.data(Qt.UserRole)
        reply = QMessageBox.question(self, "确认删除",
            f"确定要删除所选轨迹的所有数据吗？\n\n"
            "这将同时删除 detect_result 和 first_appearance_photo 中的相关记录。",
            QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return

        mysql_cfg = self._cfg.get("MYSQL", {})
        def do_delete():
            try:
                conn = pymysql.connect(
                    host=mysql_cfg.get("HOST","127.0.0.1"), port=mysql_cfg.get("PORT",3306),
                    user=mysql_cfg.get("USER","root"), password=mysql_cfg.get("PASSWORD","123456"),
                    database=mysql_cfg.get("DB","yolo_result"), charset="utf8mb4", connect_timeout=5)
                cur = conn.cursor()
                # 先查出关联视频路径
                cur.execute("SELECT DISTINCT video_path FROM detect_result WHERE track_id=%s AND video_path != ''", (tid,))
                video_paths = [r[0] for r in cur.fetchall() if r[0]]
                # 删除数据库记录
                cur.execute("DELETE FROM detect_result WHERE track_id=%s", (tid,))
                cur.execute("DELETE FROM first_appearance_photo WHERE track_id=%s", (tid,))
                conn.commit()
                conn.close()
                # 删除关联视频文件
                for vp in video_paths:
                    if os.path.exists(vp):
                        os.remove(vp)
            except Exception as e:
                self._sig_error.emit(str(e))
        from threading import Thread
        Thread(target=do_delete, daemon=True).start()

        # 从列表移除
        self._list.takeItem(row)
        self._lbl_photo.setText("(已删除)")
        self._ax.clear(); self._ax.set_facecolor('#1e1e1e')
        self._ax.set_title("轨迹已删除", color='#aaa', fontsize=12)
        self._canvas.draw()
        self._lbl_status.setText("已删除")

    # ---------- 轨迹选中 ----------
    def _on_track_selected(self, row: int):
        if row < 0: return
        item = self._list.item(row)
        tid = item.data(Qt.UserRole)
        self._current_track = tid

        # 加载轨迹点
        mysql_cfg = self._cfg.get("MYSQL", {})
        def load_points():
            try:
                conn = pymysql.connect(
                    host=mysql_cfg.get("HOST","127.0.0.1"), port=mysql_cfg.get("PORT",3306),
                    user=mysql_cfg.get("USER","root"), password=mysql_cfg.get("PASSWORD","123456"),
                    database=mysql_cfg.get("DB","yolo_result"), charset="utf8mb4", connect_timeout=5)
                cur = conn.cursor()
                cur.execute("SELECT center_x_m, center_y_m, frame, timestamp, x_length_m, y_length_m, video_path FROM detect_result WHERE track_id=%s ORDER BY frame", (tid,))
                pts = cur.fetchall()
                conn.close()
                self._points_cache[tid] = pts
                self._sig_points.emit(tid, pts)
            except Exception as e:
                self._sig_error.emit(str(e))
        from threading import Thread
        Thread(target=load_points, daemon=True).start()

        # 加载照片
        def load_photo():
            try:
                conn = pymysql.connect(
                    host=mysql_cfg.get("HOST","127.0.0.1"), port=mysql_cfg.get("PORT",3306),
                    user=mysql_cfg.get("USER","root"), password=mysql_cfg.get("PASSWORD","123456"),
                    database=mysql_cfg.get("DB","yolo_result"), charset="utf8mb4", connect_timeout=5)
                cur = conn.cursor()
                cur.execute("SELECT photo, label, frame, timestamp FROM first_appearance_photo WHERE track_id=%s", (tid,))
                row = cur.fetchone()
                conn.close()
                self._sig_photo.emit(tid, row)
            except Exception as e:
                pass
        from threading import Thread
        Thread(target=load_photo, daemon=True).start()

    # ---------- 绘图 ----------
    def _plot_track(self, tid: int, pts: list):
        if not pts or tid != self._current_track:
            return
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        frames = [p[2] for p in pts]
        # 从数据库读取该轨迹拍摄时的场地尺寸（每条轨迹记录了自己的 x_length_m, y_length_m）
        field_x = pts[0][4] if len(pts[0]) > 4 and pts[0][4] else 6.0
        field_y = pts[0][5] if len(pts[0]) > 5 and pts[0][5] else 6.0

        self._ax.clear()
        self._ax.set_facecolor('#1e1e1e')

        if len(pts) > 1:
            import matplotlib.cm as cm
            norm_frames = [(f - frames[0]) / max(1, frames[-1] - frames[0]) for f in frames]
            for i in range(len(pts) - 1):
                c = cm.viridis(norm_frames[i])
                self._ax.plot(xs[i:i+2], ys[i:i+2], color=c, linewidth=1.5, alpha=0.8)
            self._ax.scatter([xs[0]], [ys[0]], c='#4caf50', s=60, zorder=5, label='起点', edgecolors='white', linewidth=0.5)
            self._ax.scatter([xs[-1]], [ys[-1]], c='#f44336', s=60, zorder=5, label='终点', edgecolors='white', linewidth=0.5)
        else:
            self._ax.scatter(xs, ys, c='#4caf50', s=40)

        # 坐标轴范围 = 该轨迹拍摄时的场地尺寸
        margin = 0.3
        self._ax.set_xlim(-margin, field_x + margin)
        self._ax.set_ylim(-margin, field_y + margin)
        self._ax.set_xlabel(f'X (米)  场地: {field_x}×{field_y}米', color='#aaa')
        self._ax.set_ylabel('Y (米)', color='#aaa')
        self._ax.set_title('', color='#ccc', fontsize=13)
        self._ax.tick_params(colors='#aaa')
        self._ax.spines['bottom'].set_color('#555'); self._ax.spines['left'].set_color('#555')
        self._ax.spines['top'].set_visible(False); self._ax.spines['right'].set_visible(False)
        self._ax.grid(True, alpha=0.2, color='#666')
        if self._ax.get_legend_handles_labels()[0]:
            self._ax.legend(loc='upper right', facecolor='#333', edgecolor='#555', labelcolor='#ccc', fontsize=8)

        # 场地边界矩形
        from matplotlib.patches import Rectangle
        self._ax.add_patch(Rectangle((0, 0), field_x, field_y,
            fill=False, edgecolor='#4caf50', linewidth=1.5, linestyle='--', alpha=0.6))
        if field_x > 0 and field_y > 0:
            self._ax.set_aspect('equal')

        self._canvas.draw()

    def _on_photo_loaded(self, tid: int, row):
        if tid != self._current_track: return
        if row and row[0]:
            try:
                img_data = row[0]
                img_array = np.frombuffer(img_data, dtype=np.uint8)
                import cv2
                bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb.shape
                    qimg = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888).copy()
                    pix = QPixmap.fromImage(qimg)
                    # 缩放到显示区域
                    scaled = pix.scaled(self._lbl_photo.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    self._lbl_photo.setPixmap(scaled)
                    # 更新信息
                    label, frame_no, ts = row[1], row[2], row[3]
                    _cn = {"person":"人","bicycle":"自行车","car":"汽车","motorcycle":"摩托车","truck":"卡车"}.get(str(label), str(label))
                    self._lbl_info_label.setText(_cn)
                    self._lbl_info_time.setText(str(ts))
                else:
                    self._lbl_photo.setText("(解码失败)")
            except Exception:
                self._lbl_photo.setText("(加载失败)")
        else:
            self._lbl_photo.setText("(无照片)")

        # 更新轨迹信息
        pts = self._points_cache.get(tid, [])
        if pts:
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            self._lbl_info_x.setText(f"{min(xs):.2f} ~ {max(xs):.2f} m")
            self._lbl_info_y.setText(f"{min(ys):.2f} ~ {max(ys):.2f} m")
            # 提取视频路径（每个点都记录了 video_path，取第一个非空的）
            self._video_path = ""
            for p in pts:
                if len(p) > 6 and p[6]:
                    self._video_path = p[6]; break
        else:
            self._video_path = ""

        # 视频播放按钮
        if self._video_path and os.path.exists(self._video_path):
            self._btn_play_video.setEnabled(True)
            self._btn_play_video.setText(f"播放: {os.path.basename(self._video_path)}")
        elif self._video_path:
            self._btn_play_video.setEnabled(False)
            self._btn_play_video.setText("⚠ 视频文件已丢失")
        else:
            self._btn_play_video.setEnabled(False)
            self._btn_play_video.setText("无关联视频")

    def _play_associated_video(self):
        """播放当前轨迹关联的检测视频"""
        if not self._video_path or not os.path.exists(self._video_path):
            QMessageBox.warning(self, "提示", "关联视频文件不存在")
            return
        from gui_main import VideoPlayerDialog
        dlg = VideoPlayerDialog(self._video_path, self)
        dlg.exec_()


# ============================================================
# 独立运行入口
# ============================================================
def main():
    from PyQt5.QtWidgets import QApplication
    app = QApplication(sys.argv)
    viewer = TrajectoryViewer()
    viewer.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
