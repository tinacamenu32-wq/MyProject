# Trajectory

基于 YOLOv8 的单摄像头目标检测与轨迹采集系统，提供 PyQt5 桌面 GUI 界面，支持实时检测、轨迹记录、视频录制、摄像头标定等功能。

## 功能

- **实时检测录入** — YOLOv8 + ByteTrack 目标检测与跟踪，实时显示检测框和物理坐标网格
- **轨迹入库** — 检测结果（像素坐标、物理坐标、时间戳、关联视频）写入 MySQL
- **首次截图** — 目标首次出现时自动抓拍保存
- **轨迹查看** — 时间筛选、物理坐标轨迹图、首次照片展示、关联视频播放
- **视频录制** — 支持原始视频录制和检测画面保存
- **透视标定** — 画面内点选 4 角建立像素→物理坐标映射
- **相机管理** — 多摄像头注册，每个摄像头独立标定文件和透视参数
- **离线可用** — 无需联网，YOLO 模型本地加载

## 快速开始

### 环境要求

- Python 3.8+
- MySQL 5.7+（本地 127.0.0.1:3306）

### 安装依赖

```bash
pip install PyQt5 pymysql ultralytics opencv-python numpy matplotlib lap
```

### 启动

```bash
python gui_main.py
```

### MySQL 配置

数据库默认配置：`127.0.0.1:3306` / `root` / `123456` / `yolo_result`

建表语句见 `schema.sql`，首次运行检测时自动创建。

## 目录结构

```
Trajectory/
├── gui_main.py                  # 主界面
├── trajectory_viewer.py         # 轨迹查看器
├── perspective_transform.py     # 透视变换工具
├── schema.sql                   # 数据库建表
├── requirements.txt             # Python 依赖
├── yolov8n.pt                   # YOLOv8 模型权重
├── config_data/                 # 配置文件
│   ├── config1.json
│   └── cameras.json
├── calibration_data/            # 标定参数 (.npz)
├── captured_images/             # 摄像头采样截图
├── first_sighting_photos/       # 目标首次出现照片
├── videos/                      # 录制的视频
└── legacy/                      # 原始参考脚本
    ├── Trajectory1-4.py         # 原始单摄像头检测
    ├── calibrate_camera.py      # 原始相机标定
    └── ...
```

## 使用流程

1. **新建摄像头** → 填写连接信息 → 上传棋盘格照片标定（或跳过）
2. **透视标定** → 开启预览 → 点选画面中场地 4 个角点
3. **开始预览** → 查看实时画面和物理坐标网格
4. **开始检测录入** → YOLO 检测 + 跟踪 + 入库 + 保存检测视频
5. **查看轨迹** → 在轨迹查看器中浏览和分析历史数据

## 快捷键

| 操作 | 按键 |
|------|------|
| 视频播放 暂停/播放 | 空格 |
| 视频播放 快进/快退 | ← → |
| 视频播放 退出 | Q |

## License

MIT
