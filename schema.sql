-- =============================================
-- 轨迹可视化系统 - 数据库初始化脚本
-- 数据库: yolo_result
-- 与 Trajectory1-4.py 建表逻辑兼容
-- =============================================

CREATE DATABASE IF NOT EXISTS yolo_result
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE yolo_result;

-- 检测结果表（与 Trajectory1-4.py 兼容）
CREATE TABLE IF NOT EXISTS detect_result (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    frame           INT            DEFAULT NULL COMMENT '帧号',
    track_id        INT            DEFAULT NULL COMMENT '跟踪ID',
    label           VARCHAR(255)   DEFAULT NULL COMMENT '类别名称(person/car等)',
    confidence      FLOAT          DEFAULT NULL COMMENT '检测置信度',
    center_x_pixel  FLOAT          DEFAULT NULL COMMENT '目标底边中心像素X',
    center_y_pixel  FLOAT          DEFAULT NULL COMMENT '目标底边中心像素Y',
    center_x_m      FLOAT          DEFAULT NULL COMMENT '真实世界坐标X(米)',
    center_y_m      FLOAT          DEFAULT NULL COMMENT '真实世界坐标Y(米)',
    timestamp       DATETIME(6)    DEFAULT NULL COMMENT '检测时间',
    INDEX idx_track_id (track_id),
    INDEX idx_timestamp (timestamp)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='目标检测结果表';

-- 首次出现抓拍照片表（与 Trajectory1-4.py 兼容）
CREATE TABLE IF NOT EXISTS first_appearance_photo (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    track_id        INT            DEFAULT NULL COMMENT '跟踪ID（UNIQUE约束保证一个目标只有一张）',
    label           VARCHAR(255)   DEFAULT NULL COMMENT '类别名称',
    frame           INT            DEFAULT NULL COMMENT '首次出现帧号',
    timestamp       DATETIME(6)    DEFAULT NULL COMMENT '抓拍时间',
    photo           LONGBLOB       DEFAULT NULL COMMENT '裁剪图片二进制数据',
    UNIQUE KEY uk_track_id (track_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='目标首次出现抓拍照片表';
