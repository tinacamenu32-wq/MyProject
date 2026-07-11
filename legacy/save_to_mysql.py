"""
将 Trajectory2.py / Trajectory9.py 输出的 CSV 数据写入 MySQL 数据库。

兼容 Trajectory1-4.py 的建表结构：
  - detect_result: id, frame, track_id, label, confidence,
                   center_x_pixel, center_y_pixel, center_x_m, center_y_m, timestamp
  - first_appearance_photo: id, track_id, label, frame, timestamp, photo (LONGBLOB)

用法:
    python save_to_mysql.py --csv output/detect_xxx/data.csv --photos first_sighting_photos/
"""
import argparse
import csv
import os
import sys
from datetime import datetime

try:
    import pymysql
except ImportError:
    print("⚠️ 请安装 pymysql: pip install pymysql")
    sys.exit(1)


DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "123456",
    "database": "yolo_result",
    "charset": "utf8mb4",
}


def get_connection():
    return pymysql.connect(**DB_CONFIG)


def init_tables():
    """创建数据表（与 Trajectory1-4.py 兼容）"""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS detect_result (
            id              INT AUTO_INCREMENT PRIMARY KEY,
            frame           INT            DEFAULT NULL,
            track_id        INT            DEFAULT NULL,
            label           VARCHAR(255)   DEFAULT NULL,
            confidence      FLOAT          DEFAULT NULL,
            center_x_pixel  FLOAT          DEFAULT NULL,
            center_y_pixel  FLOAT          DEFAULT NULL,
            center_x_m      FLOAT          DEFAULT NULL,
            center_y_m      FLOAT          DEFAULT NULL,
            timestamp       DATETIME(6)    DEFAULT NULL,
            INDEX idx_track_id (track_id),
            INDEX idx_timestamp (timestamp)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS first_appearance_photo (
            id              INT AUTO_INCREMENT PRIMARY KEY,
            track_id        INT            DEFAULT NULL,
            label           VARCHAR(255)   DEFAULT NULL,
            frame           INT            DEFAULT NULL,
            timestamp       DATETIME(6)    DEFAULT NULL,
            photo           LONGBLOB       DEFAULT NULL,
            UNIQUE KEY uk_track_id (track_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    conn.commit()
    conn.close()
    print("✅ 数据表已就绪")


def import_csv(csv_path: str, batch_size: int = 500):
    """将 CSV 检测结果批量写入 detect_result 表"""
    if not os.path.exists(csv_path):
        print(f"❌ CSV 文件不存在: {csv_path}")
        return

    conn = get_connection()
    cur = conn.cursor()

    inserted = 0
    batch = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame       = int(row.get("frame", 0))
            track_id    = int(row.get("track_id", -1))
            label       = row.get("label", "unknown")
            confidence  = float(row.get("confidence", 0))
            cx_pixel    = float(row.get("center_x_pixel", 0))
            cy_pixel    = float(row.get("center_y_pixel", 0))
            cx_m        = float(row.get("center_x_m", 0))
            cy_m        = float(row.get("center_y_m", 0))
            world_time  = row.get("world_time") or row.get("utc_time") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            batch.append((frame, track_id, label, confidence,
                          cx_pixel, cy_pixel, cx_m, cy_m, world_time))

            if len(batch) >= batch_size:
                cur.executemany("""
                    INSERT INTO detect_result
                    (frame, track_id, label, confidence,
                     center_x_pixel, center_y_pixel,
                     center_x_m, center_y_m, timestamp)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """, batch)
                conn.commit()
                inserted += len(batch)
                print(f"  已写入 {inserted} 条...")
                batch.clear()

    if batch:
        cur.executemany("""
            INSERT INTO detect_result
            (frame, track_id, label, confidence,
             center_x_pixel, center_y_pixel,
             center_x_m, center_y_m, timestamp)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, batch)
        conn.commit()
        inserted += len(batch)

    conn.close()
    print(f"✅ 共写入 {inserted} 条检测记录到数据库")


def import_photos(photos_dir: str):
    """扫描 first_sighting_photos 目录，将照片写入 first_appearance_photo 表"""
    if not os.path.isdir(photos_dir):
        print(f"⚠️ 照片目录不存在，跳过: {photos_dir}")
        return

    conn = get_connection()
    cur = conn.cursor()

    inserted = 0
    for fname in sorted(os.listdir(photos_dir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        # 解析文件名: id_1.jpg 或 id_2_frame_72.jpg
        base = os.path.splitext(fname)[0]
        parts = base.split("_")
        track_id = None
        frame = 0

        if parts[0] == "id" and len(parts) >= 2:
            try:
                track_id = int(parts[1])
            except ValueError:
                continue
            if "frame" in parts:
                try:
                    idx = parts.index("frame")
                    frame = int(parts[idx + 1])
                except (ValueError, IndexError):
                    pass

        if track_id is None:
            continue

        abs_path = os.path.join(photos_dir, fname)
        with open(abs_path, "rb") as img_file:
            photo_blob = img_file.read()

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 使用 INSERT IGNORE 跳过已存在的 track_id（UNIQUE 约束）
        cur.execute(
            """INSERT IGNORE INTO first_appearance_photo
               (track_id, label, frame, timestamp, photo)
               VALUES (%s, 'person', %s, %s, %s)""",
            (track_id, frame, timestamp, photo_blob)
        )
        conn.commit()
        if cur.rowcount > 0:
            inserted += 1
            print(f"  📷 Track {track_id}: {fname}")

    conn.close()
    print(f"✅ 共写入 {inserted} 张照片记录")


def main():
    parser = argparse.ArgumentParser(description="将轨迹检测数据写入 MySQL")
    parser.add_argument("--csv", required=True, help="CSV 文件路径")
    parser.add_argument("--photos", default="first_sighting_photos", help="首次出现照片目录")
    args = parser.parse_args()

    print("=" * 50)
    print("🚀 轨迹数据 → MySQL 入库工具")
    print("=" * 50)

    init_tables()
    import_csv(args.csv)
    import_photos(args.photos)

    print("\n🎉 全部完成！可启动 Web 后端进行可视化查看。")


if __name__ == "__main__":
    main()
