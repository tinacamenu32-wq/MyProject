import cv2
import os
import json

# ========== 配置文件路径 ==========
CONFIG_PATH = "config2.json"
IMG_FOLDER = r"C:captured_images"

# ========== 获取图片列表 ==========
img_files = [f for f in os.listdir(IMG_FOLDER) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
img_files.sort()  # 确保顺序

if len(img_files) < 2:
    raise ValueError("❌ captured_images 文件夹中至少需要两张图片！")

# 最大显示窗口大小
MAX_WIDTH = 800
MAX_HEIGHT = 600

# 标定提示（按顺序）
POINT_NAMES = [
    "坐标原点（左下）",
    "右下点",
    "右上点",
    "左上点"
]

def calibrate_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"❌ 图片未找到: {img_path}")

    points = []
    height, width = img.shape[:2]

    # 缩放比例
    scale = min(MAX_WIDTH / width, MAX_HEIGHT / height, 1)
    display_img = img.copy()
    if scale < 1:
        display_img = cv2.resize(display_img, (int(width * scale), int(height * scale)))

    def click_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            idx = len(points)
            if idx >= 4:
                print("✅ 已经标定4个点！")
                return

            orig_x = int(x / scale)
            orig_y = int(y / scale)

            # 转换为相对坐标
            rel_x = round(orig_x / width, 4)
            rel_y = round(orig_y / height, 4)
            points.append([rel_x, rel_y])

            print(f"✅ 第 {idx + 1} 个点 {POINT_NAMES[idx]}: ({rel_x}, {rel_y})")

            # 显示标记
            cv2.circle(display_img, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(display_img, POINT_NAMES[idx], (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
            cv2.imshow("image", display_img)

    print(f"\n🔧 标定图片: {img_path}")
    print("请依次点击四个点：")
    for i, name in enumerate(POINT_NAMES, 1):
        print(f"{i}. {name}")

    cv2.imshow("image", display_img)
    cv2.setMouseCallback("image", click_event)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(points) != 4:
        raise ValueError("❌ 标定点数量不够，需要点击四个点！")

    return points

# ========== 标定两张图片 ==========
pts_src_ratio_all = []
for img_file in img_files[:2]:  # 只标定前两张
    img_path = os.path.join(IMG_FOLDER, img_file)
    pts = calibrate_image(img_path)
    pts_src_ratio_all.append(pts)

print("\n📌 所有图片标定完成（相对坐标）：")
for i, pts in enumerate(pts_src_ratio_all, 1):
    print(f"图片{i}: {pts}")

# ========== 保存到 JSON ==========
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

config["PTS_SRC_RATIO"] = pts_src_ratio_all

with open(CONFIG_PATH, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)

print(f"\n✅ 已更新 {CONFIG_PATH} 中的 PTS_SRC_RATIO 字段！")
