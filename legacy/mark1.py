import cv2
import os
import json

# ========== 配置路径 ==========
CONFIG_PATH = "config1.json"     # ← 只更新这里
IMG_PATH = r"C:\app\pyworkplace\yolo\ultralytics-8.3.183\captured_images\192.168.1.2.jpg"

# 最大显示窗口大小
MAX_WIDTH = 800
MAX_HEIGHT = 600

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
    h, w = img.shape[:2]

    # 计算缩放比例以适应窗口
    scale = min(MAX_WIDTH / w, MAX_HEIGHT / h, 1)
    display_img = img.copy()
    if scale < 1:
        display_img = cv2.resize(display_img, (int(w * scale), int(h * scale)))

    def click_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            idx = len(points)
            if idx >= 4:
                print("⚠️ 已完成 4 个点的标定")
                return

            ox = int(x / scale)
            oy = int(y / scale)

            # 转为相对比例坐标
            rel_x = round(ox / w, 4)
            rel_y = round(oy / h, 4)
            points.append([rel_x, rel_y])

            print(f"👉 第 {idx+1} 个点 {POINT_NAMES[idx]}: ({rel_x}, {rel_y})")

            # 显示标记
            cv2.circle(display_img, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(display_img, POINT_NAMES[idx], (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 1)
            cv2.imshow("image", display_img)

    print(f"\n🔧 开始标定: {img_path}")
    print("请依次点击以下 4 个点：")
    for i, name in enumerate(POINT_NAMES, 1):
        print(f"{i}. {name}")

    cv2.imshow("image", display_img)
    cv2.setMouseCallback("image", click_event)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(points) != 4:
        raise ValueError("❌ 必须点击 4 个标定点！")

    return points


# ========== 执行标定 ==========
points_ratio = calibrate_image(IMG_PATH)

print("\n📌 标定完成：")
print(points_ratio)

# ========== 更新 config.json 中的 PTS_SRC_RATIO ==========
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
else:
    config = {}

# 只更新这个字段
config["PTS_SRC_RATIO"] = points_ratio

with open(CONFIG_PATH, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=4, ensure_ascii=False)

print(f"\n✅ 已更新到 {CONFIG_PATH} 中的 PTS_SRC_RATIO 字段")
