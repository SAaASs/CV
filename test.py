
from ultralytics import YOLO

MODEL_PATH = "runs/segment/train_yolo11n_exp1/weights/best.pt"

DATA_PATH = "dataset/data.yaml"

model = YOLO(MODEL_PATH)

results = model.val(
    data=DATA_PATH,
    split="test",
    imgsz=640,
    conf=0.5,
    iou=0.5,
    save_json=True,
    device='cpu'
)

# 5️⃣ Выводим основные метрики
print("\n=== Итоговые метрики YOLOv11n-seg ===")
print(f"mAP@[0.5:0.95] (Mask): {results.box.map:.3f}")
print(f"mAP@0.5 (Mask): {results.box.map50:.3f}")
print(f"mAP@[0.5:0.95] (Box): {results.seg.map:.3f}")
print(f"mAP@0.5 (Box): {results.seg.map50:.3f}")
print("\nПодробные результаты сохранены в:", results.save_dir)
