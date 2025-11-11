# --- 1. Установка и импорт ---
# Установи ultralytics (если не установлено)
# pip install ultralytics

from ultralytics import YOLO

# --- 2. Загружаем модель YOLOv11n ---
# Можно использовать yolov11n.pt (для детекции) или yolov11n-seg.pt (для сегментации)
model = YOLO("yolo11n-seg.pt")

# --- 3. Запуск обучения ---
# Укажи путь к data.yaml, который сгенерировал Roboflow
results = model.train(
    data="dataset/data.yaml",  # путь к твоему файлу data.yaml
    epochs=100,                # число эпох
    imgsz=640,                 # размер изображения
    batch=8,                   # размер батча (уменьши, если мало VRAM)
    device='cpu',                  # 0 = первая видеокарта, "cpu" = без GPU
    name="train_yolo11n_exp1", # имя папки с результатами
    workers=2,                 # потоки загрузки данных
    optimizer="auto",          # оптимизатор (auto = подбирает сам)
    verbose=True,              # подробный вывод
)

# --- 4. Проверка лучшей модели ---
# После обучения YOLO автоматически сохраняет веса в runs/detect/train_yolo11n_exp1/weights/best.pt

# Можно запустить предсказание на тестовых изображениях:
pred = model.predict(
    source="dataset/test/images",  # папка с тестовыми фото
    conf=0.5,                      # порог уверенности
    save=True,                     # сохранить результаты в runs/predict/
    show=False                     # не открывать окна
)

# --- 5. Просмотр результатов обучения ---
# YOLO сохраняет логи и графики в папке runs/detect/train_yolo11n_exp1/
print("Лучшие веса модели:", results.best)
