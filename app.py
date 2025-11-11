# === Установка зависимостей ===
# pip install ultralytics gradio opencv-python pillow

import gradio as gr
import cv2
from ultralytics import YOLO
from PIL import Image
import numpy as np

# === 1. Загружаем обученную модель ===
# Укажи путь к своим весам YOLOv11n-seg
model = YOLO("runs/segment/train_yolo11n_exp1/weights/best.pt")


# === 2. Функция для сегментации ===
def segment_image(img):
    """
    Принимает изображение (numpy array или PIL),
    выполняет сегментацию через YOLO и возвращает картинку с наложенными масками.
    """
    # Конвертируем в OpenCV-формат (BGR)
    if isinstance(img, Image.Image):
        img = np.array(img)
    results = model.predict(source=img, conf=0.5, imgsz=640, verbose=False)

    # Берём визуализацию первого результата
    result_image = results[0].plot()  # рисует маски и боксы
    result_image = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    return result_image


# === 3. Интерфейс Gradio ===
demo = gr.Interface(
    fn=segment_image,
    inputs=[
        gr.Image(label="Загрузите изображение или сделайте фото", type="pil", sources=["upload", "webcam"])
    ],
    outputs=gr.Image(label="Результат сегментации"),
    title="YOLOv11n Segmentation Demo",
    description="Загрузите изображение с поездами или инфраструктурой, чтобы увидеть сегментацию объектов."
)

# === 4. Запуск ===
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
