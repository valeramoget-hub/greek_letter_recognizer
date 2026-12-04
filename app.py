"""Графическое приложение для распознавания греческих букв."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import torch
from PIL import Image, ImageOps, ImageTk
from model import GreekCNN

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "greek_cnn.pth"
CLASSES = ["α", "β", "χ", "δ", "ε"]
IMAGE_SIZE = 64

def prepare_image(path):
    image = Image.open(path).convert("L")
    # Приводим изображение к виду: белый фон, темный символ.
    arr = np.asarray(image)
    if arr.mean() < 127:
        image = ImageOps.invert(image)
    image = ImageOps.autocontrast(image)
    arr = np.asarray(image)
    mask = arr < 245
    if mask.any():
        ys, xs = np.where(mask)
        crop = image.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        side = max(crop.size) + 16
        square = Image.new("L", (side, side), 255)
        square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        image = square
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
    return tensor.unsqueeze(0).unsqueeze(0), image

class RecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Распознавание греческих букв — вариант 15")
        self.root.geometry("620x560")
        self.root.minsize(540, 500)
        self.model = None
        self.preview = None

        title = tk.Label(root, text="Распознавание греческих букв",
                         font=("Arial", 19, "bold"))
        title.pack(pady=(18, 5))
        subtitle = tk.Label(root, text="Классы: α   β   χ   δ   ε",
                            font=("Arial", 14))
        subtitle.pack(pady=5)

        self.status = tk.Label(root, text="Загрузка модели...", font=("Arial", 10))
        self.status.pack(pady=8)

        self.image_label = tk.Label(root, text="Здесь будет отображено изображение",
                                    width=35, height=12, relief="groove")
        self.image_label.pack(pady=12)

        tk.Button(root, text="Выбрать изображение", command=self.open_image,
                  font=("Arial", 12), width=24).pack(pady=8)

        self.result = tk.Label(root, text="Результат: —", font=("Arial", 18, "bold"))
        self.result.pack(pady=10)
        self.details = tk.Label(root, text="", font=("Arial", 11), justify="left")
        self.details.pack(pady=5)

        tk.Label(root, text="Поддерживаемые форматы: PNG, JPG, JPEG, BMP",
                 font=("Arial", 9), fg="gray").pack(side="bottom", pady=12)
        self.load_model()

    def load_model(self):
        if not MODEL_PATH.exists():
            self.status.config(text="Модель не найдена. Сначала выполните обучение.")
            return
        try:
            checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
            self.model = GreekCNN(num_classes=len(checkpoint.get("classes", CLASSES)))
            self.model.load_state_dict(checkpoint["model_state"])
            self.model.eval()
            self.status.config(text="Модель успешно загружена и готова к работе.")
        except Exception as exc:
            self.status.config(text="Не удалось загрузить модель.")
            messagebox.showerror("Ошибка модели", str(exc))

    def open_image(self):
        if self.model is None:
            messagebox.showwarning(
                "Модель не готова",
                "Сначала создайте данные и обучите сеть: см. README.md."
            )
            return
        path = filedialog.askopenfilename(
            title="Выберите изображение символа",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not path:
            return
        try:
            tensor, processed = prepare_image(path)
            display = Image.open(path).convert("RGB")
            display.thumbnail((250, 220))
            self.preview = ImageTk.PhotoImage(display)
            self.image_label.config(image=self.preview, text="", width=250, height=220)

            with torch.no_grad():
                probabilities = torch.softmax(self.model(tensor), dim=1)[0]
            index = int(probabilities.argmax().item())
            confidence = float(probabilities[index].item()) * 100
            self.result.config(text=f"Результат: {CLASSES[index]}")
            lines = ["Вероятности по классам:"]
            for i, symbol in enumerate(CLASSES):
                lines.append(f"{symbol}: {probabilities[i].item() * 100:.2f}%")
            self.details.config(text="\n".join(lines))
        except Exception as exc:
            messagebox.showerror("Ошибка обработки изображения", str(exc))

def main():
    root = tk.Tk()
    RecognizerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
