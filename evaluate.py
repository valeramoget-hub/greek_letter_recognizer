"""
Независимая оценка сохранённой модели на тестовой выборке.
Расчёт classification report и матрицы ошибок.
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from model import GreekCNN

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLASSES = ["α", "β", "χ", "δ", "ε"]
IMAGE_SIZE = 64
BATCH_SIZE = 32

class SymbolDataset(Dataset):
    def __init__(self, split):
        self.items = []
        for label in range(len(CLASSES)):
            folder = DATA / split / str(label)
            if not folder.exists():
                raise FileNotFoundError(
                    f"Не найдены данные {folder}. Сначала выполните: python generate_dataset.py"
                )
            self.items += [(p, label) for p in sorted(folder.glob("*.png"))]
        if not self.items:
            raise RuntimeError(f"Пустая выборка: {split}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        image = Image.open(path).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE))
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).unsqueeze(0)
        return tensor, label

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)

    checkpoint = torch.load(ROOT / "greek_cnn.pth", map_location=device, weights_only=False)
    model = GreekCNN(num_classes=len(checkpoint.get("classes", CLASSES)))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    test_ds = SymbolDataset("test")
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=CLASSES, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    print("\n=== Матрица ошибок ===")
    print(cm)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.title("Матрица ошибок на тестовой выборке")
    plt.tight_layout()
    plt.savefig(ROOT / "confusion_matrix.png", dpi=160)
    plt.close()

    with open(ROOT / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write("Classification Report\n")
        f.write("=====================\n")
        f.write(classification_report(all_labels, all_preds, target_names=CLASSES, digits=4))
        f.write("\nConfusion Matrix\n")
        f.write("================\n")
        f.write(str(cm))

    print("\nСохранены confusion_matrix.png и evaluation_report.txt")

if __name__ == "__main__":
    main()