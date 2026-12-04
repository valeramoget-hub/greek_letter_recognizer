"""Обучение CNN и сохранение модели, истории и графика."""
from pathlib import Path
import json
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib.pyplot as plt

from model import GreekCNN

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLASSES = ["α", "β", "χ", "δ", "ε"]
IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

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

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total

def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)

    train_ds = SymbolDataset("train")
    val_ds = SymbolDataset("val")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = GreekCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_accuracy = -1.0

    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        print(
            f"Эпоха {epoch + 1:02d}/{EPOCHS} | "
            f"loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"accuracy={train_acc:.3f} | val_accuracy={val_acc:.3f}"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(
                {"model_state": model.state_dict(), "classes": CLASSES,
                 "image_size": IMAGE_SIZE},
                ROOT / "greek_cnn.pth"
            )

    with open(ROOT / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    epochs = range(1, EPOCHS + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["train_accuracy"], label="Обучающая выборка")
    plt.plot(epochs, history["val_accuracy"], label="Проверочная выборка")
    plt.xlabel("Эпоха")
    plt.ylabel("Точность")
    plt.title("Изменение точности в процессе обучения")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "training_accuracy.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["train_loss"], label="Обучающая выборка")
    plt.plot(epochs, history["val_loss"], label="Проверочная выборка")
    plt.xlabel("Эпоха")
    plt.ylabel("Функция потерь")
    plt.title("Изменение функции потерь")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "training_loss.png", dpi=160)
    plt.close()

    print("\nОбучение завершено.")
    print(f"Лучшая точность на проверочной выборке: {best_accuracy:.4f}")
    print("Сохранены greek_cnn.pth, training_history.json и графики обучения.")

if __name__ == "__main__":
    main()
