"""
Генерация синтетической выборки для распознавания α, β, χ, δ, ε.
Изображения создаются из установленных системных шрифтов с вариациями
масштаба, положения, поворота и толщины символов.
"""
from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLASSES = ["α", "β", "χ", "δ", "ε"]
SPLITS = {"train": 500, "val": 100, "test": 150}
SIZE = 64

def find_fonts():
    candidates = []
    # Windows
    win = Path("C:/Windows/Fonts")
    if win.exists():
        for name in ["arial.ttf", "arialbd.ttf", "times.ttf", "timesbd.ttf",
                     "calibri.ttf", "calibrib.ttf", "segoeui.ttf",
                     "seguisym.ttf", "tahoma.ttf", "verdana.ttf"]:
            p = win / name
            if p.exists():
                candidates.append(p)
        candidates += list(win.glob("*.ttf"))[:40]
    # Linux
    for folder in [Path("/usr/share/fonts/truetype/dejavu"),
                   Path("/usr/share/fonts/truetype/liberation"),
                   Path("/usr/share/fonts/truetype/freefont"),
                   Path("/usr/share/fonts/truetype/noto")]:
        if folder.exists():
            candidates += list(folder.glob("*.ttf"))
    # macOS
    for folder in [Path("/System/Library/Fonts"), Path("/Library/Fonts")]:
        if folder.exists():
            candidates += list(folder.glob("*.ttf"))
    unique = []
    seen = set()
    for p in candidates:
        if str(p) not in seen:
            seen.add(str(p))
            try:
                # Проверяем, что шрифт способен отобразить греческий символ.
                f = ImageFont.truetype(str(p), 32)
                test = Image.new("L", (64, 64), 255)
                ImageDraw.Draw(test).text((5, 5), "αβχδε", font=f, fill=0)
                if test.getbbox() is not None:
                    unique.append(p)
            except Exception:
                pass
    if not unique:
        raise RuntimeError(
            "Не найдены TrueType-шрифты. Установите шрифт с поддержкой греческого алфавита "
            "(например, DejaVu Sans или Arial) и повторите запуск."
        )
    return unique

def render_symbol(symbol, font_path):
    canvas = Image.new("L", (SIZE, SIZE), 255)
    draw = ImageDraw.Draw(canvas)
    font_size = random.randint(29, 49)
    font = ImageFont.truetype(str(font_path), font_size)
    bbox = draw.textbbox((0, 0), symbol, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (SIZE - w) // 2 - bbox[0] + random.randint(-5, 5)
    y = (SIZE - h) // 2 - bbox[1] + random.randint(-5, 5)
    draw.text((x, y), symbol, font=font, fill=random.randint(0, 35))

    # Умеренные геометрические искажения, имитирующие различия написания.
    angle = random.uniform(-13, 13)
    canvas = canvas.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    if random.random() < 0.25:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 0.6)))
    return canvas

def main():
    random.seed(42)
    fonts = find_fonts()
    print(f"Найдено шрифтов: {len(fonts)}")
    for split, count in SPLITS.items():
        for class_index, symbol in enumerate(CLASSES):
            out = DATA / split / str(class_index)
            out.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                font_path = random.choice(fonts)
                image = render_symbol(symbol, font_path)
                image.save(out / f"{i:04d}.png")
        print(f"Создана выборка: {split}")
    print(f"Готово. Классы: {', '.join(CLASSES)}")
    print(f"Данные сохранены в: {DATA}")

if __name__ == "__main__":
    main()
