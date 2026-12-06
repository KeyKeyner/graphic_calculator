import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

IMG_SIZE = 64
SYMBOLS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-", "."]
SAMPLES_PER_CLASS = 15  # По 15 вариантов начертания каждого символа


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf", "calibri.ttf", "tahoma.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_csv_dataset(output_path: str = "high_res_digits.csv") -> None:
    rng = np.random.default_rng(42)
    rows: list[list[int | str]] = []
    font = _load_font(size=46)

    for sym in SYMBOLS:
        for _ in range(SAMPLES_PER_CLASS):
            img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=0)
            draw = ImageDraw.Draw(img)

            bbox = draw.textbbox((0, 0), sym, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]

            # Небольшой случайный сдвиг и наклон для естественного вида рукописного ответа
            dx = int(rng.integers(-3, 4))
            dy = int(rng.integers(-3, 4))
            angle = float(rng.uniform(-6.0, 6.0))

            x = (IMG_SIZE - w) // 2 - bbox[0] + dx
            y = (IMG_SIZE - h) // 2 - bbox[1] + dy

            draw.text((x, y), sym, fill=255, font=font)
            img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0)

            pixels = np.array(img, dtype=np.uint8).flatten().tolist()
            rows.append([sym] + pixels)

    columns = ["label"] + [f"pixel_{i}" for i in range(IMG_SIZE * IMG_SIZE)]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(output_path, index=False)
    print(f"Датасет сохранён в '{output_path}': {df.shape[0]} строк, разрешение {IMG_SIZE}x{IMG_SIZE}.")


if __name__ == "__main__":
    generate_csv_dataset()