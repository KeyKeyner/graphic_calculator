import tkinter as tk
from tkinter import messagebox, ttk
import numpy as np
import pandas as pd
import pickle
from PIL import Image, ImageDraw


class PixelEditor:
    def __init__(self, model_path: str = "model_weights/model.pkl") -> None:
        # --- Главное окно (предпросмотр 28x28 и предсказание) ---
        self.root = tk.Tk()
        self.root.title("28x28 Предпросмотр и Предсказание")

        try:
            with open(model_path, "rb") as file:
                self.model = pickle.load(file)
        except Exception as e:
            messagebox.showerror("Ошибка загрузки", f"Не удалось загрузить модель:\n{e}")
            self.model = None

        self.pixels = np.zeros((28, 28), dtype=np.uint8)
        self.scale = 10
        canvas_size = 28 * self.scale

        self.canvas = tk.Canvas(self.root, width=canvas_size, height=canvas_size, bg="white")
        self.canvas.pack()

        self.result_label = tk.Label(self.root, text="Нарисуйте во втором окне", font=("Arial", 13, "bold"))
        self.result_label.pack(pady=5)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Button(btn_frame, text="Clear", command=self.clear).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Predict", command=self.predict, bg="#d0f0c0").pack(side=tk.LEFT, expand=True)
        tk.Button(btn_frame, text="Print", command=self.print_pixels).pack(side=tk.RIGHT)

        # --- Панель прогресс-баров с вероятностями ---
        self.proba_bars: dict[object, tuple[ttk.Progressbar, tk.Label]] = {}
        if self.model is not None and hasattr(self.model, "classes_"):
            proba_frame = tk.LabelFrame(self.root, text="Вероятности классов", padx=8, pady=5)
            proba_frame.pack(fill=tk.X, padx=10, pady=5)

            for cls in self.model.classes_:
                row = tk.Frame(proba_frame)
                row.pack(fill=tk.X, pady=1)

                tk.Label(row, text=f"{cls}:", width=6, anchor="w", font=("Arial", 9, "bold")).pack(side=tk.LEFT)

                bar = ttk.Progressbar(row, orient=tk.HORIZONTAL, mode="determinate", maximum=100)
                bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

                pct_label = tk.Label(row, text="0.0%", width=6, anchor="e", font=("Arial", 9))
                pct_label.pack(side=tk.RIGHT)

                self.proba_bars[cls] = (bar, pct_label)

        # --- Второе окно (рисование в высоком разрешении 280x280) ---
        self.hr_size = 280
        self.hr_window = tk.Toplevel(self.root)
        self.hr_window.title("Окно рисования (280x280)")
        self.hr_window.geometry(f"+{canvas_size + 50}+50")

        self.hr_canvas = tk.Canvas(self.hr_window, width=self.hr_size, height=self.hr_size, bg="white", cursor="cross")
        self.hr_canvas.pack()

        self.hr_image = Image.new("L", (self.hr_size, self.hr_size), color=0)
        self.hr_draw = ImageDraw.Draw(self.hr_image)

        brush_frame = tk.Frame(self.hr_window)
        brush_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(brush_frame, text="Толщина кисти:").pack(side=tk.LEFT)
        self.brush_size = tk.IntVar(value=20)
        tk.Scale(
            brush_frame,
            from_=5,
            to=40,
            orient=tk.HORIZONTAL,
            variable=self.brush_size
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        tk.Button(self.hr_window, text="Очистить холст", command=self.clear).pack(pady=5)

        self.last_x: int | None = None
        self.last_y: int | None = None

        self.hr_canvas.bind("<Button-1>", self.start_draw)
        self.hr_canvas.bind("<B1-Motion>", self.draw)
        self.hr_canvas.bind("<ButtonRelease-1>", self.reset_pos)

    def start_draw(self, event: tk.Event) -> None:
        self.last_x, self.last_y = event.x, event.y
        self.draw(event)

    def reset_pos(self, _event: tk.Event) -> None:
        self.last_x, self.last_y = None, None

    def draw(self, event: tk.Event) -> None:
        x, y = event.x, event.y
        r = self.brush_size.get() // 2

        if self.last_x is not None and self.last_y is not None:
            self.hr_canvas.create_line(
                self.last_x, self.last_y, x, y,
                width=self.brush_size.get(), fill="black",
                capstyle=tk.ROUND, smooth=True
            )
            self.hr_draw.line(
                [self.last_x, self.last_y, x, y],
                fill=255, width=self.brush_size.get()
            )
            self.hr_draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

        self.last_x, self.last_y = x, y
        self.update_preview()

    def update_preview(self) -> None:
        """Масштабирует 280x280 в 28x28 и обновляет главное окно."""
        small_img = self.hr_image.resize((28, 28), Image.Resampling.LANCZOS)
        self.pixels = np.array(small_img, dtype=np.uint8)

        self.canvas.delete("all")
        for y in range(28):
            for x in range(28):
                val = self.pixels[y][x]
                if val > 0:
                    shade = 255 - val
                    color = f"#{shade:02x}{shade:02x}{shade:02x}"
                    self.canvas.create_rectangle(
                        x * self.scale, y * self.scale,
                        (x + 1) * self.scale, (y + 1) * self.scale,
                        fill=color, outline=""
                    )

    def clear(self) -> None:
        self.pixels.fill(0)
        self.canvas.delete("all")
        self.hr_canvas.delete("all")
        self.hr_image = Image.new("L", (self.hr_size, self.hr_size), color=0)
        self.hr_draw = ImageDraw.Draw(self.hr_image)
        self.result_label.config(text="Нарисуйте во втором окне")

        for bar, pct_label in self.proba_bars.values():
            bar["value"] = 0
            pct_label.config(text="0.0%")

    def print_pixels(self) -> None:
        for row in self.pixels:
            print(" ".join(f"{val:3d}" for val in row))

    def predict(self) -> None:
        if self.model is None:
            messagebox.showwarning("Внимание", "Модель не загружена!")
            return

        flat_pixels = self.pixels.reshape(1, -1)
        if hasattr(self.model, "feature_names_in_"):
            input_data = pd.DataFrame(flat_pixels, columns=self.model.feature_names_in_)
        else:
            input_data = flat_pixels

        prediction = self.model.predict(input_data)[0]

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(input_data)[0]
            confidence = np.max(proba) * 100
            self.result_label.config(text=f"Предсказание: {prediction} ({confidence:.1f}%)")

            for cls, prob in zip(self.model.classes_, proba):
                if cls in self.proba_bars:
                    pct = prob * 100
                    bar, pct_label = self.proba_bars[cls]
                    bar["value"] = pct
                    pct_label.config(text=f"{pct:.1f}%")
        else:
            self.result_label.config(text=f"Предсказание: {prediction}")


if __name__ == "__main__":
    app = PixelEditor()
    app.root.mainloop()
