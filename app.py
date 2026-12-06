import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
import pickle


class PixelEditor:
    def __init__(self, model_path: str = "model_weights/model.pkl") -> None:
        self.root = tk.Tk()
        self.root.title("28x28 Pixel Editor")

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

        # Ползунок изменения толщины кисти
        brush_frame = tk.Frame(self.root)
        brush_frame.pack(fill=tk.X, padx=10, pady=2)

        tk.Label(brush_frame, text="Толщина кисти:").pack(side=tk.LEFT)
        self.brush_size = tk.IntVar(value=2)
        tk.Scale(
            brush_frame,
            from_=1,
            to=5,
            orient=tk.HORIZONTAL,
            variable=self.brush_size
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        self.result_label = tk.Label(self.root, text="Нарисуйте объект", font=("Arial", 13, "bold"))
        self.result_label.pack(pady=5)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Button(btn_frame, text="Clear", command=self.clear).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Predict", command=self.predict, bg="#d0f0c0").pack(side=tk.LEFT, expand=True)
        tk.Button(btn_frame, text="Print", command=self.print_pixels).pack(side=tk.RIGHT)

        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<Button-1>", self.draw)

    def draw(self, event: tk.Event) -> None:
        cx, cy = event.x // self.scale, event.y // self.scale
        size = self.brush_size.get()
        offset = size // 2

        for dy in range(size):
            for dx in range(size):
                x, y = cx + dx - offset, cy + dy - offset
                if 0 <= x < 28 and 0 <= y < 28 and self.pixels[y][x] == 0:
                    self.pixels[y][x] = 255
                    self.canvas.create_rectangle(
                        x * self.scale, y * self.scale,
                        (x + 1) * self.scale, (y + 1) * self.scale,
                        fill="black", outline=""
                    )

    def clear(self) -> None:
        self.pixels.fill(0)
        self.canvas.delete("all")
        self.result_label.config(text="Нарисуйте объект")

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
        else:
            self.result_label.config(text=f"Предсказание: {prediction}")


if __name__ == "__main__":
    app = PixelEditor()
    app.root.mainloop()
