import tkinter as tk
from tkinter import ttk
import numpy as np
import pandas as pd
from PIL import Image, ImageTk


class SymbolWindowPair:
    """Пара окон для одного символа: предпросмотр 28x28 с вероятностями и окно 280x280."""

    def __init__(
        self,
        parent: tk.Tk,
        model: object | None,
        symbol_idx: int,
        hr_image: Image.Image,
        x_offset: int = 50,
    ) -> None:
        self.model = model
        self.scale = 8
        canvas_size = 28 * self.scale
        self.hr_size = 280

        # --- Окно 1: Предпросмотр 28x28 и вероятности ---
        self.preview_win = tk.Toplevel(parent)
        self.preview_win.title(f"Символ #{symbol_idx + 1} (28x28)")
        self.preview_win.geometry(f"+{x_offset}+420")

        self.canvas = tk.Canvas(self.preview_win, width=canvas_size, height=canvas_size, bg="white")
        self.canvas.pack()

        self.result_label = tk.Label(self.preview_win, text="...", font=("Arial", 12, "bold"))
        self.result_label.pack(pady=3)

        self.proba_bars: dict[object, tuple[ttk.Progressbar, tk.Label]] = {}
        if self.model is not None and hasattr(self.model, "classes_"):
            proba_frame = tk.LabelFrame(self.preview_win, text="Вероятности", padx=5, pady=3)
            proba_frame.pack(fill=tk.X, padx=5, pady=3)

            for cls in self.model.classes_:
                row = tk.Frame(proba_frame)
                row.pack(fill=tk.X, pady=1)

                tk.Label(row, text=f"{cls}:", width=5, anchor="w", font=("Arial", 8, "bold")).pack(side=tk.LEFT)
                bar = ttk.Progressbar(row, orient=tk.HORIZONTAL, mode="determinate", maximum=100)
                bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
                pct_label = tk.Label(row, text="0.0%", width=5, anchor="e", font=("Arial", 8))
                pct_label.pack(side=tk.RIGHT)

                self.proba_bars[cls] = (bar, pct_label)

        # --- Окно 2: Символ в высоком разрешении (280x280) ---
        self.hr_win = tk.Toplevel(parent)
        self.hr_win.title(f"Символ #{symbol_idx + 1} (280x280)")
        self.hr_win.geometry(f"+{x_offset}+80")

        self.hr_canvas = tk.Canvas(self.hr_win, width=self.hr_size, height=self.hr_size, bg="white")
        self.hr_canvas.pack()

        self.hr_image = hr_image
        self.pixels = np.zeros((28, 28), dtype=np.uint8)

        self._render_hr_canvas()
        self._update_preview()

    def _render_hr_canvas(self) -> None:
        """Отображает вырезанный символ в окне высокого разрешения (чёрным по белому)."""
        display_img = Image.fromarray(255 - np.array(self.hr_image, dtype=np.uint8))
        self.tk_hr_photo = ImageTk.PhotoImage(display_img)
        self.hr_canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_hr_photo)

    def _update_preview(self) -> None:
        """Масштабирует 280x280 в 28x28 и отрисовывает в окне предпросмотра."""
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

    def predict(self) -> str:
        """Выполняет предсказание для данного символа и обновляет шкалы вероятностей."""
        if self.model is None:
            return "?"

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

        return str(prediction)

    def destroy(self) -> None:
        """Закрывает оба окна символа."""
        if self.preview_win.winfo_exists():
            self.preview_win.destroy()
        if self.hr_win.winfo_exists():
            self.hr_win.destroy()
