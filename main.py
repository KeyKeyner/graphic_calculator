import ast
import operator
import tkinter as tk
from tkinter import messagebox
import numpy as np
import pickle
from PIL import Image, ImageDraw
from symbol_window import SymbolWindowPair


# Словарь преобразования текстовых меток классов в математические символы
TOKEN_MAP: dict[str, str] = {
    "plus": "+",
    "add": "+",
    "minus": "-",
    "sub": "-",
    "mul": "*",
    "times": "*",
    "div": "/",
    "dec": ".",
    "dot": ".",
    "point": ".",
    "lparen": "(",
    "rparen": ")",
    "eq": "=",
}

# Разрешённые математические операторы для безопасного вычисления
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_math(expr: str) -> float | int:
    """Безопасно вычисляет арифметическое выражение без использования eval()."""
    def _eval_node(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            return SAFE_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
            return SAFE_OPERATORS[type(node.op)](_eval_node(node.operand))
        raise ValueError("Неподдерживаемая операция в выражении")

    parsed = ast.parse(expr, mode="eval")
    return _eval_node(parsed)


class MultiSymbolApp:
    """Главное широкое окно для ввода строки символов, её сегментации и вычисления выражения."""

    def __init__(self, model_path: str = "model_weights/model.pkl") -> None:
        self.root = tk.Tk()
        self.root.title("Ввод и вычисление выражения")
        self.root.geometry("+50+20")

        try:
            with open(model_path, "rb") as file:
                self.model = pickle.load(file)
        except Exception as e:
            messagebox.showerror("Ошибка загрузки", f"Не удалось загрузить модель:\n{e}")
            self.model = None

        self.canvas_w = 900
        self.canvas_h = 240

        self.canvas = tk.Canvas(self.root, width=self.canvas_w, height=self.canvas_h, bg="white", cursor="cross")
        self.canvas.pack(padx=10, pady=10)

        self.image = Image.new("L", (self.canvas_w, self.canvas_h), color=0)
        self.draw_ctx = ImageDraw.Draw(self.image)

        ctrl_frame = tk.Frame(self.root)
        ctrl_frame.pack(fill=tk.X, padx=10, pady=5)

        self.tool_var = tk.StringVar(value="brush")
        tk.Radiobutton(
            ctrl_frame, text="Brush", variable=self.tool_var, value="brush", indicatoron=False, width=8
        ).pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(
            ctrl_frame, text="Rubber", variable=self.tool_var, value="rubber", indicatoron=False, width=8
        ).pack(side=tk.LEFT, padx=(2, 12))

        tk.Label(ctrl_frame, text="Размер:").pack(side=tk.LEFT)
        self.brush_size = tk.IntVar(value=16)
        tk.Scale(ctrl_frame, from_=6, to=40, orient=tk.HORIZONTAL, variable=self.brush_size).pack(
            side=tk.LEFT, padx=8
        )

        tk.Button(ctrl_frame, text="Clear", command=self.clear, width=10).pack(side=tk.LEFT, padx=8)
        tk.Button(
            ctrl_frame, text="Predict", command=self.segment_and_predict,
            bg="#d0f0c0", font=("Arial", 11, "bold"), width=16
        ).pack(side=tk.RIGHT, padx=8)

        self.total_result_label = tk.Label(
            self.root, text="Нарисуйте выражение с пробелами и нажмите Predict",
            font=("Arial", 15, "bold"), fg="#1a472a"
        )
        self.total_result_label.pack(pady=8)

        self.symbol_windows: list[SymbolWindowPair] = []
        self.last_x: int | None = None
        self.last_y: int | None = None

        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.reset_pos)

        self.canvas.bind("<Button-3>", self.start_erase)
        self.canvas.bind("<B3-Motion>", self.erase)
        self.canvas.bind("<ButtonRelease-3>", self.reset_pos)

    def start_draw(self, event: tk.Event) -> None:
        self.last_x, self.last_y = event.x, event.y
        self.draw(event)

    def start_erase(self, event: tk.Event) -> None:
        self.last_x, self.last_y = event.x, event.y
        self.erase(event)

    def reset_pos(self, _event: tk.Event) -> None:
        self.last_x, self.last_y = None, None

    def _apply_stroke(self, x: int, y: int, is_eraser: bool) -> None:
        size = self.brush_size.get()
        r = size // 2
        tk_color = "white" if is_eraser else "black"
        pil_color = 0 if is_eraser else 255

        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(
                self.last_x, self.last_y, x, y,
                width=size, fill=tk_color,
                capstyle=tk.ROUND, smooth=True
            )
            self.draw_ctx.line([self.last_x, self.last_y, x, y], fill=pil_color, width=size)
            self.draw_ctx.ellipse([x - r, y - r, x + r, y + r], fill=pil_color)

        self.last_x, self.last_y = x, y

    def draw(self, event: tk.Event) -> None:
        is_eraser = self.tool_var.get() == "rubber"
        self._apply_stroke(event.x, event.y, is_eraser=is_eraser)

    def erase(self, event: tk.Event) -> None:
        self._apply_stroke(event.x, event.y, is_eraser=True)

    def clear(self) -> None:
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_w, self.canvas_h), color=0)
        self.draw_ctx = ImageDraw.Draw(self.image)
        self.total_result_label.config(text="Нарисуйте выражение с пробелами и нажмите Predict")

        for win_pair in self.symbol_windows:
            win_pair.destroy()
        self.symbol_windows.clear()

    def _split_symbols_by_width(self) -> list[Image.Image]:
        """Разделяет строку по вертикальным пустым промежуткам (по ширине) и центрирует каждый символ в 280x280."""
        arr = np.array(self.image, dtype=np.uint8)
        col_sums = arr.sum(axis=0)

        segments: list[tuple[int, int]] = []
        in_char = False
        start_x = 0

        for x, val in enumerate(col_sums):
            if val > 0 and not in_char:
                in_char = True
                start_x = x
            elif val == 0 and in_char:
                in_char = False
                if x - start_x >= 4:
                    segments.append((start_x, x))

        if in_char and self.canvas_w - start_x >= 4:
            segments.append((start_x, self.canvas_w))

        symbol_images: list[Image.Image] = []
        for x1, x2 in segments:
            sub_arr = arr[:, x1:x2]
            row_indices = np.where(sub_arr.sum(axis=1) > 0)[0]
            if len(row_indices) == 0:
                continue

            y1, y2 = int(row_indices[0]), int(row_indices[-1]) + 1
            cropped = self.image.crop((x1, y1, x2, y2))

            target_inner = 200
            w, h = cropped.size
            scale = target_inner / max(w, h)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

            square_280 = Image.new("L", (280, 280), color=0)
            paste_x = (280 - new_w) // 2
            paste_y = (280 - new_h) // 2
            square_280.paste(resized, (paste_x, paste_y))

            symbol_images.append(square_280)

        return symbol_images

    def _format_and_calculate(self, raw_tokens: list[str]) -> str:
        """Преобразует метки классов в выражение и вычисляет его значение."""
        mapped = [TOKEN_MAP.get(tok.lower(), tok) for tok in raw_tokens]
        expr = "".join(mapped).rstrip("=")

        try:
            value = safe_eval_math(expr)
            # Убираем лишний .0 у целых результатов деления, если нужно, или округляем дробь
            if isinstance(value, float):
                value_str = f"{value:.6g}"
            else:
                value_str = str(value)
            return f"Выражение: {expr} = {value_str}"
        except ZeroDivisionError:
            return f"Выражение: {expr} | Ошибка: деление на ноль"
        except Exception:
            return f"Распознано: {expr} (не удалось вычислить)"

    def segment_and_predict(self) -> None:
        if self.model is None:
            messagebox.showwarning("Внимание", "Модель не загружена!")
            return

        for win_pair in self.symbol_windows:
            win_pair.destroy()
        self.symbol_windows.clear()

        symbols = self._split_symbols_by_width()
        if not symbols:
            self.total_result_label.config(text="Символы не найдены — нарисуйте что-нибудь")
            return

        predictions: list[str] = []
        for idx, sym_img in enumerate(symbols):
            offset_x = 50 + idx * 300
            win_pair = SymbolWindowPair(
                parent=self.root,
                model=self.model,
                symbol_idx=idx,
                hr_image=sym_img,
                x_offset=offset_x,
            )
            pred = win_pair.predict()
            predictions.append(pred)
            self.symbol_windows.append(win_pair)

        result_text = self._format_and_calculate(predictions)
        self.total_result_label.config(text=result_text)


if __name__ == "__main__":
    app = MultiSymbolApp()
    app.root.mainloop()
