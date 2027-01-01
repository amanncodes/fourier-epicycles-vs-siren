"""Draw a shape and watch both methods reproduce it.

    python -m app.draw
"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import torch

from app import sketch

SIZE = 380
ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GREY = "#1f77b4", "#e8710a", "#cccccc"


def to_screen(points):
    xy = points * [SIZE * 0.4, -SIZE * 0.4] + SIZE / 2
    return xy.ravel().tolist()


class App:
    def __init__(self, root):
        root.title("Fourier epicycles vs SIREN")
        root.resizable(False, False)
        self.root = root
        self.stroke, self.shape, self.net = [], None, None
        self.t = 0.0

        self.titles, self.canvases = [], []
        for col, text in enumerate(("1. Draw here", "2. Epicycles", "3. SIREN")):
            label = tk.Label(root, text=text, font=("Segoe UI", 12, "bold"))
            label.grid(row=0, column=col)
            canvas = tk.Canvas(root, width=SIZE, height=SIZE, bg="white", highlightthickness=1)
            canvas.grid(row=1, column=col, padx=4)
            self.titles.append(label)
            self.canvases.append(canvas)
        self.pad, self.left, self.right = self.canvases

        bar = tk.Frame(root)
        bar.grid(row=2, column=0, columnspan=3, pady=8)
        self.circles = tk.Scale(bar, from_=1, to=100, orient="horizontal", length=300,
                                label="Circles", command=lambda _: self.show_epicycles())
        self.circles.set(sketch.BUDGET // 3)
        self.circles.pack(side="left", padx=10)
        tk.Button(bar, text="Clear", command=self.clear).pack(side="left", padx=5)
        tk.Button(bar, text="Save shape as SVG", command=self.save).pack(side="left", padx=5)

        self.status = tk.Label(root, text="Drag in the first box to draw one closed shape.")
        self.status.grid(row=3, column=0, columnspan=3, pady=(0, 8))

        self.pad.bind("<ButtonPress-1>", self.start)
        self.pad.bind("<B1-Motion>", self.move)
        self.pad.bind("<ButtonRelease-1>", self.finish)
        self.tick()

    def clear(self):
        self.stroke, self.shape, self.net = [], None, None
        for canvas in self.canvases:
            canvas.delete("all")
        self.titles[1]["text"], self.titles[2]["text"] = "2. Epicycles", "3. SIREN"
        self.status["text"] = "Drag in the first box to draw one closed shape."

    def start(self, event):
        self.clear()
        self.stroke = [(event.x, event.y)]

    def move(self, event):
        if self.stroke:
            self.pad.create_line(*self.stroke[-1], event.x, event.y, width=2)
            self.stroke.append((event.x, event.y))

    def finish(self, _event):
        try:
            points = sketch.prepare(self.stroke)
        except ValueError as error:
            self.status["text"] = str(error)
            return
        self.pad.create_line(*self.stroke[-1], *self.stroke[0], dash=(4, 4))
        self.shape = sketch.Epicycles(points)
        self.net = sketch.LiveSiren(points)
        for canvas in (self.left, self.right):
            canvas.create_line(*to_screen(points), *to_screen(points[:1]), fill=GREY, width=5)
        self.status["text"] = "Dashed line: how your shape was closed."
        self.show_epicycles()

    def show_epicycles(self):
        if not self.shape:
            return
        k = self.circles.get()
        curve = self.shape.curve(k)
        self.left.delete("fit")
        self.left.create_line(*to_screen(curve), *to_screen(curve[:1]),
                              fill=BLUE, width=2, tags="fit")
        self.titles[1]["text"] = f"2. Epicycles: {3 * k} values, error {self.shape.error(k):.4f}"

    def tick(self):
        """One animation frame: move the pen and train the network a little."""
        if self.shape:
            self.draw_arm()
            if self.net.done < self.net.total:
                self.net.step(30)
                curve = self.net.curve()
                self.right.delete("fit")
                self.right.create_line(*to_screen(curve), *to_screen(curve[:1]),
                                       fill=ORANGE, width=2, tags="fit")
                self.titles[2]["text"] = (f"3. SIREN: {sketch.BUDGET} values, "
                                          f"error {self.net.error():.4f} (step {self.net.done})")
        self.root.after(30, self.tick)

    def draw_arm(self):
        self.t = (self.t + 1 / 300) % 1
        joints = self.shape.joints(self.t, self.circles.get())
        xy = to_screen(joints)
        self.left.delete("arm")
        for i in range(len(joints) - 1):
            cx, cy, nx, ny = xy[2 * i: 2 * i + 4]
            r = ((nx - cx) ** 2 + (ny - cy) ** 2) ** 0.5
            if self.shape.freqs[i] != 0 and r > 1:
                self.left.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#999999", tags="arm")
            self.left.create_line(cx, cy, nx, ny, fill="#555555", tags="arm")
        x, y = xy[-2:]
        self.left.create_oval(x - 4, y - 4, x + 4, y + 4, fill="red", outline="", tags="arm")

    def save(self):
        if not self.shape:
            self.status["text"] = "Draw a shape first."
            return
        path = filedialog.asksaveasfilename(
            initialdir=ROOT / "shapes", initialfile="my_shape.svg",
            defaultextension=".svg", filetypes=[("SVG", "*.svg")])
        if path:
            Path(path).write_text(sketch.to_svg(self.shape.points))
            self.status["text"] = f"Saved to {path}. Run run.py on it to make a video."


def main():
    torch.set_num_threads(1)
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
