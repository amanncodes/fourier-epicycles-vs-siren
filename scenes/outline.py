"""Manim scene: epicycles alone drawing one outline."""
import os
import sys
from pathlib import Path

import numpy as np
from manim import (
    BLUE_C, DOWN, GREY_B, WHITE, YELLOW, Circle, Dot, Line, Scene, Text, ValueTracker,
    VMobject, linear,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import fourier  # noqa: E402
from src.contour import load_outline  # noqa: E402

SCALE, CIRCLES = 3.0, 80


def to_scene(xy):
    return np.column_stack([xy * SCALE, np.zeros(len(xy))])


class Outline(Scene):
    def construct(self):
        points = load_outline(os.environ["OUTLINE_SVG"], 1024)
        freqs, coeffs = fourier.decompose(points)
        t = np.arange(len(points)) / len(points)
        curve = fourier.reconstruct(freqs, coeffs, t, CIRCLES)
        freqs, coeffs = freqs[:CIRCLES], coeffs[:CIRCLES]

        path = VMobject()
        path.set_points_as_corners(to_scene(np.vstack([curve, curve[:1]])))
        radii = np.abs(coeffs) * SCALE
        rings = [Circle(radius=r, stroke_width=1, stroke_color=GREY_B, stroke_opacity=0.5)
                 for r in radii]
        arms = [Line(stroke_width=1.5, color=WHITE) for _ in radii]
        pen = Dot(radius=0.06, color=YELLOW)
        clock = ValueTracker(0)

        def place(_):
            z = coeffs * np.exp(2j * np.pi * freqs * clock.get_value())
            z = np.concatenate([[0], np.cumsum(z)])
            joints = to_scene(np.column_stack([z.real, z.imag]))
            for i, (ring, arm) in enumerate(zip(rings, arms)):
                ring.move_to(joints[i])
                # The constant term does not rotate, so it gets no ring.
                ring.set_stroke(opacity=0 if freqs[i] == 0 else 0.5)
                if radii[i] > 1e-6:
                    arm.put_start_and_end_on(joints[i], joints[i + 1])
            pen.move_to(joints[-1])

        trace = VMobject()

        def grow(mob):
            mob.pointwise_become_partial(path, 0, clock.get_value())
            mob.set_stroke(BLUE_C, 4)

        driver = VMobject()
        driver.add_updater(place)
        trace.add_updater(grow)
        place(None)
        self.add(driver, *rings, trace, *arms, pen, Text(f"{CIRCLES} circles", font_size=24).to_edge(DOWN))
        self.play(clock.animate.set_value(1), run_time=14, rate_func=linear)
        driver.clear_updaters()
        trace.clear_updaters()
        self.remove(*rings, *arms, pen)
        self.wait(2)
