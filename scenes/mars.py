"""Manim scene: epicycles drawing the path of Mars as seen from Earth."""
import sys
from pathlib import Path

import numpy as np
from manim import (
    BLUE_C, DOWN, GREY_B, GREY_D, LEFT, RED_C, RIGHT, UL, UP, UR, WHITE, YELLOW,
    Circle, Create, Dot, FadeIn, FadeOut, Line, Scene, Text, ValueTracker, VMobject,
    linear,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import fourier, mars, metrics  # noqa: E402

SCALE = 1.3


def to_scene(xy):
    return np.column_stack([xy * SCALE, np.zeros(len(xy))])


def polyline(xy, color, width, opacity=1.0):
    mob = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    mob.set_points_as_corners(to_scene(xy))
    return mob


class Mars(Scene):
    def construct(self):
        jd, points = mars.load()
        freqs, coeffs = mars.fit(points)
        t = np.arange(len(points)) / len(points)
        span = (mars.year_of(jd[-1]) - mars.year_of(jd[0]))

        title = Text("Mars,\nas seen from Earth", font_size=24).to_corner(UL)
        earth = Dot([0, 0, 0], radius=0.08, color=BLUE_C)
        earth_label = Text("Earth", font_size=18, color=BLUE_C).next_to(earth, DOWN, buff=0.08)
        self.play(FadeIn(title), FadeIn(earth), FadeIn(earth_label))

        # Part 1: the real path over the first six years, loops and all.
        first = int(len(t) * 6 / span)
        real = polyline(points[:first], RED_C, 4)
        note = Text("Sometimes it loops backwards", font_size=24).to_edge(DOWN)
        self.play(Create(real), run_time=6, rate_func=linear)
        self.play(FadeIn(note))
        self.wait(1.5)
        self.play(FadeOut(note), real.animate.set_stroke(opacity=0.25))

        # Part 2: two circles over those six years. Part 3: more circles, all years.
        self.draw(freqs, coeffs, points, jd, k=2, until=first / len(t), seconds=8)
        self.play(FadeOut(real))
        full = polyline(points, GREY_D, 1.5)
        self.play(FadeIn(full))
        for k, seconds in ((2, 7), (8, 7), (40, 9)):
            self.draw(freqs, coeffs, points, jd, k=k, until=1.0, seconds=seconds, keep=k == 40)
        self.wait(2)

    def draw(self, freqs, coeffs, points, jd, k, until, seconds, keep=False):
        t = np.arange(len(points)) / len(points)
        curve = fourier.reconstruct(freqs, coeffs, t, k)
        error = metrics.rmse(points, curve)
        n = max(2, int(len(t) * until))
        path = polyline(curve[:n], YELLOW, 2 if until == 1 else 4)
        label = Text(f"{k} circles\ntypical error {error:.3f} AU", font_size=20,
                     color=YELLOW).to_corner(UR)
        clock = ValueTracker(0)

        radii = np.abs(coeffs[:k]) * SCALE
        rings = [Circle(radius=r, stroke_width=1, stroke_color=GREY_B, stroke_opacity=0.5)
                 for r in radii]
        arms = [Line(stroke_width=2, color=WHITE) for _ in radii]
        pen = Dot(radius=0.07, color=RED_C)

        def index():
            return min(int(clock.get_value() * (n - 1)), n - 1)

        def place(_):
            steps = coeffs[:k] * np.exp(2j * np.pi * freqs[:k] * t[index()])
            z = np.concatenate([[0], np.cumsum(steps)])
            joints = to_scene(np.column_stack([z.real, z.imag]))
            for i in range(k):
                rings[i].move_to(joints[i])
                if radii[i] > 1e-6:
                    arms[i].put_start_and_end_on(joints[i], joints[i + 1])
            pen.move_to(joints[-1])

        trace = VMobject()

        def grow(mob):
            mob.pointwise_become_partial(path, 0, clock.get_value())
            mob.set_stroke(YELLOW, path.get_stroke_width())

        def date():
            return Text(f"{mars.year_of(jd[index()]):.0f}", font_size=30).to_corner(UR).shift(DOWN * 0.9)

        year = date()
        year.add_updater(lambda m: m.become(date()))
        driver = VMobject()
        driver.add_updater(place)
        trace.add_updater(grow)
        place(None)
        parts = [driver, *rings, trace, *arms, pen, label, year]
        self.add(*parts)
        self.play(clock.animate.set_value(1), run_time=seconds, rate_func=linear)
        for m in (driver, trace, year):
            m.clear_updaters()
        self.wait(0.5)
        gone = [*rings, *arms, pen] if keep else [m for m in parts if m is not driver]
        self.play(*[FadeOut(m) for m in gone], run_time=0.6)
        self.remove(driver)
