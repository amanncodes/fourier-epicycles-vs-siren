"""Manim scene. Renders saved results only; no training happens here.

Uses Text rather than Tex, so LaTeX is not needed.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from manim import (
    BLUE_C, DOWN, GREY_B, GREY_D, LEFT, ORANGE, RIGHT, UP, WHITE, YELLOW, PI,
    Circle, Create, DashedLine, Dot, FadeIn, FadeOut, Line, Scene, Text,
    ValueTracker, VMobject, linear,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.fourier import reconstruct  # noqa: E402

SCALE = 2.0
LEFT_C = np.array([-3.5, 0.85, 0])
RIGHT_C = np.array([3.5, 0.85, 0])


def to_scene(points, centre):
    xy = np.asarray(points) * SCALE
    return np.column_stack([xy, np.zeros(len(xy))]) + centre


def path(points, centre, color, width=4, close=True):
    pts = to_scene(points, centre)
    if close:
        pts = np.vstack([pts, pts[:1]])
    mob = VMobject(stroke_color=color, stroke_width=width)
    mob.set_points_as_corners(pts)
    return mob


class Comparison(Scene):
    def construct(self):
        data = np.load(os.environ["RESULTS_NPZ"])
        self.data = data
        self.info = json.loads(str(data["summary"]))
        self.points = data["points"]
        self.freqs, self.coeffs = data["freqs"], data["coeffs"]
        self.t = np.arange(len(self.points)) / len(self.points)

        self.circle_count()
        self.side_by_side()

    def circle_count(self):
        """Detail appears as circles are added."""
        k_max = self.info["circles"]
        counts = sorted({c for c in (1, 2, 3, 5, 10, 20, 50) if c < k_max} | {k_max})
        title = Text("Adding Fourier circles", font_size=34).to_edge(UP)
        ghost = path(self.points, np.zeros(3), GREY_D, 3)
        self.play(FadeIn(title), Create(ghost), run_time=1)

        curve = label = None
        for k in counts:
            new_curve = path(reconstruct(self.freqs, self.coeffs, self.t, k), np.zeros(3), BLUE_C)
            new_label = Text(f"{k} circle{'s' if k > 1 else ''}", font_size=28).to_edge(DOWN)
            if curve is None:
                curve, label = new_curve, new_label
                self.play(Create(curve), FadeIn(label), run_time=0.8)
            else:
                self.remove(label)
                label = new_label
                self.add(label)
                self.play(curve.animate.become(new_curve), run_time=0.6)
            self.wait(0.4)
        self.play(*[FadeOut(m) for m in (title, ghost, curve, label)], run_time=0.6)

    def side_by_side(self):
        info, data = self.info, self.data
        k = info["circles"]
        steps = data["snapshot_steps"]
        snaps = data["snapshots"]
        errors = data["snapshot_rmse"]

        heads = [
            Text(f"Epicycles: {k} circles = {info['epicycle_values']} values",
                 font_size=26, color=BLUE_C).move_to([LEFT_C[0], 3.55, 0]),
            Text(f"SIREN: {info['siren_values']} values",
                 font_size=26, color=ORANGE).move_to([RIGHT_C[0], 3.55, 0]),
        ]
        ghosts = [path(self.points, c, GREY_D, 3) for c in (LEFT_C, RIGHT_C)]
        self.play(*[FadeIn(m) for m in heads + ghosts], run_time=0.8)

        # Epicycle arm: term i is a circle centred on the sum of the terms before it.
        freqs, coeffs = self.freqs[:k], self.coeffs[:k]
        radii = np.abs(coeffs) * SCALE
        # The constant term is just the centre, so it gets no visible circle.
        moving = [i for i in range(k) if freqs[i] != 0 and radii[i] > 1e-3]
        rings = {i: Circle(radius=radii[i], stroke_width=1, stroke_color=GREY_B,
                           stroke_opacity=0.6) for i in moving}
        arms = {i: Line(stroke_width=1.5, color=WHITE) for i in moving}

        clock = ValueTracker(0)

        def joints(t):
            steps_ = coeffs * np.exp(2j * np.pi * freqs * t)
            z = np.concatenate([[0], np.cumsum(steps_)])
            return to_scene(np.column_stack([z.real, z.imag]), LEFT_C)

        def place_arm():
            j = joints(clock.get_value())
            for i in moving:
                rings[i].move_to(j[i])
                if np.linalg.norm(j[i + 1] - j[i]) > 1e-6:
                    arms[i].put_start_and_end_on(j[i], j[i + 1])

        place_arm()
        pen = Dot(joints(0)[-1], radius=0.05, color=YELLOW)
        pen.add_updater(lambda m: m.move_to(joints(clock.get_value())[-1]))
        drawn = path(reconstruct(self.freqs, self.coeffs, self.t, k), LEFT_C, BLUE_C)
        trace = VMobject()

        def grow(m):
            a = clock.get_value()
            if a > 0:
                m.pointwise_become_partial(drawn, 0, a)
                m.set_stroke(BLUE_C, 4)

        trace.add_updater(grow)

        # SIREN curve follows the saved training snapshots.
        def snap_index():
            return min(int(clock.get_value() * len(snaps)), len(snaps) - 1)

        net = path(snaps[0], RIGHT_C, ORANGE)
        net.add_updater(lambda m: m.become(path(snaps[snap_index()], RIGHT_C, ORANGE)))

        # Error curve, log scale.
        x0, x1, y0, y1 = -5.0, 5.0, -3.45, -1.75
        epi = info["epicycle_rmse"]
        floor = max(min(errors.min(), epi) / 5, 1e-6)
        lo, hi = np.log10(floor), np.log10(max(errors.max(), epi) * 1.2)

        def plot_xy(step, err):
            x = x0 + (x1 - x0) * step / steps[-1]
            y = y0 + (y1 - y0) * (np.log10(max(err, floor)) - lo) / (hi - lo)
            return np.array([x, y, 0])

        axes = [Line([x0, y0, 0], [x1, y0, 0], stroke_width=2),
                Line([x0, y0, 0], [x0, y1, 0], stroke_width=2)]
        labels = [
            Text("RMSE (log scale)", font_size=16).rotate(PI / 2).next_to([x0, (y0 + y1) / 2, 0], LEFT, buff=0.15),
            Text(f"training steps (0 to {steps[-1]})", font_size=18).move_to([0, y0 - 0.28, 0]),
        ]
        target = DashedLine(plot_xy(0, epi), plot_xy(steps[-1], epi), color=BLUE_C)
        target_label = Text(f"epicycles {epi:.4f}", font_size=18, color=BLUE_C)
        target_label.next_to(target.get_end(), DOWN, buff=0.08).shift(LEFT * 0.8)
        xy = np.array([plot_xy(s, e) for s, e in zip(steps, errors)])

        def error_path():
            i = snap_index()
            mob = VMobject(stroke_color=ORANGE, stroke_width=3)
            mob.set_points_as_corners(xy[: max(i, 1) + 1])
            return mob

        err_curve = error_path()
        err_curve.add_updater(lambda m: m.become(error_path()))

        def readout_text():
            i = snap_index()
            return Text(f"step {steps[i]}   RMSE {errors[i]:.4f}", font_size=22,
                        color=ORANGE).move_to([RIGHT_C[0], -1.45, 0])

        readout = readout_text()
        readout.add_updater(lambda m: m.become(readout_text()))

        self.play(*[FadeIn(m) for m in axes + labels + [target, target_label]], run_time=0.6)

        arm_group = [*rings.values(), *arms.values()]
        # One invisible driver updates the whole arm once per frame.
        driver = VMobject()
        driver.add_updater(lambda m: place_arm())
        self.add(driver, *arm_group, trace, pen, net, err_curve, readout)
        self.play(clock.animate.set_value(1), run_time=14, rate_func=linear)

        for m in (driver, trace, pen, net, err_curve, readout):
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in arm_group + [pen]], run_time=0.6)

        final = errors[-1]
        if np.isclose(epi, final, rtol=0.05):
            verdict = "About equal at this size"
        else:
            winner = "Epicycles" if epi < final else "SIREN"
            ratio = max(epi, final) / max(min(epi, final), 1e-12)
            verdict = f"{winner}: {ratio:.1f}x lower RMSE here"
        note = Text(verdict, font_size=26, color=YELLOW).move_to([LEFT_C[0], -1.45, 0])
        self.play(FadeIn(note))
        self.wait(2.5)
