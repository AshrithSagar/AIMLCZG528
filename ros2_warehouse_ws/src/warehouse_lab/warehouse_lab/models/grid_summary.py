"""
The scored grid, organised for showing it: by cell and by heading, and the top-k hypotheses. (W2)

A size x size grid with 3 headings gives size * size * 3 hypotheses (7x7 -> 147). Each one has an index
(i, j, k) relative to the estimate it was built around:

    i   steps east  (x),  -half .. +half
    j   steps north (y),  -half .. +half
    k   heading step,     -1, 0, +1  (turned -heading_step, not turned, turned +heading_step)

    GridSummary(hypotheses, grid).table()     every probability, one table per heading (for the terminal)
    GridSummary(hypotheses, grid).top(3)      the three most likely hypotheses
    GridSummary(hypotheses, grid).cells()     p(robot in this cell) = the cell's headings added up
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import Angle, Pose2D
from .localizer import GridCandidates, Hypothesis


@dataclass(frozen=True)
class RankedHypothesis:
    rank: int  # 1 = most likely
    hypothesis: Hypothesis
    offset: tuple[
        float, float, float
    ]  # dx (m), dy (m), dtheta (rad) from the estimate the grid was built around

    def describe(self) -> str:
        dx, dy, dth = self.offset
        return (
            f"#{self.rank} {100 * self.hypothesis.probability:4.1f}%  "
            f"dx {dx:+.2f} m, dy {dy:+.2f} m, heading {math.degrees(dth):+.0f} deg"
        )


@dataclass(frozen=True)
class GridSummary:
    hypotheses: list[
        Hypothesis
    ]  # as scored by BestPoseLocalizer.evaluate, in the order the grid made them
    grid: GridCandidates

    @property
    def centre(self) -> Pose2D:
        """The estimate the grid was built around (GridCandidates always puts it first)."""
        return self.hypotheses[0].pose

    def index(self, pose: Pose2D) -> tuple[int, int, int]:
        c, g = self.centre, self.grid
        return (
            round((pose.x - c.x) / g.spacing),
            round((pose.y - c.y) / g.spacing),
            round(Angle.wrap(pose.theta - c.theta) / g.heading_step),
        )

    def offset(self, pose: Pose2D) -> tuple[float, float, float]:
        c = self.centre
        return pose.x - c.x, pose.y - c.y, Angle.wrap(pose.theta - c.theta)

    def cells(self) -> dict[tuple[float, float], float]:
        """(x, y) of each cell -> p(robot in this cell), its headings added up."""
        cells: dict[tuple[float, float], float] = {}
        for h in self.hypotheses:
            key = (round(h.pose.x, 3), round(h.pose.y, 3))
            cells[key] = cells.get(key, 0.0) + h.probability
        return cells

    def top(self, k: int = 3) -> list[RankedHypothesis]:
        ranked = sorted(self.hypotheses, key=lambda h: -h.probability)[:k]
        return [
            RankedHypothesis(r, h, self.offset(h.pose))
            for r, h in enumerate(ranked, start=1)
        ]

    def table(self) -> str:
        """All the probabilities (%), one size x size table per heading. North is up, east is right."""
        half = self.grid.size // 2
        by_index = {self.index(h.pose): h.probability for h in self.hypotheses}
        steps = range(-half, half + 1)
        headings = (-1, 0, 1)
        width = 5 * len(steps)

        def value(i: int, j: int, k: int) -> str:
            p = 100 * by_index.get((i, j, k), 0.0)
            return f"{p:5.1f}" if p >= 0.05 else "    ."

        titles = [
            f"heading {math.degrees(k * self.grid.heading_step):+.0f} deg".center(width)
            for k in headings
        ]
        rows = [
            "   ".join("".join(value(i, j, k) for i in steps) for k in headings)
            for j in reversed(steps)
        ]
        n = len(self.hypotheses)
        header = (
            f"grid {self.grid.size}x{self.grid.size} x 3 headings = {n} hypotheses, p in %"
            f" (rows: north up, columns: east right, {self.grid.spacing:.2f} m apart)"
        )
        return "\n".join([header, "   ".join(titles), *rows])
