"""Cutting tools mounted on a robot's end effector."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CuttingTool:
    """A cutting volume around the tool tip.

    kind="clipper": comb-guard clipper. Hair rooted within ``cut_radius`` of
    the point under the tip is cut to the tip's height above the skin
    (see ``Hair.cut_with_guard``). The tip may ride close to the skin.
    kind="scissors": free-air blade. Cuts strands wherever they pass within
    ``cut_radius`` of the swept tip, only on steps with ``cutting=True``
    (see ``Hair.cut_with_capsule``). Must keep ``skin_clearance`` from skin.
    """
    kind: str = "clipper"
    cut_radius: float = 0.010       # m, half the blade width
    skin_clearance: float = 0.002   # m, min allowed distance from tip (clipper) / blade volume (scissors) to skin

    def clearance(self, tip_distance_to_skin: float) -> float:
        return tip_distance_to_skin - (self.cut_radius if self.kind == "scissors" else 0.0)


CLIPPER = CuttingTool("clipper", 0.010, 0.002)
SCISSORS = CuttingTool("scissors", 0.006, 0.005)
