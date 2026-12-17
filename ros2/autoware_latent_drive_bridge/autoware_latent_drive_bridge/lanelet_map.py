"""Lanelet centerlines from a lanelet2 OSM file in Autoware's local projection.

Autoware loads maps whose map_projector_info.yaml says `projector_type: Local` from the nodes'
local_x / local_y tags, so the map frame is those coordinates. This reads the same tags, which
keeps the route points in Autoware's map frame without a projector. The centerline is the mean of
the two bounds (the right one turned round when it is stored against the left one, as Lanelet2 does)
resampled to the same number of points by arc length (as Autoware's fine
centerline does); a lanelet's own `centerline` way, when the map has one, is used instead.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Dict, Iterable

import numpy as np


def _resample_by_ratio(line: np.ndarray, n: int) -> np.ndarray:
    seg = np.hypot(*np.diff(line, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0.0:
        return np.repeat(line[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])], axis=1)


def _runs_opposite(left: np.ndarray, right: np.ndarray) -> bool:
    """Whether the right bound runs against the left one: its ends are nearer the left bound's opposite ends."""
    same = np.hypot(*(left[0] - right[0])) + np.hypot(*(left[-1] - right[-1]))
    crossed = np.hypot(*(left[0] - right[-1])) + np.hypot(*(left[-1] - right[0]))
    return bool(crossed < same)


class LaneletCenterlines:
    """Centerlines (map frame, [N, 2]) of the lanelets of one OSM file, by lanelet id."""

    def __init__(self, osm_path: str, resolution_m: float = 1.0) -> None:
        root = ET.parse(osm_path).getroot()
        nodes: Dict[int, tuple] = {}
        for node in root.iter("node"):
            tags = {t.get("k"): t.get("v") for t in node.iter("tag")}
            if "local_x" not in tags or "local_y" not in tags:
                raise ValueError(f"{osm_path}: node {node.get('id')} has no local_x/local_y; "
                                 "only maps with projector_type Local are supported")
            nodes[int(node.get("id"))] = (float(tags["local_x"]), float(tags["local_y"]))
        ways: Dict[int, np.ndarray] = {}
        for way in root.iter("way"):
            refs = [int(nd.get("ref")) for nd in way.iter("nd")]
            ways[int(way.get("id"))] = np.array([nodes[r] for r in refs], np.float64)
        self._lines: Dict[int, np.ndarray] = {}
        for rel in root.iter("relation"):
            tags = {t.get("k"): t.get("v") for t in rel.iter("tag")}
            if tags.get("type") != "lanelet":
                continue
            members = {m.get("role"): int(m.get("ref")) for m in rel.iter("member") if m.get("type") == "way"}
            if "centerline" in members and members["centerline"] in ways:
                self._lines[int(rel.get("id"))] = ways[members["centerline"]]
                continue
            if "left" not in members or "right" not in members:
                continue
            left, right = ways[members["left"]], ways[members["right"]]
            if _runs_opposite(left, right):  # a bound may be stored either way; follow the left one
                right = right[::-1]
            length = max(np.hypot(*np.diff(left, axis=0).T).sum(), np.hypot(*np.diff(right, axis=0).T).sum())
            n = max(int(math.ceil(length / resolution_m)) + 1, 2)
            self._lines[int(rel.get("id"))] = 0.5 * (_resample_by_ratio(left, n) + _resample_by_ratio(right, n))

    def __contains__(self, lanelet_id: int) -> bool:
        return lanelet_id in self._lines

    def __len__(self) -> int:
        return len(self._lines)

    def centerline(self, lanelet_id: int) -> np.ndarray:
        return self._lines[lanelet_id]

    def route_polyline(self, lanelet_ids: Iterable[int]) -> np.ndarray:
        """The centerlines of the route's preferred lanelets, end to end."""
        parts = [self._lines[i] for i in lanelet_ids if i in self._lines]
        if not parts:
            return np.zeros((0, 2))
        return np.concatenate(parts, axis=0)
