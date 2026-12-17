"""LatentDrive's plan (base_link waypoints) as a map-frame trajectory with velocities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PLAN_DT_S = 0.1  # the one-camera models plan 40 waypoints 0.1 s apart


@dataclass
class MapTrajectory:
    t: np.ndarray        # [N] seconds from the plan's stamp
    x: np.ndarray        # [N] map frame
    y: np.ndarray
    yaw: np.ndarray
    v: np.ndarray        # [N] m/s, forward
    a: np.ndarray        # [N] m/s^2
    yaw_rate: np.ndarray
    z: np.ndarray        # [N] map frame; the plan is planar, so the ego's elevation


def plan_to_map(plan: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float,
                dt: float = PLAN_DT_S, ego_z: float = 0.0) -> MapTrajectory:
    """plan [P, 3] (x forward, y left, heading; base_link at the plan's stamp, the first waypoint
    one dt ahead) -> P + 1 map-frame points starting at the ego, with finite-difference speeds.

    A segment that points backwards from the waypoint's heading counts as standing still: the
    one-camera models never reverse, and a near-zero step can point anywhere.
    """
    plan = np.asarray(plan, np.float64).reshape(-1, 3)
    local = np.vstack([[0.0, 0.0, 0.0], plan])
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    x = ego_x + c * local[:, 0] - s * local[:, 1]
    y = ego_y + s * local[:, 0] + c * local[:, 1]
    yaw = np.unwrap(ego_yaw + local[:, 2])
    step = np.diff(local[:, :2], axis=0)
    forward = step[:, 0] * np.cos(local[:-1, 2]) + step[:, 1] * np.sin(local[:-1, 2])
    seg_v = np.where(forward > 0.0, np.hypot(step[:, 0], step[:, 1]), 0.0) / dt
    v = np.empty(len(local))
    v[0] = seg_v[0]
    v[-1] = seg_v[-1]
    v[1:-1] = 0.5 * (seg_v[:-1] + seg_v[1:])
    t = np.arange(len(local)) * dt
    a = np.gradient(v, dt) if len(v) > 1 else np.zeros_like(v)
    yaw_rate = np.gradient(yaw, dt) if len(yaw) > 1 else np.zeros_like(yaw)
    return MapTrajectory(t, x, y, yaw, v, a, yaw_rate, np.full(len(local), ego_z))
