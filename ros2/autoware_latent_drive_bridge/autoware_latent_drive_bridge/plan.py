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


def stop_at(traj: MapTrajectory, remaining_m: float, decel_mps2: float) -> MapTrajectory:
    """traj ending at most remaining_m ahead along its path (the goal), at a standstill there: every speed is
    capped by what still allows a stop at decel_mps2, the points past the goal are dropped, and the times
    follow the capped speeds. Far from the goal nothing changes."""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(traj.x), np.diff(traj.y)))])
    n = max(int(np.count_nonzero(d <= remaining_m + 1e-9)), 1)  # d never decreases: a prefix
    cap = np.sqrt(2.0 * decel_mps2 * np.maximum(remaining_m - d[:n], 0.0))
    v = np.minimum(traj.v[:n], cap)
    if n < len(d) or remaining_m <= d[n - 1] + 1e-9:
        v[-1] = 0.0
    if n == len(d) and np.allclose(v, traj.v):
        return traj
    t = traj.t[:n].copy()
    for i in range(1, n):  # the time to cover each step at its mean (capped) speed
        if v[i] < traj.v[i] or v[i - 1] < traj.v[i - 1]:
            step = d[i] - d[i - 1]
            t[i] = t[i - 1] + step / max(0.5 * (v[i - 1] + v[i]), 0.05)
        else:
            t[i] = t[i - 1] + (traj.t[i] - traj.t[i - 1])
    a = np.gradient(v, t) if n > 1 else np.zeros(n)
    return MapTrajectory(t, traj.x[:n], traj.y[:n], traj.yaw[:n], v, a, traj.yaw_rate[:n], traj.z[:n])
