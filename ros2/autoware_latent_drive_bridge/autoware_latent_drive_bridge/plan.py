"""LatentDrive's plan (base_link waypoints) as a map-frame trajectory with velocities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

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
    """traj at a standstill from remaining_m ahead along its path (the goal) on: every speed is capped by what
    still allows a stop there at decel_mps2, the points from the goal on keep their place at zero speed (so
    the trajectory keeps its geometry even at the goal), and the times, accelerations and heading rates
    follow the capped speeds (the times always increasing, the heading rate zero at a standstill). Far from
    the goal nothing changes."""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(traj.x), np.diff(traj.y)))])
    v = np.minimum(traj.v, np.sqrt(2.0 * decel_mps2 * np.maximum(remaining_m - d, 0.0)))
    if np.allclose(v, traj.v):
        return traj
    t = traj.t.copy()
    for i in range(1, len(t)):
        given = traj.t[i] - traj.t[i - 1]
        mean = 0.5 * (v[i - 1] + v[i])
        step = d[i] - d[i - 1]
        # a capped step takes as long as its distance at its mean speed; a standstill or a repeated waypoint
        # keeps the plan's own interval
        dt = step / mean if step > 1e-6 and mean > 1e-3 and (v[i] < traj.v[i] or v[i - 1] < traj.v[i - 1]) else given
        t[i] = t[i - 1] + max(dt, 1e-3)
    a = np.gradient(v, t) if len(t) > 1 else np.zeros_like(v)
    yaw_rate = np.where(v > 0.0, np.gradient(traj.yaw, t), 0.0) if len(t) > 1 else np.zeros_like(v)
    return MapTrajectory(t, traj.x, traj.y, traj.yaw, v, a, yaw_rate, traj.z)


def follow_route(route_1m: np.ndarray, s0: int, ego_xy: np.ndarray, ego_z: float, speed_mps: float,
                 length_m: float) -> Optional[MapTrajectory]:
    """The route ahead of the ego at a constant speed: from the ego, then the 1 m route vertices past s0 (its
    nearest), length_m long, with headings along the steps and heading rates at that speed. None if fewer than
    three points remain."""
    pts = np.vstack([np.asarray(ego_xy, np.float64)[None, :2], route_1m[s0 + 1: s0 + int(length_m) + 1]])
    keep = np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-3]  # no zero-length steps
    pts = pts[keep]
    if len(pts) < 3:
        return None
    step = np.diff(pts, axis=0)
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*step.T))])
    yaw = np.unwrap(np.append(np.arctan2(step[:, 1], step[:, 0]), np.arctan2(step[-1, 1], step[-1, 0])))
    t = dist / speed_mps
    return MapTrajectory(t, pts[:, 0], pts[:, 1], yaw, np.full(len(pts), speed_mps), np.zeros(len(pts)),
                         np.gradient(yaw, t), np.full(len(pts), ego_z))
