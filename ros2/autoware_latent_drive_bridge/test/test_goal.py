import numpy as np

from autoware_latent_drive_bridge.plan import plan_to_map, stop_at
from autoware_latent_drive_bridge.route_points import RoutePointTracker


def test_the_route_ends_at_the_goal():
    tr = RoutePointTracker()
    tr.set_route(np.array([[0.0, 0.0], [100.0, 0.0]]), goal_xy=np.array([20.0, 0.3]))
    pts = tr.points(np.array([10.0, 0.0]))
    assert np.allclose(pts[:, 0], [15, 20, 20, 20, 20, 20])
    assert tr.remaining_m(np.array([10.0, 0.0])) == 10.0


def test_without_a_goal_the_route_runs_to_its_end():
    tr = RoutePointTracker()
    tr.set_route(np.array([[0.0, 0.0], [100.0, 0.0]]))
    assert tr.remaining_m(np.array([10.0, 0.0])) == 90.0


def test_the_trajectory_stops_at_the_goal():
    plan = np.array([[1.0 * (k + 1), 0.0, 0.0] for k in range(40)])  # 10 m/s straight ahead
    tr = stop_at(plan_to_map(plan, 0.0, 0.0, 0.0), remaining_m=12.0, decel_mps2=1.0)
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(tr.x), np.diff(tr.y)))])
    assert len(tr.t) == len(tr.x) == len(tr.z) == len(tr.a) == 41  # the geometry stays
    assert np.all(tr.v[d >= 12.0 - 1e-9] == 0.0)  # at a standstill from the goal on
    assert np.all(tr.v <= np.sqrt(2.0 * 1.0 * np.maximum(12.0 - d, 0.0)) + 1e-9)
    assert np.all(np.diff(tr.t) > 0.0) and np.all(np.isfinite(tr.a))


def test_at_the_goal_the_trajectory_keeps_its_points_at_a_standstill():
    plan = np.array([[1.0 * (k + 1), 0.0, 0.0] for k in range(40)])
    tr = stop_at(plan_to_map(plan, 0.0, 0.0, 0.0), remaining_m=0.0, decel_mps2=1.0)
    assert len(tr.t) == 41 and np.all(tr.v == 0.0)
    assert np.all(np.diff(tr.t) > 0.0) and np.all(np.isfinite(tr.a))


def test_repeated_waypoints_keep_the_times_increasing():
    tr = stop_at(plan_to_map(np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), 0.0, 0.0, 0.0),
                 remaining_m=2.0, decel_mps2=1.0)
    assert np.all(np.diff(tr.t) > 0.0) and np.all(np.isfinite(tr.a))


def test_far_from_the_goal_the_trajectory_is_unchanged():
    plan = np.array([[0.5 * (k + 1), 0.0, 0.0] for k in range(40)])  # 5 m/s, 20 m
    before = plan_to_map(plan, 0.0, 0.0, 0.0)
    after = stop_at(before, remaining_m=200.0, decel_mps2=1.0)
    assert np.allclose(after.v, before.v) and len(after.t) == len(before.t)


def test_braking_on_a_curve_retimes_the_heading_rate():
    r, n = 20.0, 40  # a radius-20 m left turn, 1 m per 0.1 s step (10 m/s)
    ang = np.arange(1, n + 1) * (1.0 / r)
    plan = np.stack([r * np.sin(ang), r * (1 - np.cos(ang)), ang], axis=1)
    tr = stop_at(plan_to_map(plan, 0.0, 0.0, 0.0), remaining_m=12.0, decel_mps2=1.0)
    assert np.allclose(tr.yaw_rate, np.gradient(tr.yaw, tr.t) * (tr.v > 0.0))
    assert np.all(tr.yaw_rate[tr.v == 0.0] == 0.0)


def test_remaining_distance_counts_from_the_ego_not_its_nearest_vertex():
    tr = RoutePointTracker()
    tr.set_route(np.array([[0.0, 0.0], [20.0, 0.0]]), goal_xy=np.array([20.0, 0.0]))
    assert abs(tr.remaining_m(np.array([0.4, 0.0])) - 19.6) < 1e-9
    assert abs(tr.remaining_m(np.array([19.8, 0.3])) - 0.2) < 1e-9
    assert tr.remaining_m(np.array([21.0, 0.0])) == 0.0  # past the goal


def test_start_assist_on_a_curve_turns_at_its_speed_over_the_radius():
    from autoware_latent_drive_bridge.plan import follow_route
    r = 20.0
    ang = np.linspace(0.0, 1.5, 200)
    tr = RoutePointTracker()
    tr.set_route(np.stack([r * np.sin(ang), r * (1 - np.cos(ang))], axis=1))
    traj = follow_route(tr.route_1m, 0, np.array([0.0, 0.0]), 3.0, speed_mps=2.0, length_m=30.0)
    assert np.allclose(traj.v, 2.0) and np.allclose(traj.z, 3.0)
    assert np.allclose(traj.yaw_rate[2:-2], 2.0 / r, atol=0.01)
    assert np.all(np.diff(traj.t) > 0.0)
