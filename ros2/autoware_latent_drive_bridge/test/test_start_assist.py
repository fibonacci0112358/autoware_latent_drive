import numpy as np

from autoware_latent_drive_bridge.route_points import RoutePointTracker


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
