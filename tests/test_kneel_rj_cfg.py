"""The kneel with the robot's jaw (RJ / RJB tasks, JAW-RETRAIN-PLAN.md). CPU, no env."""
import math
import sys
from pathlib import Path

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab_microduck.actuator.friction_dr_bam import RobotJawBamActuatorCfg
from mjlab_microduck.tasks import mdp

MAC = Path(__file__).resolve().parents[1] / "cmu" / "mac"
sys.path.insert(0, str(MAC))
sys.path.insert(0, str(MAC.parent / "pi"))
import jaw_ctl  # noqa: E402
import walk_brain  # noqa: E402
import walk_wired  # noqa: E402

RJ = "Mjlab-KneelFull-RJ-RCSNR13-MicroDuck-CMU-Current"
RJB = "Mjlab-KneelFull-RJB-RCSNR13-MicroDuck-CMU-Current"


def test_tasks_registered():
    have = set(list_tasks())
    for arm in ("RJ", "RJB"):
        for c in ("SN1", "RC", "RCSNR13"):
            assert f"Mjlab-KneelFull-{arm}-{c}-MicroDuck-CMU-Current" in have
    for c in ("SN1", "RC"):
        assert f"Mjlab-KneelRise-DockFitC-Ball-RJ-{c}-MicroDuck-CMU-Current" in have


@pytest.mark.parametrize("task", [RJ, RJB])
def test_jaw_is_the_robots_servo(task):
    cfg = load_env_cfg(task)
    body, jaw = cfg.scene.entities["robot"].articulation.actuators
    assert isinstance(jaw, RobotJawBamActuatorCfg) and jaw.target_names_expr == ("passive_mouth",)
    assert jaw.kp_fw == jaw_ctl.KP_JAW
    lo, hi = jaw.current_range_a
    assert lo < jaw_ctl.GOAL_CURRENT_MA / 1000 < hi
    # same supply and delay as the body servos it shares the bus with
    for f in ("motor_name", "model", "vin_range", "delay_min_lag", "delay_max_lag"):
        assert getattr(jaw, f) == getattr(body, f), f
    m = cfg.actions["mouth"]
    assert isinstance(m, mdp.RobotMouthScheduleActionCfg)
    t = walk_brain.SP_JAW
    assert (m.open_start, m.open_end, m.close_start, m.close_end) == (t["open_start"], t["open_end"],
                                                                      t["close_start"], t["close_end"])
    assert m.rest_rad == pytest.approx(math.radians(walk_brain.SP_JAW_REST_DEG), abs=1e-4)
    assert m.grip_rad == pytest.approx(math.radians(jaw_ctl.SQUEEZE_DEG), abs=1e-4)
    assert m.open_rad == pytest.approx(math.radians(walk_brain.SP_JAW_OPEN_DEG), abs=0.005)
    lim = cfg.terminations["fell_over"].params["limit_angle"]
    assert math.degrees(lim) == pytest.approx(walk_wired.MAX_TILT_KNEEL_DEG)


def test_bite_term_only_on_rjb():
    assert "bite_depth" not in load_env_cfg(RJ).rewards
    r = load_env_cfg(RJB).rewards["bite_depth"]
    assert r.weight > 0 and (r.params["phase_start"], r.params["phase_end"]) == (0.34, 0.40)


def test_old_kneel_tasks_keep_the_training_mouth():
    cfg = load_env_cfg("Mjlab-KneelFull-RCSNR13-MicroDuck-CMU-Current")
    assert not isinstance(cfg.scene.entities["robot"].articulation.actuators[1], RobotJawBamActuatorCfg)
    assert type(cfg.actions["mouth"]) is mdp.MouthScheduleActionCfg
    assert math.degrees(cfg.terminations["fell_over"].params["limit_angle"]) == pytest.approx(80.0)


def test_robot_mouth_target_matches_walk_brain(monkeypatch):
    cfg = load_env_cfg(RJ).actions["mouth"]
    act = object.__new__(mdp.RobotMouthScheduleAction)
    phases = torch.linspace(0.0, 0.9, 91)
    act.cfg, act._env = cfg, None
    act._open = torch.full((91,), cfg.open_rad)
    act._shift = torch.zeros(91)
    monkeypatch.setattr(mdp, "_gp_phase", lambda env, name: phases)
    got = act.target()
    for p, g in zip(phases.tolist(), got.tolist()):
        want = walk_brain.seepick_jaw(p)
        want = jaw_ctl.SQUEEZE_DEG if want == "grip" else want * cfg.open_rad / math.radians(walk_brain.SP_JAW_OPEN_DEG)
        assert math.degrees(g) == pytest.approx(want, abs=0.05), p
