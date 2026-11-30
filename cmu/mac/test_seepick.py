"""seepick.SeePick on test_approach's fake robot: the approach, aim and align run as there; a seeing pick lasts
PICK_S in mode "seepick", then the fake hands back to walk with the jaw holding or not as each case scripts.

    python3 -m pytest -q test_seepick.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import approach as apc  # noqa: E402
import seepick as sp  # noqa: E402
import numpy as np  # noqa: E402
from test_approach import KIN, STAND, W, H, FakeDuck, ball_det  # noqa: E402
import duck_kin  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fake_boxes_have_no_physical_width(monkeypatch):
    # FakeDuck boxes are a fixed 20 px whatever the distance, so their floor width is not a ball's; the width gate has
    # its own test (test_width_gate_refuses_a_carpet_tuft_and_keeps_the_ball) with boxes sized on the floor
    monkeypatch.setattr(sp, "BALL_WIDTH_OK", (0.0, 9.0))


def test_width_gate_refuses_a_carpet_tuft_and_keeps_the_ball():
    sp.BALL_WIDTH_OK = (0.009, 0.03)
    q = dict(STAND)
    for width, ok in ((0.007, False), (0.012, True), (0.019, True), (0.05, False)):
        det = ball_det(q, (0.6, 0.0), width=width)
        x0, y0, bw, bh = det["bbox"]
        a = KIN.pixel_to_ground(x0, y0 + bh, q, duck_kin.UPRIGHT, W, H, z=0.0)
        b = KIN.pixel_to_ground(x0 + bw, y0 + bh, q, duck_kin.UPRIGHT, W, H, z=0.0)
        assert sp.ball_width_ok(a, b) is ok, (width, math.dist(a, b))

PICK_S = 3.6


class PickDuck(FakeDuck):
    """outcomes: one entry per pick, "hold", "miss" or ("slip", s); the object leaves the floor while held and lands
    0.09 m ahead of the robot when it slips."""

    def __init__(self, obj, outcomes, mode_during_pick="seepick"):
        super().__init__(obj)
        self.outcomes, self.mode_during_pick = list(outcomes), mode_during_pick
        self.pick_t, self.picks, self.holding, self.slip_at, self.in_beak = None, [], False, None, False
        self.pick_s = PICK_S   # a test makes the pick late
        self.over = []         # (t, cmd): mode changes written while walk_wired runs the pick or a guard holds it

    def send(self, cmd):
        if cmd.get("mode") == "seepick" and self.mode != "seepick" and self.pick_t is None:
            self.pick_t, self.mode = self.t, self.mode_during_pick
            self.picks.append(dict(cmd["object"], sent_t=self.t))
            self.outcome = self.outcomes.pop(0)
            return
        if self.mode in ("seepick", "monitor"):
            if cmd.get("mode") != "seepick":
                self.over.append((round(self.t, 2), dict(cmd)))
            return   # walk_wired owns the mode until the hand-back (or the guard holds it)
        super().send(cmd)

    def advance(self, dt=0.05):
        if self.pick_t is not None and self.mode == "seepick" and self.t - self.pick_t >= self.pick_s:
            self.mode, self.pick_t, self.cmd = "walk", None, {"mode": "walk", "vx": 0.0, "vtheta": 0.0}
            if self.outcome != "miss":
                self.holding, self.in_beak = True, True
                self.slip_at = self.t + self.outcome[1] if isinstance(self.outcome, tuple) else None
        if self.slip_at is not None and self.t >= self.slip_at:
            self.holding, self.in_beak, self.slip_at = False, False, None
            self.obj = (self.X + 0.09 * math.cos(self.th), self.Y + 0.09 * math.sin(self.th))
        super().advance(dt)

    def state(self):
        s = super().state()
        s.update(jaw_holding=self.holding, jaw_deg=8.0 if self.holding else 2.0,
                 sp_phase=None if self.pick_t is None else (self.t - self.pick_t) / 4.0)
        return s

    def detect(self, frame, accept=None):
        return None if self.in_beak else super().detect(frame, accept)


def run(duck, tries=3, dry=False, max_s=120.0, fusion=False):
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     tries=tries, dry=dry, now=lambda: duck.t, log=lambda s: None, fusion=fusion)
    while ctl.phase not in ("done", "failed") and duck.t < max_s:
        ctl.step()
        duck.advance()
    return ctl


def test_fused_sightings_continue_from_approach_into_the_bite(monkeypatch):
    # FakeDuck's legs never move while its body walks, so the leg-led fusion (2026-11-30) would read a standstill;
    # this test checks the sighting handover, so it runs with the leg weights of before
    import ball_fusion
    monkeypatch.setattr(ball_fusion, "LEG_SD", 0.025)
    monkeypatch.setattr(ball_fusion, "LEG_INFO_S", 1.0)

    class CaptureWithoutContextTime(PickDuck):
        def state(self):
            return dict(super().state(), t_cap=None)

    duck = CaptureWithoutContextTime((0.13, 0.024), ["hold"])
    ctl = run(duck, fusion=True)
    assert ctl.result["ok"], ctl.result
    tracker = ctl.localizer.bf
    assert tracker is ctl.app.bf is ctl.helper.bf
    accepted = {row["phase"] for row in ctl.trace if "sigma_m" in row and row["fusion"]["accepted"]}
    assert {"aim", "pick"} <= accepted
    assert len(duck.picks) == 1


def test_fused_alignment_obtains_a_fresh_sighting_before_a_bite():
    duck = PickDuck((0.09, 0.024), [])
    ctl = run(duck, max_s=0, fusion=True)
    st = duck.state()
    ctl.localizer.fusion_predict(st)
    tracker = ctl.localizer.bf
    assert tracker.update(st["t"], (0.09, 0.024))["accepted"]
    ctl.obj = {"x": 0.09, "y": 0.024, "size": 0.015, "t": st["t"]}
    st["t"] += 2.0
    ctl.p_align(st, st["t"])
    assert ctl.phase == "aim"
    assert not duck.picks


def test_fused_direct_bites_a_fresh_ball_beyond_the_alignment_range():
    duck = PickDuck((0.115, 0.008), ["hold"])
    ctl = run(duck, max_s=0, fusion=True)
    ctl.direct = True
    ctl.align_n = sp.DIRECT_MAX_MOVES
    st = duck.state()
    ctl.update_localization(st)
    assert ctl.localizer.bf.update(st["t"], (0.115, 0.008))["accepted"]
    ctl.obj = {"x": 0.115, "y": 0.008, "size": 0.015, "t": st["t"]}
    ctl.p_align(st, st["t"])
    assert ctl.phase == "pick"
    assert duck.picks[0]["x"] == 0.115
    assert ctl.trace[-2]["distance_fallback"]


def test_fused_press_turns_toward_a_ball_to_the_side_before_passing():
    ctl = run(PickDuck((0.04, 0.15), []), max_s=0, fusion=True)
    ctl.press = True
    assert ctl.plan_direct(0.04, 0.15)[0] == "turn"
    assert ctl.plan_direct(0.04, 0.01) is None          # 2026-11-30: too near steps back (p_direct)
    ctl.no_direct_back = True
    assert ctl.plan_direct(0.04, 0.01)[0] == "past"     # the old pass, opt-in


def test_walks_aligns_and_picks_once():
    duck = PickDuck((0.6, 0.05), ["hold"])
    ctl = run(duck)
    assert ctl.result["ok"], ctl.result
    assert ctl.try_n == 1 and len(duck.picks) == 1
    o = duck.picks[0]
    assert abs(o["x"] - sp.SPOT[0]) <= sp.PICK_WIN + 0.02 and abs(o["y"] - sp.SPOT[1]) <= sp.PICK_WIN + 0.02, o
    assert 0 <= o["sent_t"] - o["t"] < 1.0   # capture time handed to the brain, which turns it into the age


def test_a_miss_is_retried():
    duck = PickDuck((0.5, -0.04), ["miss", "hold"])
    ctl = run(duck)
    assert ctl.result["ok"], ctl.result
    assert ctl.try_n == 2 and [a.get("holding") for a in ctl.result["attempts"]] == [False, True]


def test_a_slip_searches_and_picks_again():
    duck = PickDuck((0.5, 0.0), [("slip", 2.0), "hold"])
    ctl = run(duck)
    assert ctl.result["ok"], ctl.result
    assert ctl.result["attempts"][0]["slipped_after_s"] >= sp.SLIP_S
    assert len(duck.picks) == 2


def test_gives_up_after_the_tries():
    duck = PickDuck((0.5, 0.0), ["miss", "miss"])
    ctl = run(duck, tries=2)
    assert not ctl.result["ok"] and "2 tries used" in ctl.result["why"]


def test_dry_run_never_picks():
    duck = PickDuck((0.5, 0.03), [])
    ctl = run(duck, dry=True)
    assert ctl.result["ok"] and "dry run" in ctl.result["why"]
    assert not duck.picks


def test_guard_trip_during_the_pick_ends_the_run():
    duck = PickDuck((0.5, 0.0), ["hold"], mode_during_pick="monitor")
    ctl = run(duck)
    assert not ctl.result["ok"] and "monitor" in ctl.result["why"]
    t_pick = duck.picks[0]["sent_t"]
    assert not any(t > t_pick for t, c in duck.sent)   # the guard's hold is left alone, nothing is walked


def test_an_object_to_the_side_turns_before_the_pick():
    """Off to the side and at least TURN_CLEAR_X out: a turn in place toward it."""
    duck = PickDuck((0.5, 0.0), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=lambda s: None)
    ctl.obj = dict(x=sp.TURN_CLEAR_X + 0.01, y=0.10, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "turning"
    for _ in range(80):
        ctl.step()
        duck.advance()
        if ctl.phase != "turning":
            break
    assert any(c.get("vtheta", 0) > 0 for _, c in duck.sent)   # left, toward +y


def test_an_object_to_the_side_and_near_steps_back_before_any_turn():
    """e2e_a1 (2026-11-28): ball at x 0.068 y -0.037, a turn in place put the right toe against it. Off to the side and
    nearer than TURN_CLEAR_X: step back first, no turn command."""
    duck = PickDuck((0.5, 0.0), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=lambda s: None)
    ctl.try_n = 1
    ctl.obj = dict(x=0.09, y=0.07, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "back" and ctl.backs == 1, ctl.phase
    assert "before the turn" in ctl.trace[-1]["why"], ctl.trace[-1]
    assert not any(c.get("vtheta") for _, c in duck.sent)


def test_an_object_out_of_view_is_found_by_turning_the_body():
    duck = PickDuck((-0.1, -0.5), ["hold"])   # behind the right shoulder: outside every head pose of the scan
    ctl = run(duck, max_s=240.0)
    assert ctl.look_n >= 1 and duck.picks and ctl.try_n == 1, ctl.result
    assert ctl.result["ok"], ctl.result


def test_nothing_anywhere_gives_up_after_the_body_turns():
    duck = PickDuck((0.6, 0.0), [])
    duck.detect = lambda frame, accept=None: None
    ctl = run(duck, max_s=400.0)
    assert ctl.phase == "failed" and ctl.look_n == len(sp.LOOK_TURNS) and not duck.picks


def test_too_close_is_not_picked():
    duck = PickDuck((0.5, 0.0), [])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     now=lambda: duck.t, log=lambda s: None)
    ctl.try_n = 1
    ctl.obj = dict(x=0.02, y=0.0, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "back" and ctl.try_n == 1 and not duck.picks   # too close: step back, never bite (see below)


def test_a_too_far_object_is_crept_up_to_with_the_camera_then_picked():
    """The object 7 cm beyond the trained spot: no blind burst; the creep walks while the camera sees it, stops at
    BURST_STOP_X and the pick happens inside PICK_WIN (robot 2026-10-30: picks at +4.6 cm came up empty)."""
    duck = PickDuck((0.16, 0.0), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=lambda s: None)
    ctl.try_n = 1
    ctl.obj = dict(x=0.16, y=0.0, size=0.013, t=0.0)
    ctl.enter("align")
    phases = []
    for _ in range(400):
        ctl.step()
        duck.advance()
        if ctl.phase not in phases:
            phases.append(ctl.phase)
        if duck.picks or ctl.phase in ("done", "failed"):
            break
    assert phases[:2] == ["burst", "aim"], phases
    assert duck.picks, (phases, ctl.result)
    o = duck.picks[0]
    assert sp.SPOT[0] - sp.PICK_WIN <= o["x"] <= sp.PICK_FAR_X and abs(o["y"] - sp.SPOT[1]) <= sp.PICK_WIN, o
    assert all(c.get("vx", 0) <= apc.VX for _, c in duck.sent)


def test_an_object_beyond_the_hold_range_is_not_bitten_from_there():
    """Robot 2026-11-12: the bites at x 0.110, 0.110, 0.112 and 0.125 all closed on nothing; every robot hold sat at
    x 0.098-0.100. Measured at 11.9 cm the robot moves closer first; it does not bite from there."""
    duck = PickDuck((0.119, 0.012), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=lambda s: None)
    ctl.try_n = 1
    ctl.obj = dict(x=0.119, y=0.012, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "burst" and not duck.picks, ctl.phase
    assert not ctl.in_window(0.119, 0.012) and ctl.in_window(0.100, sp.BITE_Y - 0.015)


def t2_at(duck):
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=lambda s: None, t2=True)
    ctl.try_n = 1
    ctl.pix_box = lambda o: {}
    return ctl


def test_t2_picks_inside_the_held_placements_without_a_move():
    duck = PickDuck((0.100, -0.021), ["hold"])
    ctl = t2_at(duck)
    ctl.obj = dict(x=0.100, y=-0.021, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert duck.picks and ctl.phase == "pick"


def test_t2_does_not_pick_at_the_miss_of_run_2():
    """x 0.122 y -0.005 bit air on the robot and sim holds 0 of 6 at dx +3: it moves on, and the timed creep really walks."""
    duck = PickDuck((0.122, -0.005), ["hold"])
    ctl = t2_at(duck)
    ctl.obj = dict(x=0.122, y=-0.005, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert not duck.picks and ctl.phase == "burst"
    while ctl.phase == "burst":
        ctl.step()
        duck.advance()
    assert duck.t >= 0.4 and any(c.get("vx", 0) > 0 for _, c in duck.sent)


def test_t2_false_detection_after_the_creep_does_not_end_the_try():
    """Run 8: ball last seen at x 0.124 y -0.021, creep, then x 0.037 y 0.050 width 8 mm from 2 frames: pick at the last sighting."""
    duck = PickDuck((0.09, -0.02), ["hold"])
    ctl = t2_at(duck)
    ctl.obj = dict(x=0.124, y=-0.021, size=0.014, t=duck.t, u=1.0, v=1.0, w=1.0)
    ctl.blind_ok, ctl.aim_gate = True, (0.124, -0.021)
    fake = iter([dict(x=0.037, y=0.050, size=0.008, t=0.0, cut=False)] * 2)
    real = sp.SeePick.measure
    ctl.measure = lambda st, gate=None, gate_m=None: (lambda m: None if m is None or (gate and math.hypot(m["x"] - gate[0], m["y"] - gate[1]) > gate_m) else m)(next(fake, None))
    ctl.enter("aim")
    for _ in range(400):
        ctl.step()
        duck.advance()
        if duck.picks:
            break
    assert duck.picks and duck.picks[0]["x"] == 0.124 and "u" not in ctl.obj, ctl.phase


def test_t2_never_walks_at_a_ball_inside_or_nearer_than_the_window():
    """Run 12: x 0.086 y -0.019 started a creep and the duck walked over the ball."""
    for x in (0.086, 0.081, 0.100):
        duck = PickDuck((x, -0.019), ["hold"])
        ctl = t2_at(duck)
        ctl.obj = dict(x=x, y=-0.019, size=0.013, t=0.0)
        ctl.enter("align")
        ctl.step()
        assert duck.picks and not any(c.get("vx", 0) > 0 for _, c in duck.sent), x


def test_t2_a_ball_last_seen_past_the_beak_is_looked_for_not_bitten():
    duck = PickDuck((0.06, -0.004), ["hold"])
    ctl = t2_at(duck)
    ctl.make_approach = lambda: type("A", (), {"phase": "search", "step": lambda s: None})()
    ctl.obj = dict(x=0.063, y=-0.004, size=0.013, t=duck.t)
    ctl.blind_ok, ctl.aim_gate = True, (0.063, -0.004)
    ctl.measure = lambda st, gate=None, gate_m=None: None
    ctl.enter("aim")
    for _ in range(200):
        ctl.step()
        duck.advance()
        if ctl.phase == "approach":
            break
    assert ctl.phase == "approach" and not duck.picks


def test_t2_creep_steers_toward_the_held_side():
    duck = PickDuck((0.158, -0.05), ["hold"])
    ctl = t2_at(duck)
    ctl.obj = dict(x=0.158, y=-0.05, size=0.013, t=0.0)
    ctl.head = {}
    ctl.burst_m = dict(ctl.obj)
    ctl.t_phase, ctl.phase = duck.t, "burst"
    ctl.measure = lambda st, gate=None, gate_m=None: None
    ctl.step()
    assert duck.sent[-1][1]["vtheta"] < 0


def test_t2_pick_command_carries_the_box_and_the_blind_zone_clamps_to_the_edge():
    import walk_brain

    class Kin:
        def ground_to_pixel(self, x, y, q, gb, w, h, z=0.0):
            return (330.0, 400.0)

    c = sp.SeePick.__new__(sp.SeePick)
    c.t2, c.kin, c.now, c.state_fn = True, Kin(), lambda: 10.0, lambda: {"q": {}, "gb": [0, 0, -1]}
    c.pix_seen, c.pix_frame_t = True, 9.98
    c.obj = dict(x=0.09, y=0.0, size=0.012, t=9.83, u=330.0, v=200.0, w=20.0)   # captured 0.17 s ago, as on the robot
    o = c.pick_cmd()["object"]
    assert walk_brain.is_pix_object(o) and o["u"] == 330.0 and o["seen"] is True
    c.pix_seen = False   # the newest processed frame did not have it
    assert c.pick_cmd()["object"]["seen"] is False
    c.pix_seen, c.pix_frame_t = True, 10.0 - sp.PIX_STALL_S - 0.01   # no frame processed since: a camera stall
    assert c.pick_cmd()["object"]["seen"] is False
    c.obj = dict(x=0.09, y=0.0, size=0.012, t=9.0)
    o = c.pick_cmd()["object"]
    assert o["v"] == 359 and o["seen"] is False and walk_brain.is_pix_object(o)
    c.t2 = False
    assert not walk_brain.is_pix_object(c.pick_cmd()["object"])


def test_a_guard_stand_during_the_aim_ends_the_run_without_walk():
    """Robot 2026-11-06: the aim kept writing walk to a duck the tilt guard had stood down (lying at 50 deg)."""
    duck = PickDuck((0.6, 0.05), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     now=lambda: duck.t, log=lambda s: None)
    while ctl.phase != "aim" and duck.t < 60:
        ctl.step()
        duck.advance()
    assert ctl.phase == "aim"
    duck.mode = "stand"
    n = len(duck.sent)
    for _ in range(20):
        ctl.step()
        duck.advance()
    assert ctl.phase == "failed" and "stand" in ctl.result["why"]
    assert not [c for _, c in duck.sent[n:] if c.get("mode") == "walk"], duck.sent[n:]


def test_no_look_down_or_pick_while_the_body_rocks():
    """Robot 2026-11-06: the aim lowered the head to 1.4 just after a turn in place (gyro 1-1.5 rad/s); the duck fell."""
    duck = PickDuck((0.6, 0.05), ["hold"])
    rock = {"on": False}
    base = duck.state
    duck.state = lambda: dict(base(), gyro=(0.0, 1.2 if rock["on"] else 0.02, 0.0))
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     now=lambda: duck.t, log=lambda s: None)
    while ctl.phase != "aim" and duck.t < 60:
        ctl.step()
        duck.advance()
    rock["on"] = True
    n = len(duck.sent)
    for _ in range(60):
        ctl.step()
        duck.advance()
    bad = [c for _, c in duck.sent[n:] if c.get("mode") == "seepick" or
           (c.get("head") or {}).get("head_pitch", 0) > apc.DEFAULT_HEAD["head_pitch"] + 1e-6]
    assert not bad, bad[:3]
    rock["on"] = False
    while ctl.phase not in ("done", "failed") and duck.t < 120:
        ctl.step()
        duck.advance()
    assert ctl.result["ok"], ctl.result


def aim_run(gyro_at):
    """Up to the aim, then gyro_at(t, t_aim_out) for |trunk gyro| (t_aim_out: the first aim head command, None before;
    calm until the aim). Returns (t_aim_out, the commands sent in the aim from then on, the result)."""
    duck = PickDuck((0.6, 0.05), ["hold"])
    seen = {"aim": False, "t_out": None}
    base = duck.state
    duck.state = lambda: dict(base(), gyro=(0.0, gyro_at(duck.t, seen["t_out"]) if seen["aim"] else 0.02, 0.0))
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     now=lambda: duck.t, log=lambda s: None)
    in_aim = []
    while ctl.phase not in ("done", "failed") and duck.t < 120:
        n = len(duck.sent)
        ctl.step()
        duck.advance()
        if ctl.phase == "aim":
            seen["aim"] = True
        if seen["aim"] and seen["t_out"] is None and ctl.aim_out:
            seen["t_out"] = duck.t
        if seen["t_out"] is not None and ctl.phase in ("aim", "align"):
            in_aim += [c for _, c in duck.sent[n:] if c.get("mode") == "walk"]
    return seen["t_out"], in_aim, ctl.result


def test_the_aim_head_swing_does_not_lift_the_head():
    """Robot 2026-11-28 (seepick_q0r_dry_1128): 9 head bobs in the aim, each a 0.6-0.8 rad/s shake from lowering the
    head counted as rocking. Once the aim pose is out on a calm body only rocking over HEAD_SWING_GYRO pauses it."""
    t_out, cmds, res = aim_run(lambda t, t_out: 0.6 if t_out is not None and t < t_out + 0.4 else 0.02)
    assert t_out is not None and res["ok"], res
    assert all("head" in c for c in cmds), [c for c in cmds if "head" not in c][:2]


def test_real_rocking_in_the_aim_holds_the_head_where_it_is():
    """Robot 2026-11-28 (e2ec): the pause on a rocking body wrote a command with no head pose, so after a creep or a
    step back the head swung up from 1.36 to 0.48 rad and the trunk turned 16 to 24 deg in the stop, five times in two
    runs. The pause keeps the head pose of the last command (no new pose, no lift) until the body is calm."""
    t_out, cmds, res = aim_run(lambda t, t_out: 1.5 if t_out is not None and t < t_out + 0.4 else 0.02)
    assert t_out is not None and res["ok"], res
    assert all("head" in c for c in cmds), [c for c in cmds if "head" not in c][:2]
    assert len({json.dumps(c["head"], sort_keys=True) for c in cmds[:10]}) == 1   # held, not moved, while it rocks


def test_a_new_step_back_measures_its_turn_from_its_own_start():
    """e2ec: back_yaw was reset only by a tick within 0.05 s of the phase start, which never came; every later step
    back reported its heading change from the first one's start (+24.5, +11.3, -41.3 deg for real turns of 6 to 9)."""
    duck = PickDuck((0.6, 0.05), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: None, now=lambda: duck.t, log=lambda s: None)
    ctl.back_yaw, ctl.back_seen_t = 1.0, 5.0
    ctl.enter("back", "test")
    assert ctl.back_yaw is None and ctl.back_seen_t is None


def test_a_frame_taken_while_the_head_moves_is_not_measured():
    """e2ec: a frame taken while the neck dropped 0.35 rad in 0.3 s read a ball at 0.090 m as 0.187 m."""
    duck = PickDuck((0.6, 0.05), ["hold"])
    moving = {"on": True}

    def state_at(t):
        st = duck.state()
        if moving["on"] and t < duck.t - 0.15:   # 0.1 s before the frame (itself 0.1 s old): the head was 0.2 rad higher
            st = dict(st, q=dict(st["q"], head_pitch=st["q"]["head_pitch"] - 0.2))
        return st
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, state_at, duck.send, duck.detect,
                     make_approach=lambda: None, now=lambda: duck.t, log=lambda s: None)
    ctl.phase = "aim"
    while duck.frame is None:
        duck.advance()
    assert ctl.measure(duck.state()) is None
    assert ctl.trace[-1].get("skipped") == "head moving"


def test_a_body_rocking_before_the_aim_pose_still_delays_it():
    """0.7 rad/s (under HEAD_SWING_GYRO) when the aim begins: the aim pose waits for STILL_S of calm."""
    t_aim = {}

    def gyro(t, t_out):
        t_aim.setdefault("t", t)
        return 0.7 if t < t_aim["t"] + 1.0 else 0.02
    t_out, _, res = aim_run(gyro)
    assert t_out is not None and t_out >= t_aim["t"] + 1.0 + apc.STILL_S - 0.06, (t_out, t_aim)
    assert res["ok"], res


def test_a_ball_not_seen_at_the_pick_spot_is_never_bitten():
    """A ball not seen is not bitten (the old rule bit the last known position: seepick_1112a try 2, 1112c both tries),
    and not stepped back from either: standing, the camera sees the floor from behind the toes
    (camera_floor_view_standing). Last seen at 0.121 m: the aim looks there, then sweeps every other stretch; not found,
    the try ends without a bite, a step back or a body turn."""
    duck = PickDuck((0.6, 0.0), ["hold"])
    duck.detect = lambda frame, accept=None: None      # the ball is nowhere in view
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: None, tries=1, now=lambda: duck.t, log=lambda s: None)
    ctl.try_n, ctl.align_n, ctl.meas = 1, 0, []
    ctl.obj = dict(x=0.117, y=-0.031, size=0.012, t=0.0)   # |est| 0.121 m
    ctl.enter("aim")
    while ctl.phase not in ("done", "failed") and duck.t < 40:
        ctl.step()
        duck.advance()
    assert ctl.phase == "failed" and ctl.result["attempts"] == [] and not duck.picks, (ctl.phase, ctl.result)
    assert "back" not in [r["phase"] for r in ctl.trace]
    assert not back_cmds(duck)
    n = len(sp.sweep_looks(0.117, skip_x=0.117))
    assert sum("sweep look" in r.get("why", "") for r in ctl.trace) == n, [r.get("why") for r in ctl.trace]
    assert "not found in the sweep" in ctl.result["why"], ctl.result
    assert not any(c.get("vtheta") for _, c in duck.sent)


class KnockDuck(PickDuck):
    """The bite touches the ball and knocks it away: 2 s into the pick it lies 0.20 m ahead and 0.08 m to the left."""

    def advance(self, dt=0.05):
        if self.pick_t is not None and self.outcome == "miss" and not getattr(self, "knocked", False) \
                and self.t - self.pick_t >= 2.0:
            self.knocked = True
            c, s = math.cos(self.th), math.sin(self.th)
            self.obj = (self.X + 0.20 * c - 0.08 * s, self.Y + 0.20 * s + 0.08 * c)
        super().advance(dt)


def test_a_ball_knocked_away_by_the_bite_is_looked_for_not_bitten_blind():
    """Robot 2026-11-12 (seepick_1112a): try 1 had the ball in the beak and knocked it 5 cm aside; the camera saw it
    there during the pick, and try 2 still bit the old spot blind (Shawn: "第二次完全是瞎试 因为球完全不在范围内")."""
    duck = KnockDuck((0.5, 0.0), ["miss", "hold"])
    ctl = run(duck, tries=5)
    whys = [r.get("why", "") for r in ctl.trace]
    assert not any("blind zone" in w for w in whys)
    # the first look at the old spot finds nothing and bites nothing; the second look (2026-11-28) finds the ball
    # 0.20 m out, the robot turns and creeps to it, and the second bite holds there
    assert ctl.result["ok"] and len(duck.picks) == 2, ctl.result
    i_far = next(i for i, w in enumerate(whys) if "not seen in the first look" in w)
    i_pick2 = [i for i, r in enumerate(ctl.trace) if r.get("phase") == "pick"][-1]
    assert any("object at" in w for w in whys[i_far:i_pick2]), whys   # measured before the second bite
    assert ctl.result["attempts"][1]["holding"], ctl.result


def test_an_object_too_close_is_stepped_back_from():
    """Shawn 2026-11-12: "同时现在没有后退 为什么 完全应该有后退". An object nearer than the pick window: the robot
    walks backward at the speed that steps on the robot (BACK_VX), then aims again; the try is not given up."""
    duck = PickDuck((0.04, 0.0), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     now=lambda: duck.t, log=lambda s: None)
    ctl.try_n = 1
    ctl.obj = dict(x=0.04, y=0.0, size=0.013, t=0.0)
    ctl.enter("align")
    x0 = duck.obj[0]
    while ctl.phase in ("align", "back") and duck.t < 10.0:
        ctl.step()
        duck.advance()
    assert ctl.phase == "aim" and ctl.try_n == 1, (ctl.phase, ctl.try_n)
    backs = [c for _, c in duck.sent if c.get("mode") == "walk" and c.get("vx", 0) < 0]
    assert backs and all(c["vx"] == sp.BACK_VX for c in backs)
    assert not duck.picks


def test_no_back_never_sends_a_backward_step():
    """2026-11-27: S3 on the 918 g body has no robot record of stepping back. With no_back an object nearer than the
    pick window ends the try; no backward walk command is ever sent and nothing is bitten."""
    duck = PickDuck((0.04, 0.0), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     now=lambda: duck.t, log=lambda s: None, no_back=True)
    ctl.try_n = 1
    ctl.obj = dict(x=0.04, y=0.0, size=0.013, t=0.0)
    ctl.enter("align")
    while ctl.phase not in ("done", "failed") and duck.t < 60.0:
        ctl.step()
        duck.advance()
        assert ctl.phase != "back"
    backs = [c for _, c in duck.sent if c.get("mode") == "walk" and c.get("vx", 0) < 0]
    assert not backs, backs[:2]
    assert not duck.picks


def test_a_creep_stops_when_the_object_leaves_the_picture():
    """Robot 2026-11-12 (seepick_1112f): the creep held the lowest look, the neck dropped once walk61 stepped, the ball
    left the top of the picture and the creep walked on unseen for 1 s; the left foot came down on the ball and the
    duck fell. A creep with no sighting for SIGHT_LOST_S stops."""
    duck = PickDuck((0.16, 0.0), [])
    seen = {"on": True}
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send,
                     lambda f, accept=None: duck.detect(f, accept) if seen["on"] else None,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     now=lambda: duck.t, log=lambda s: None)
    ctl.try_n = 1
    ctl.obj = dict(x=0.16, y=0.0, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "burst"
    seen["on"] = False
    t0 = duck.t
    while ctl.phase == "burst" and duck.t < t0 + 3.0:
        ctl.step()
        duck.advance()
    assert ctl.phase == "aim" and duck.t - t0 <= sp.SIGHT_LOST_S + 0.15, (ctl.phase, duck.t - t0)
    assert any("not seen" in r.get("why", "") for r in ctl.trace)


def real_approach(duck):
    return lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                                now=lambda: duck.t, log=lambda s: None)


def back_cmds(duck):
    return [c for _, c in duck.sent if c.get("mode") == "walk" and c.get("vx", 0) < 0]


def test_a_walk_ending_lost_at_the_feet_starts_the_sweep_never_a_step_back():
    """The default walk ends approach.LOST_AT_FEET (its look at the stop showed nothing). seepick does not step back
    from a ball it has not seen (e2eb_a1, 2026-11-28: two step backs from a ball at x 0.153 the lowest look did not
    reach, the ball was kicked away): the aim looks at the walk's estimate and sweeps, the lowest look among them. This
    fake camera has the 2026-11-12 neck (a real gap under the picture), so nothing is found and the try ends."""
    duck = PickDuck((0.6, 0.0), ["hold"])
    duck.coast_m = 0.09
    ctl = run(duck, tries=1)
    whys = [r.get("why", "") for r in ctl.trace]
    assert any("approach stopped near the ball without a sighting" in w for w in whys), whys
    assert any("sweep look" in w for w in whys), whys
    assert not back_cmds(duck) and not duck.picks, ctl.result
    assert any(c.get("head", {}).get("head_pitch") == apc.NEAR_HEAD["head_pitch"] for _, c in duck.sent
               if not c.get("vx")), "the sweep never took the lowest look"
    assert not any(c.get("vtheta") for _, c in duck.sent if not c.get("vx"))   # no turn in place


def test_the_pick_window_does_not_widen_after_the_align_moves():
    """After MAX_ALIGN moves the old window grew by PICK_SLACK on every edge and bit from x 0.110, where every robot
    bite closed on nothing. Outside the window after the moves: no bite, the try ends."""
    stub = lambda: type("A", (), {"phase": "search", "step": lambda s: None})()   # noqa: E731
    for t2, x, y in ((False, sp.PICK_FAR_X + 0.005, sp.BITE_Y), (False, sp.SPOT[0] - sp.PICK_WIN - 0.005, sp.BITE_Y),
                     (False, 0.09, sp.BITE_Y + sp.PICK_WIN + 0.005), (False, 0.09, sp.BITE_Y - sp.PICK_WIN - 0.005),
                     (True, sp.T2_WIN_X[1] + 0.005, sp.T2_Y),
                     (True, 0.100, sp.T2_WIN_Y[1] + 0.005)):
        duck = PickDuck((x, y), ["hold"])
        ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                         make_approach=stub, now=lambda: duck.t, log=lambda s: None, t2=t2)
        ctl.pix_box = lambda o: {}
        ctl.try_n, ctl.align_n = 1, sp.MAX_ALIGN
        ctl.obj = dict(x=x, y=y, size=0.013, t=0.0)
        ctl.enter("align")
        ctl.step()
        assert not duck.picks and ctl.phase == "approach" and ctl.try_n == 2, (t2, x, y, ctl.phase)


def test_t1_aim_needs_three_frames():
    """Two frames are no sighting for T1 either (run 8: x 0.037 width 8 mm from 2 frames): no pick position from them."""
    duck = PickDuck((0.09, 0.0), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: type("A", (), {"phase": "search", "step": lambda s: None})(),
                     now=lambda: duck.t, log=lambda s: None)
    ctl.try_n = 1
    two = iter([dict(x=0.09, y=0.0, size=0.013, t=0.0, cut=False)] * (sp.AIM_MIN_FRAMES - 1))
    ctl.measure = lambda st, gate=None, gate_m=None: next(two, None)
    ctl.enter("aim")
    phases = []
    while ctl.phase == "aim" and duck.t < 20:
        ctl.step()
        duck.advance()
        phases.append(ctl.phase)
    assert "align" not in phases and ctl.phase == "approach" and not duck.picks, ctl.phase


def test_a_late_pick_is_not_written_over():
    """A pick still running at PICK_MAX_S: no walk command is written into the bend or the rise. The run ends once
    walk_wired has handed back."""
    duck = PickDuck((0.5, 0.0), ["hold"])
    duck.pick_s = sp.PICK_MAX_S + 2.0
    ctl = run(duck)
    assert not duck.over, duck.over[:2]
    assert not ctl.result["ok"] and "did not hand back" in ctl.result["why"], ctl.result
    assert duck.mode == "walk" and duck.t >= duck.picks[0]["sent_t"] + duck.pick_s


def test_the_time_limit_waits_for_a_pick_in_progress():
    """--max-s running out during a pick: the pick hands back first, then the run finishes."""
    duck = PickDuck((0.5, 0.0), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=real_approach(duck), now=lambda: duck.t, log=lambda s: None)
    while not (ctl.phase == "pick" and duck.mode == "seepick") and duck.t < 60:
        ctl.step()
        duck.advance()
    assert ctl.phase == "pick"
    assert ctl.time_limit("time limit") is False and ctl.phase == "pick" and ctl.result is None
    while ctl.phase == "pick" and duck.t < 80:
        assert ctl.time_limit("time limit") is False
        ctl.step()
        duck.advance()
    assert not duck.over, duck.over[:2]
    assert ctl.time_limit("time limit") is True and ctl.phase == "failed" and ctl.result["why"] == "time limit"


# --- robot 2026-11-28 lean a5: the ball 1-2 cm from the beak (x 0.039), the pick reached for it and the duck fell back ----

def here_ctl(duck, sees, pending=False, tries=1):
    """A --pick-here 0.087 0 run on PickDuck whose camera is replaced by sees(duck, phase) -> True when this tick's frame
    shows the ball (the fake camera is blind under 5 cm). A shown ball reads at its true place in the robot frame."""
    detect = lambda frame, accept=None: None   # noqa: E731
    detect.pending = pending
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, detect,
                     make_approach=lambda: type("A", (), {"phase": "search", "step": lambda s: None})(),
                     tries=tries, now=lambda: duck.t, log=lambda s: None, pick_here=(0.087, 0.0))

    def measure(st, gate=None, gate_m=None):
        if not sees(duck, ctl.phase):
            return None
        x, y = duck.obj_robot()
        m = dict(x=float(x), y=float(y), size=0.012, t=duck.t, cut=False, frame=duck.frame_i, u=320.0, v=300.0, w=20.0)
        ctl.trace.append(dict(t=duck.t, phase=ctl.phase, meas=m))
        ctl.sight = (m["x"], m["y"])
        return m
    ctl.measure = measure
    duck.cmds = []
    send0 = duck.send
    duck.send = lambda c: (duck.cmds.append((round(duck.t, 2), dict(c))), send0(c))
    ctl.send_fn = duck.send
    return ctl


def run_here(ctl, duck, until=40.0):
    while ctl.phase not in ("done", "failed") and duck.t < until:
        ctl.step()
        duck.advance()


def test_a_sighting_too_close_before_align_steps_back_and_measures_again():
    """The ball seen at x 0.039 in the aim of a --pick-here try: no pick there; a backward step (BACK_VX), a new aim
    and measurement, and the pick only once the ball reads inside the window."""
    duck = PickDuck((0.039, 0.0), ["hold"])
    ctl = here_ctl(duck, lambda d, ph: True)
    run_here(ctl, duck)
    phases = [r["phase"] for r in ctl.trace if "meas" not in r and "ignored" not in r]
    assert phases.index("back") < phases.index("pick"), phases
    i_back = next(i for i, r in enumerate(ctl.trace) if r.get("phase") == "back" and "meas" not in r)
    assert any("meas" in r and r["phase"] == "aim" for r in ctl.trace[i_back:]), "no measurement after the step back"
    assert back_cmds(duck) and all(c["vx"] == sp.BACK_VX for c in back_cmds(duck))
    assert len(duck.picks) == 1 and ctl.in_window(duck.picks[0]["x"], duck.picks[0]["y"]), duck.picks
    assert ctl.result["ok"], ctl.result


def test_a_late_sighting_while_the_detector_is_pending_stops_the_blind_pick():
    """Lean a5's timing: nothing in the aim's 4 s, the detector holds an unconfirmed candidate, and the sighting at
    0.039 arrives just after the aim would have given up. The blind pick on the given estimate waits for it, then
    the robot steps back instead of biting."""
    duck = PickDuck((0.039, 0.0), ["hold"])
    t_late = sp.SETTLE_S + sp.AIM_S + 0.3
    ctl = here_ctl(duck, lambda d, ph: d.t >= t_late, pending=True)
    run_here(ctl, duck)
    first_pick = min((t for t, c in duck.cmds if c.get("mode") == "seepick"), default=None)
    first_back = min((t for t, c in duck.cmds if c.get("mode") == "walk" and c.get("vx", 0) < 0), default=None)
    assert first_back is not None and (first_pick is None or first_back < first_pick), (first_back, first_pick)
    assert all(ctl.in_window(p["x"], p["y"]) for p in duck.picks), duck.picks


def test_still_too_close_after_two_step_backs_ends_the_try_without_a_bite():
    """A robot whose step back does not move it: two bursts, a measurement after each, then the try ends."""
    duck = PickDuck((0.039, 0.0), ["hold"])
    ctl = here_ctl(duck, lambda d, ph: True)
    duck.advance = lambda dt=0.05, a=duck.advance: (setattr(duck, "cmd", {}) if duck.cmd.get("vx", 0) < 0 else None,
                                                    a(dt))
    run_here(ctl, duck)
    assert not duck.picks and ctl.phase == "failed", (ctl.phase, ctl.result)
    assert [r["phase"] for r in ctl.trace if "meas" not in r].count("back") == sp.BACK_BURSTS
    assert "still too close" in ctl.result["why"], ctl.result


def test_no_back_still_ends_a_too_close_try_without_a_back_step():
    duck = PickDuck((0.039, 0.0), ["hold"])
    ctl = here_ctl(duck, lambda d, ph: True)
    ctl.no_back = True
    run_here(ctl, duck)
    assert not duck.picks and not back_cmds(duck) and "--no-back" in ctl.result["why"], ctl.result


def test_a_sighting_outside_the_window_during_the_pick_does_not_move_the_object():
    """Lean a5: the pick started at x 0.087 and a sighting at 0.039 moved the command's object there. A sighting
    outside the trained window is traced and ignored: every pick command keeps x 0.087."""
    duck = PickDuck((0.087, 0.0), ["hold"])
    ctl = here_ctl(duck, lambda d, ph: ph == "pick")   # unseen in the aim (blind zone), seen during the bend
    duck.obj_robot = lambda: (0.0395, 0.011)
    run_here(ctl, duck)
    objs = [c["object"] for _, c in duck.cmds if c.get("mode") == "seepick"]
    assert len(objs) > 3 and all(o["x"] == 0.087 and o["y"] == 0.0 for o in objs), objs[:5]
    assert any(r.get("ignored") for r in ctl.trace)


def test_a_sighting_inside_the_window_during_the_pick_does_not_move_the_object():
    """PICK_TRACK False (2026-11-28: both mid-bow updates missed): a sighting inside the window is traced, and every
    pick command keeps the aimed object."""
    duck = PickDuck((0.087, 0.0), ["hold"])
    ctl = here_ctl(duck, lambda d, ph: ph == "pick")
    duck.obj_robot = lambda: (0.095, sp.BITE_Y - 0.01)
    run_here(ctl, duck)
    objs = [c["object"] for _, c in duck.cmds if c.get("mode") == "seepick"]
    assert len(objs) > 3 and all(o["x"] == 0.087 and o["y"] == 0.0 for o in objs), objs[:5]
    assert any(r.get("seen") and "stays as aimed" in r.get("why", "") for r in ctl.trace)


def test_a_ball_at_the_spot_unseen_still_picks_on_the_given_estimate():
    """The blind zone: the ball at 0.087 is under the picture. No sighting, no pending candidate: the pick goes on the
    given estimate as before, with no step back."""
    duck = PickDuck((0.087, 0.0), ["hold"])
    ctl = here_ctl(duck, lambda d, ph: False)
    run_here(ctl, duck)
    assert len(duck.picks) == 1 and duck.picks[0]["x"] == 0.087 and duck.picks[0]["y"] == 0.0, duck.picks
    assert not back_cmds(duck) and ctl.result["ok"], ctl.result
    # the empty first look is followed by the sweep, then the blind pick on the given estimate; no pending wait without
    # a candidate in any look (each look may spend AIM_FIX_SETTLE_S on its one head correction)
    assert any("not seen in the first look" in r.get("why", "") for r in ctl.trace)
    looks = 1 + len(sp.sweep_looks(0.087, skip_x=0.087))
    assert duck.picks[0]["sent_t"] < looks * (sp.SETTLE_S + sp.AIM_FIX_SETTLE_S + sp.AIM_S) + 0.5, duck.picks[0]["sent_t"]


# --- robot 2026-11-28 back_t1..t4: the step back took the ball out of the top of the lowest look --------------------------

def back_then_blind(duck):
    """A --pick-here run whose ball is seen too close (x 0.039) until the step back ends, and never after."""
    seen = {"on": True}

    def sees(d, ph):
        if ph == "aim" and any(r.get("phase") == "back" and "meas" not in r for r in ctl.trace):
            seen["on"] = False
        return seen["on"]
    ctl = here_ctl(duck, sees)
    return ctl


def test_an_unseen_ball_after_a_step_back_is_never_stepped_back_from_again():
    """back_t1: the robot stepped back from a measured ball at x 0.044, the aim saw nothing, and a second blind step
    back stumbled it forward (+46 deg heading). Now an empty aim after a step back from a measured ball ends the try:
    one backward burst only, no bite."""
    duck = PickDuck((0.039, 0.0), ["hold"])
    ctl = back_then_blind(duck)
    run_here(ctl, duck)
    backs = [r for r in ctl.trace if r.get("phase") == "back" and "meas" not in r]
    assert len(backs) == 1, [r.get("why") for r in ctl.trace]
    t_back_end = next(r["t"] for r in ctl.trace if "step back done" in r.get("why", ""))
    assert not [t for t, c in duck.cmds if c.get("mode") == "walk" and c.get("vx", 0) < 0 and t > t_back_end + 0.06]
    assert not duck.picks and ctl.phase == "failed", (ctl.phase, ctl.result)
    assert any("not seen after the step back" in r.get("why", "") for r in ctl.trace), [r.get("why") for r in ctl.trace]


def test_the_aim_after_a_step_back_looks_at_the_carried_estimate():
    """back_t2: a step back moves the ball about 4 cm out, past the top of the lowest look. The first aim after it
    looks at the carried estimate (the step back's "ball now about x" point) with look_at's head pose, which for that
    point is lifted above the lowest look."""
    duck = PickDuck((0.039, 0.0), ["hold"])
    ctl = back_then_blind(duck)
    logs = []
    ctl.log = logs.append
    run_here(ctl, duck)
    done = next(r for r in ctl.trace if "step back done" in r.get("why", ""))
    assert "ball now about x" in done["why"], done
    x_now = float(done["why"].split("ball now about x ")[1].split()[0])
    i_done = next(i for i, s in enumerate(logs) if "step back done" in s)
    look = next(s for s in logs[i_done:] if s.startswith("  look at x"))
    assert look.startswith(f"  look at x {x_now:.3f}"), (look, x_now)
    # commands after the tick that ended the step back (that tick still holds the step's own head)
    after = [c["head"] for t, c in duck.cmds if t > round(done["t"], 2) and "head" in c and not c.get("vx")]
    assert after, duck.cmds[-5:]
    assert after[0]["head_pitch"] < apc.NEAR_HEAD["head_pitch"], (after[:3], x_now)


# --- 2026-11-28 aim: the look is chosen at the carried estimate; bite window centred at BITE_Y ------------------------

def test_est_now_turns_a_kept_estimate_by_the_heading_change():
    duck = PickDuck((0.5, 0.0), [])
    ctl = here_ctl(duck, lambda d, ph: False)
    assert ctl.est_now({"yaw": 0.0}) is None
    ctl.keep(0.10, 0.02, {"yaw": 0.0})
    e = ctl.est_now({"yaw": 0.3})
    assert np.allclose(e, apc.rotate(0.10, 0.02, 0.3)), e
    ctl.keep(0.10, 0.02, {"yaw": 3.0})   # the heading change wraps through +-pi
    assert np.allclose(ctl.est_now({"yaw": 3.3 - 2 * math.pi}), apc.rotate(0.10, 0.02, 0.3))


def test_the_aim_after_arrival_turns_the_head_toward_a_ball_to_the_left():
    """e2eb (2026-11-28): arrived at x 0.153 y 0.071 and looked straight down at the toes. The first aim command now
    turns the head left toward the arrival point and the log names that point."""
    duck = PickDuck((0.153, 0.071), ["hold"])
    app = type("A", (), {"phase": "done", "result": {"x": 0.153, "y": 0.071}, "step": lambda s: None})()
    logs = []
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: app, now=lambda: duck.t, log=logs.append)
    ctl.try_n, ctl.app = 1, app
    ctl.enter("approach")
    heads = []
    for _ in range(40):
        n = len(duck.sent)
        ctl.step()
        duck.advance()
        heads += [c["head"] for _, c in duck.sent[n:] if ctl.phase == "aim" and "head" in c]
        if heads:
            break
    assert heads and heads[0]["head_yaw"] > 0.1, heads[:2]
    assert any(s.startswith("  look at x 0.153 y 0.071") for s in logs), logs
    assert ctl.aim_est == (0.153, 0.071)


def test_a_step_back_without_a_sighting_carries_the_estimate_one_step_out():
    duck = PickDuck((0.5, 0.0), [])
    ctl = here_ctl(duck, lambda d, ph: False)
    ctl.try_n = 1
    st = duck.state()
    ctl.keep(0.05, 0.01, st)
    ctl.obj = dict(x=0.05, y=0.01, size=0.012, t=0.0)
    ctl.head = dict(apc.NEAR_HEAD)
    ctl.enter("back")
    while ctl.phase == "back" and duck.t < 5.0:
        ctl.step()
        duck.advance()
    assert ctl.phase == "aim", ctl.phase
    e = ctl.est_now(duck.state())
    assert abs(e[0] - (0.05 + sp.BACK_STEP_M)) < 0.004 and abs(e[1] - 0.01) < 0.004, e


def test_the_pick_window_is_centred_on_bite_y_and_the_pick_is_told_y_0():
    duck = PickDuck((0.5, 0.0), [])
    ctl = here_ctl(duck, lambda d, ph: False)
    w = sp.PICK_WIN
    assert ctl.in_window(sp.SPOT[0], sp.BITE_Y) and ctl.in_window(sp.SPOT[0], 0.03)
    assert ctl.in_window(sp.SPOT[0], sp.BITE_Y + w - 0.001) and ctl.in_window(sp.SPOT[0], sp.BITE_Y - w + 0.001)
    assert not ctl.in_window(sp.SPOT[0], sp.BITE_Y + w + 0.001) and not ctl.in_window(sp.SPOT[0], -0.01)
    ctl.obj = dict(x=0.09, y=0.03, size=0.012, t=1.0)
    assert ctl.pick_cmd()["object"]["y"] == 0.0
    for y in (sp.BITE_Y - sp.BEAK_HALF_M + 0.001, sp.BITE_Y + sp.BEAK_HALF_M - 0.001, -0.001, 0.051):
        ctl.obj = dict(x=0.09, y=y, size=0.012, t=1.0)  # the whole ball between the beak plates (the holds' span): y 0
        assert ctl.pick_cmd()["object"]["y"] == 0.0, y
    ctl.obj = dict(x=0.085, y=0.059, size=0.012, t=1.0)  # 192020: the ball 3.4 cm left of BITE_Y was bitten straight and
    assert ctl.pick_cmd()["object"]["y"] > 0.0           # knocked away by the beak's corner; it is no longer told y 0
    assert sp.BEAK_HALF_M <= 0.030                       # the widest tip-to-ball side offset of a hold (r06, 3.0 cm)
    assert sp.BITE_Y_RANGE == (round(sp.BITE_Y - sp.BEAK_HALF_M, 4), round(sp.BITE_Y + sp.BEAK_HALF_M, 4))
    ctl.obj = dict(x=0.09, y=-0.054, size=0.012, t=1.0)  # past the beak's edge: only the excess (r05, Shawn 2026-11-28)
    assert math.isclose(ctl.pick_cmd()["object"]["y"], -0.054 - sp.BITE_Y + sp.BEAK_HALF_M, abs_tol=1e-4)


def test_the_align_turn_leaves_the_ball_at_bite_y():
    duck = PickDuck((0.5, 0.0), ["hold"])
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=lambda s: None)
    ctl.try_n = 1
    ctl.obj = dict(x=0.15, y=0.10, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "turning"
    want = math.atan2(0.10, 0.15) - math.atan2(sp.BITE_Y, 0.15)
    assert ctl.turn[0] == 1 and math.isclose(ctl.turn[1], want, abs_tol=1e-9), (ctl.turn, want)


def test_near_accept_keeps_the_ball_in_the_own_foot_zone_and_still_drops_feet():
    """back_t2/t3 frame 1795898189.566: the ball's floor point (0.081, 0.022) lay in approach's own-foot zone and was
    dropped as a foot. In the aim near_accept keeps a round ball-wide box ahead of the toes there; a foot-sized blob
    (165 x 118 px) and a long thin fragment (18 x 61 px) in the same zone stay rejected."""
    st = dict(t=0.0, mode="walk", torque=True, gb=(0.0, 0.0, -1.0), yaw=0.0, ok=True,
              q=dict(STAND, head_pitch=0.9, neck_pitch=apc.NEAR_HEAD["neck_pitch"], head_yaw=0.0))
    u, v = KIN.ground_to_pixel(0.081, 0.022, st["q"], st["gb"], W, H)
    a = KIN.ground_to_pixel(0.081, 0.029, st["q"], st["gb"], W, H)
    b = KIN.ground_to_pixel(0.081, 0.015, st["q"], st["gb"], W, H)
    bw = int(round(abs(a[0] - b[0])))   # 14 mm on the floor
    ball = (int(round(u - bw / 2)), int(round(v - bw)), bw, bw)
    p = KIN.pixel_to_ground(ball[0] + bw / 2, ball[1] + bw, st["q"], st["gb"], W, H)
    assert abs(p[0] - 0.081) < 0.002 and abs(p[1] - 0.022) < 0.002, p
    assert p[0] < apc.OWN_FOOT_X and apc.OWN_FOOT_Y[0] < abs(p[1]) < apc.OWN_FOOT_Y[1]   # inside the own-foot zone
    base, near = apc.below_horizon(KIN, st, W, H), sp.near_accept(KIN, st, W, H)
    assert not base(*ball) and near(*ball)
    foot = (int(u - 82), int(v - 118), 165, 118)
    frag = (int(u - 9), int(v - 61), 18, 61)
    assert not near(*foot) and not near(*frag)


def test_orange_range_wraps_to_the_ball_of_the_further_look():
    """back_t2: in the further look the ball read hue 174-177, saturation 69; the old range (0, 70, 120)..(22, 255,
    255) kept 5 % of it. COLORS["orange"] wraps through red and passes such a pixel through orange_target's mask."""
    import cv2
    import orange_target
    hsv = np.zeros((40, 40, 3), np.uint8)
    hsv[10:30, 10:30] = (175, 69, 175)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert tuple(cv2.cvtColor(bgr[20:21, 20:21], cv2.COLOR_BGR2HSV)[0, 0])[0] in (174, 175, 176)
    lo, hi = sp.COLORS["orange"]
    hit = orange_target.detect(bgr, lo, hi, apc.MIN_AREA)
    assert hit is not None and hit["area"] >= 300, hit
    assert orange_target.detect(bgr, (0, 70, 120), (22, 255, 255), apc.MIN_AREA) is None   # the old range missed it


class GotoDuck(PickDuck):
    """A walker that follows slow commands (the policy line N trains): the body moves at the command as walk_wired's
    filter delivers it, times `gain`; `turn_fwd` m of forward travel per rad turned in place (0 for that policy)."""

    def __init__(self, obj, outcomes, gain=1.0, turn_fwd=0.0):
        super().__init__(obj, outcomes)
        self.gain, self.turn_fwd, self.v = gain, turn_fwd, [0.0, 0.0, 0.0]

    def advance(self, dt=0.05):
        c = self.cmd if self.cmd.get("mode") == "walk" else {}
        want = [float(c.get(k, 0) or 0) for k in ("vx", "vy", "vtheta")]
        a = 1.0 - math.exp(-dt / sp.GOTO_CMD_TAU)
        self.v = [v + a * (w - v) for v, w in zip(self.v, want)]
        vx = self.gain * self.v[0] + self.turn_fwd * abs(self.v[2])
        vy = self.gain * self.v[1]
        self.X += (vx * math.cos(self.th) - vy * math.sin(self.th)) * dt
        self.Y += (vx * math.sin(self.th) + vy * math.cos(self.th)) * dt
        self.th += self.v[2] * dt
        held, still = self.cmd, None
        if c:
            still = dict(c, vx=0.0, vy=0.0, vtheta=0.0)   # FakeDuck moves the head and the clock only
            self.cmd = still
        super().advance(dt)
        if still is not None and self.cmd is still:
            self.cmd = held


def goto_ctl(duck, x, y, **kw):
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=lambda s: None, goto=True, **kw)
    ctl.try_n = 1
    ctl.obj = dict(x=x, y=y, size=0.013, t=0.0)
    ctl.enter("align")
    return ctl


def run_goto(ctl, duck, until=60.0):
    while ctl.phase not in ("done", "failed") and duck.t < until and not duck.picks:
        ctl.step()
        duck.advance()
    return ctl


def picked_at(ctl):
    """Where the standing aim measured the ball before the bite (the fake camera reads the ball's near edge, about
    1.5 cm nearer than obj_robot(); every window in seepick is in these measured coordinates)."""
    return ctl.attempts[0]["x"], ctl.attempts[0]["y"]


def moves_sent(duck):
    return [c for _, c in duck.sent if c.get("mode") == "walk" and (c.get("vx") or c.get("vy") or c.get("vtheta"))]


def test_goto_plans_back_first_side_next_forward_last():
    ctl = goto_ctl(GotoDuck((0.14, 0.03), []), 0.14, 0.03)
    tx, ty = sp.GOTO_X, sp.BITE_Y
    assert ctl.plan_goto(0.14, 0.03) == [("fwd", tx)]
    assert ctl.plan_goto(0.06, 0.02) == [("back", tx)]
    assert ctl.plan_goto(0.095, 0.07) == [("side", ty)]
    assert ctl.plan_goto(0.06, -0.02) == [("back", tx), ("side", ty)]
    assert [k for k, _ in ctl.plan_goto(0.14, -0.03)] == ["side", "fwd"]
    assert [k for k, _ in ctl.plan_goto(0.08, 0.13)] == ["turn", "fwd"]      # further aside than a side step: turn
    kinds = ctl.plan_goto(0.05, -0.07)                                        # aside and at the toes: back, then turn
    assert [k for k, _ in kinds][:2] == ["back", "turn"]
    assert math.hypot(kinds[0][1], -0.07) >= sp.GOTO_TURN_CLEAR


def test_goto_walks_a_far_ball_into_the_window_in_one_plan_with_slow_single_commands():
    duck = GotoDuck((0.15, 0.03), ["hold"])
    ctl = run_goto(goto_ctl(duck, 0.15, 0.03), duck)
    assert len(duck.picks) == 1, (ctl.phase, [r for r in ctl.trace if r.get("why")][-3:])
    x, y = picked_at(ctl)
    assert abs(x - sp.GOTO_X) < 0.015 and abs(y - sp.BITE_Y) < 0.015, (x, y)
    for c in moves_sent(duck):
        assert sum(1 for k in ("vx", "vy", "vtheta") if c.get(k)) == 1, c
        assert abs(c.get("vx", 0)) <= sp.GOTO_VX and abs(c.get("vy", 0)) <= sp.GOTO_VY, c
        assert c["head"]["head_yaw"] == 0.0, c
    assert sum(1 for r in ctl.trace if r.get("phase") == "goto" and "why" in r) == 1   # one plan
    ends = [r for r in ctl.trace if r.get("phase") == "goto" and "left" in r]
    assert ends and all(r["inside"] and not r["timed"] for r in ends), ends


def test_goto_holds_one_head_pose_through_the_plan():
    duck = GotoDuck((0.14, -0.03), ["hold"])
    ctl = goto_ctl(duck, 0.14, -0.03)
    ctl.step()
    assert ctl.phase == "goto"
    t0 = duck.t
    run_goto(ctl, duck)
    heads = {json.dumps(c["head"], sort_keys=True) for t, c in duck.sent
             if c.get("mode") == "walk" and t >= t0 and any(r["t"] > t for r in ctl.trace if r.get("phase") == "aim")}
    assert len({json.dumps(c["head"], sort_keys=True) for c in moves_sent(duck)}) == 1, heads


def test_goto_steps_back_from_a_ball_at_the_toes_before_anything_else():
    duck = GotoDuck((0.055, 0.02), ["hold"])
    ctl = run_goto(goto_ctl(duck, 0.055, 0.02), duck)
    first = moves_sent(duck)[0]
    # a 3.5 cm step is sent slower than GOTO_VX so that its command lasts about GOTO_MIN_MOVE_S
    assert -sp.GOTO_VX <= first["vx"] <= -sp.GOTO_V_MIN and not first.get("vy") and not first.get("vtheta"), first
    # the lowest look shows the floor from about x 0.07: the step may end early on "ball not seen"; the standing aim
    # then decides, and the bite is only ever inside the window
    assert len(duck.picks) == 1 and ctl.in_window(*picked_at(ctl)), (ctl.phase, ctl.attempts)
    assert picked_at(ctl)[0] > 0.055 + 0.015, ctl.attempts


def test_goto_speed_keeps_a_short_move_about_half_a_second_long_inside_the_trained_range():
    assert sp.goto_speed(0.10, sp.GOTO_V_MIN, sp.GOTO_VX) == sp.GOTO_VX          # a long step: the usual speed
    assert abs(sp.goto_speed(0.03, sp.GOTO_V_MIN, sp.GOTO_VX) - 0.06) < 1e-9      # 3 cm in 0.5 s
    assert sp.goto_speed(0.013, sp.GOTO_V_MIN, sp.GOTO_VX) == sp.GOTO_V_MIN       # never under the trained floor
    assert abs(sp.goto_speed(math.radians(6), sp.GOTO_VTH_MIN, sp.GOTO_VTH) - math.radians(12)) < 1e-9
    assert sp.goto_speed(math.radians(3), sp.GOTO_VTH_MIN, sp.GOTO_VTH) == sp.GOTO_VTH_MIN


def test_goto_turns_on_the_imu_heading_for_a_ball_far_to_the_side():
    duck = GotoDuck((0.10, 0.14), ["hold"])
    ctl = run_goto(goto_ctl(duck, 0.10, 0.14), duck)
    sent = moves_sent(duck)
    assert sent[0].get("vtheta") == sp.GOTO_VTH and not sent[0].get("vx"), sent[0]
    turn = [r for r in ctl.trace if r.get("phase") == "goto" and r.get("kind") == "turn" and "left" in r][0]
    assert abs(turn["left"]) <= sp.GOTO_YAW_TOL and not turn["timed"], turn
    assert len(duck.picks) == 1, ctl.phase
    assert abs(ctl.attempts[0]["y"] - sp.BITE_Y) < 0.02, ctl.attempts


def test_goto_camera_corrects_a_walker_that_moves_less_than_commanded():
    """The command integral alone would stop 30 % short; frames taken with the head still pull the ball's carried
    position to where the camera sees it, so the move goes on until the ball is at its target."""
    duck = GotoDuck((0.16, 0.025), ["hold"], gain=0.7)
    ctl = run_goto(goto_ctl(duck, 0.16, 0.025), duck)
    assert len(duck.picks) == 1, ctl.phase
    assert abs(picked_at(ctl)[0] - sp.GOTO_X) < 0.015, ctl.attempts
    ends = [r for r in ctl.trace if r.get("phase") == "goto" and "left" in r]
    assert ends[0]["seen"] > 0, ends
    assert sum(1 for r in ctl.trace if r.get("phase") == "goto" and "why" in r) <= 2


def test_goto_gives_up_after_its_plans_and_never_bites_outside_the_window():
    duck = GotoDuck((0.16, 0.025), ["hold"], gain=0.0)   # a walker that does not answer slow commands (bw-s3-wh-2)
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=lambda s: None, goto=True, tries=1)
    ctl.try_n = 1
    ctl.obj = dict(x=0.16, y=0.025, size=0.013, t=0.0)
    ctl.enter("align")
    run_goto(ctl, duck, until=120.0)
    assert not duck.picks and ctl.phase == "failed", ctl.phase
    assert sum(1 for r in ctl.trace if r.get("phase") == "goto" and "why" in r) == sp.GOTO_PLANS
    assert all(r["timed"] for r in ctl.trace if r.get("phase") == "goto" and "left" in r)


def test_goto_with_no_back_does_not_step_back():
    duck = GotoDuck((0.055, 0.02), ["hold"])
    ctl = goto_ctl(duck, 0.055, 0.02, no_back=True, tries=1)
    ctl.step()
    assert ctl.phase == "failed" and "no step back" in ctl.result["why"], ctl.result
    assert not moves_sent(duck)


# --- the live toe line (DuckKin.toe_front) ----------------------------------------------------------------------------
from stand_pose import STAND_POSE  # noqa: E402  (../pi, on the path through approach): the brain's default stance


def test_toe_front_upright_gives_both_toes_within_a_centimetre():
    xl, xr = KIN.toe_front(STAND_POSE)
    assert math.isfinite(xl) and math.isfinite(xr) and abs(xl - xr) < 0.01, (xl, xr)
    assert 0.0 < max(xl, xr) < 0.08   # ahead of the trunk origin, as on the robot (0.02 to 0.07 recorded)


def test_toe_front_moves_back_when_the_trunk_leans_forward():
    up = KIN.toe_front(STAND_POSE)
    p = 0.1   # trunk pitched nose down: gravity has a forward component in the trunk frame
    lean = KIN.toe_front(STAND_POSE, (math.sin(p), 0.0, -math.cos(p)))
    assert lean[0] < up[0] - 0.005 and lean[1] < up[1] - 0.005, (up, lean)
    assert KIN.toe_front(STAND_POSE) == up   # back upright: the same line again


def test_toe_line_is_the_live_toes_and_falls_back_to_toe_x_without_a_state():
    st = dict(q=dict(STAND), gb=(0.0, 0.0, -1.0))
    assert sp.toe_line(KIN, st) == max(KIN.toe_front(STAND))
    assert sp.toe_line(KIN, None) == sp.TOE_X
    assert "脚尖前 5.0 cm" in sp.toe_text(0.08, 0.01, 0.03)


# --- --direct: bite inside the region at once, else at most two moves, never backward -------------------------------
def direct_ctl(duck, x, y, tries=1, log=lambda s: None, **kw):
    """The state after the approach's arrival: the ball kept at (x, y), the aim measures it standing."""
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=None, now=lambda: duck.t, log=log, direct=True, tries=tries, **kw)
    ctl.try_n = 1
    ctl.keep(x, y, duck.state())
    ctl.enter("aim")
    return ctl


def direct_rows(ctl):
    return [r for r in ctl.trace if r.get("phase") == "direct"]


def only_step_backs(duck):
    """Every backward command is the step back's BACK_VX (the S3 walker does not step back slower)."""
    return all(float(c.get("vx", 0) or 0) in (0.0, sp.BACK_VX) or float(c.get("vx", 0) or 0) > 0
               for _, c in duck.sent if c.get("mode") == "walk")


def no_backward(duck):
    return all(float(c.get("vx", 0) or 0) >= 0 for _, c in duck.sent if c.get("mode") == "walk")


def test_direct_implies_goto_and_no_back():
    ctl = direct_ctl(GotoDuck((0.09, 0.025), []), 0.09, 0.025)
    assert ctl.direct and ctl.goto and ctl.no_back
    assert ctl.goto_target() == sp.bite_centre()


def test_direct_inside_at_arrival_bites_with_zero_moves():
    duck = GotoDuck((0.095, 0.025), ["hold"])
    ctl = run_goto(direct_ctl(duck, 0.095, 0.025), duck)
    assert len(duck.picks) == 1 and not moves_sent(duck), (ctl.phase, direct_rows(ctl))
    rows = direct_rows(ctl)
    assert [r["decision"] for r in rows] == ["bite"] and rows[0]["inside"] and rows[0]["moves"] == 0
    assert sp.bite_inside(rows[0]["x"], rows[0]["y"])
    assert rows[0]["toe"] == sp.toe_line(KIN, duck.state())   # the trace carries the live toe line
    assert duck.picks[0]["y"] == 0.0   # the policy is told y 0 inside the region (PICK_SEND_Y)


def test_direct_outside_makes_one_move_then_bites_when_it_lands_inside():
    duck = GotoDuck((0.16, 0.025), ["hold"])
    ctl = run_goto(direct_ctl(duck, 0.16, 0.025), duck)
    rows = direct_rows(ctl)
    assert [r["decision"] for r in rows] == ["move", "bite"], rows
    assert not rows[0]["inside"] and rows[0]["move"][0] == "fwd" and "toe" in rows[0]
    assert len(duck.picks) == 1 and sp.bite_inside(*picked_at(ctl)), ctl.attempts
    assert sum(1 for r in ctl.trace if r.get("phase") == "goto" and "why" in r) == 1   # one planned move
    for c in moves_sent(duck):
        assert sum(1 for k in ("vx", "vy", "vtheta") if c.get(k)) == 1, c
    assert no_backward(duck)


def test_direct_a_ball_still_outside_after_two_moves_ends_the_try_without_a_bite():
    duck = GotoDuck((0.17, 0.025), ["hold"], gain=0.0)   # a walker that does not move for these commands
    lines = []
    ctl = direct_ctl(duck, 0.17, 0.025, log=lines.append)
    run_goto(ctl, duck, until=400.0)
    rows = direct_rows(ctl)
    decisions = [r["decision"] for r in rows]
    # moves, then a step back and moves again (Shawn 2026-11-30: "该后退就后退"), DIRECT_BACKS times, then the try ends
    assert decisions[-1] == "end" and decisions.count("end") == sp.DIRECT_BACKS + 1, decisions
    assert decisions.count("move") == sp.DIRECT_MAX_MOVES * (sp.DIRECT_BACKS + 1), decisions
    assert not duck.picks and ctl.phase == "failed", ctl.phase
    assert sum(1 for r in ctl.trace if r.get("phase") == "back" and "why" in r) == sp.DIRECT_BACKS
    assert any("太远" in s and "咬合区" in s and "脚尖前" in s for s in lines), lines
    assert only_step_backs(duck)


def test_direct_a_ball_nearer_than_the_region_is_stepped_back_from():
    duck = GotoDuck((0.05, 0.02), ["hold"])
    ctl = direct_ctl(duck, 0.05, 0.02)
    ctl.obj = dict(x=0.045, y=0.02, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "back" and not duck.picks, (ctl.phase, ctl.result)
    assert direct_rows(ctl)[-1]["decision"] == "end" and ctl.backs == 1
    assert abs(ctl.back_to - sp.direct_back_x(ctl.press_table)) < 1e-9


def test_direct_side_offset_is_one_sideways_move():
    duck = GotoDuck((0.10, -0.035), ["hold"])
    ctl = run_goto(direct_ctl(duck, 0.10, -0.035), duck)
    rows = direct_rows(ctl)
    assert rows[0]["decision"] == "move" and rows[0]["move"][0] == "side", rows
    assert len(duck.picks) == 1 and sp.bite_inside(*picked_at(ctl)), (rows, ctl.attempts)
    assert no_backward(duck)


# --- --stop-near: the walk carries the ball to the bite centre ---------------------------------------------------------
def near_drive(duck, max_s=60.0, **kw):
    ctl = apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                       now=lambda: duck.t, log=lambda s: None, **kw)
    while ctl.phase not in ("done", "failed") and duck.t < max_s:
        duck.advance()
        ctl.step()
    return ctl


class SmallBallDuck(PickDuck):
    """The fake camera with the real ball's size: its near edge 0.7 cm nearer than its centre (FakeDuck's is 2 cm, which
    at the bite centre puts the near edge under the lowest look, x 0.07)."""
    R = 0.007

    def detect(self, frame, accept=None):
        x, y = self.obj_robot()
        r = math.hypot(x, y)
        bx, by = x * (r - self.R) / r, y * (r - self.R) / r
        uv = KIN.ground_to_pixel(bx, by, self.q, (0.0, 0.0, -1.0))
        if self.in_beak or uv is None or not (0 <= uv[0] < W and 0 <= uv[1] < H):
            return None
        a = KIN.ground_to_pixel(bx, by - self.R, self.q, (0.0, 0.0, -1.0))
        b = KIN.ground_to_pixel(bx, by + self.R, self.q, (0.0, 0.0, -1.0))
        s = max(4, int(round(abs(a[0] - b[0]))))
        box = (int(uv[0] - s / 2), int(uv[1] - s), s, s)
        if accept is not None and not accept(*box):
            return None
        return dict(cx=uv[0], cy=uv[1] - s / 2, base_cx=uv[0], bbox=box, area=s * s)


def test_stop_near_walk_stops_at_the_bite_centre_and_steers_to_bite_y():
    duck = SmallBallDuck((0.6, -0.05), [])   # FakeDuck's walker: V_REAL with the onset, coasting when a walk stops
    duck.coast_m = apc.NEAR_COAST_M
    ctl = near_drive(duck, obj_radius=SmallBallDuck.R, **sp.near_stop_kw(True))
    assert ctl.result["ok"], ctl.result
    x, y = duck.obj_robot()
    assert abs(x - sp.NEAR_STOP[0]) < 0.02 and abs(y - sp.NEAR_STOP[1]) < 0.015, (x, y, ctl.result)
    # the walk looked lower than the default ceiling near the ball
    assert any(c.get("vx") and c.get("head", {}).get("head_pitch", 0) > apc.HEAD_PITCH_WALK[1] for _, c in duck.sent)
    # the standing measure kept the ball inside approach's own-foot zone (near_accept ahead of the toe line)
    assert ctl.result["x"] < 0.105, ctl.result


def test_stop_near_without_a_sighting_at_the_stop_hands_over_unmeasured():
    """The bite centre (0.087, 0.025) lies in approach's own-foot zone: without stand_accept the standing measure drops
    the ball there. With stop_near that is never "lost at the feet": the walk ends arrived with no measurement
    (NEAR_UNSEEN) and its estimate, for seepick's aim and sweep."""
    duck = SmallBallDuck((0.6, -0.05), [])
    duck.coast_m = apc.NEAR_COAST_M
    ctl = near_drive(duck, obj_radius=SmallBallDuck.R, stop_near=sp.NEAR_STOP)
    assert ctl.result["ok"] and ctl.result["why"] == apc.NEAR_UNSEEN and ctl.result["x"] is None, ctl.result
    assert ctl.est is not None and math.hypot(*ctl.est) < apc.NEAR_BLIND_R
    assert not any(c.get("vx", 0) < 0 for _, c in duck.sent)


def test_without_stop_near_the_walk_stops_where_it_did():
    duck = SmallBallDuck((0.6, -0.05), [])
    duck.coast_m = apc.NEAR_COAST_M
    ctl = near_drive(duck, obj_radius=SmallBallDuck.R)
    assert ctl.result["ok"], ctl.result
    x, _ = duck.obj_robot()
    assert x > sp.NEAR_STOP[0] + 0.02, x
    assert all(c.get("head", {}).get("head_pitch", 0) <= apc.HEAD_PITCH_WALK[1] + 1e-9 for _, c in duck.sent if c.get("vx"))


# --- 2026-11-28 standing view (CURRENT-STATE camera_floor_view_standing): no blind zone at the feet, one look ~10 cm ------

class NowViewDuck(SmallBallDuck):
    """The fake camera with the robot's standing view of 2026-11-28: with the neck commanded down the neck reads -0.49
    and the head reads AIM_HEAD_READ_OFF above its command, up to AIM_HEAD_READ_MAX (the measured readings). Through
    duck_kin the lowest look then shows the floor from behind the toes to about x 0.07, and each look about 10 cm,
    like the measured stretches."""

    def advance(self, dt=0.05):
        super().advance(dt)
        c = self.cmd
        head = (c.get("head") or {}) if c.get("mode") == "walk" else {}
        if float(head.get("neck_pitch", STAND_NECK)) <= -0.5:
            self.q["neck_pitch"] = -0.49
            self.q["head_pitch"] = min(float(head.get("head_pitch", STAND_NECK)) + sp.AIM_HEAD_READ_OFF,
                                       sp.AIM_HEAD_READ_MAX)


STAND_NECK = 0.3497


def look_floor(duck):
    """The floor stretch (near, far) along the picture's centre line for the fake's joints now."""
    q, gb = duck.q, (0.0, 0.0, -1.0)
    near, far = (KIN.pixel_to_ground(W / 2, v, q, gb, W, H) for v in (H - 1, 0))
    return near[0], far[0]


def now_view_aim(ball, est, outcomes=("hold",), **kw):
    """SeePick standing after an arrival with no sighting: the ball at `ball`, the remembered estimate `est`."""
    duck = NowViewDuck(ball, list(outcomes))
    stub = lambda: type("A", (), {"phase": "search", "step": lambda s: None})()   # noqa: E731
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=stub, tries=1, now=lambda: duck.t, log=lambda s: None, **kw)
    ctl.try_n = 1
    ctl.keep(est[0], est[1], duck.state())
    ctl.enter("aim", "test: arrived without a sighting")
    return duck, ctl


def run_aim(duck, ctl, until=60.0, stop=("done", "failed")):
    while ctl.phase not in stop and duck.t < until:
        ctl.step()
        duck.advance()


def sweep_found(ctl):
    """The first measurement taken in a sweep look, or None."""
    in_sweep = False
    for r in ctl.trace:
        if "sweep look" in r.get("why", ""):
            in_sweep = True
        if in_sweep and "meas" in r and r["phase"] == "aim":
            return r["meas"]
        if r.get("phase") == "align" and "meas" not in r:
            in_sweep = False
    return None


def test_the_sweep_covers_the_floor_from_behind_the_toes_to_the_far_end():
    """The look list comes from the fact's stretches: lowest look -0.042..0.068, then ~10.5 cm looks overlapping 1 cm."""
    xs = sp.SWEEP_XS
    assert xs[0] == sp.LOWEST_LOOK_X[1] and len(xs) == 3, xs
    edges = [(sp.LOWEST_LOOK_X[0], sp.LOWEST_LOOK_X[2])] + [(m - sp.LOOK_DEPTH_M / 2, m + sp.LOOK_DEPTH_M / 2) for m in xs[1:]]
    assert edges[0][0] < 0.0 and edges[-1][1] >= sp.SWEEP_FAR_X, edges
    assert all(b[0] < a[1] for a, b in zip(edges, edges[1:])), edges   # no gap between neighbours
    # from the estimate outward: the look holding the estimate first, then nearer and further by distance
    assert sp.sweep_looks(0.153) == [xs[1], xs[2], xs[0]]
    assert sp.sweep_looks(0.03) == [xs[0], xs[1], xs[2]]
    assert sp.sweep_looks(0.03, skip_x=0.03) == [xs[1], xs[2]]


def test_now_view_fake_matches_the_measured_lowest_look():
    """The fake used below: the lowest look starts behind the toes and ends short of the bite centre."""
    duck = NowViewDuck((0.5, 0.0), [])
    duck.send({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0, "head": dict(apc.NEAR_HEAD)})
    duck.advance()
    near, far = look_floor(duck)
    assert near < 0.0 and 0.05 < far < sp.SPOT[0], (near, far)


def test_a_ball_at_0045_missed_by_the_first_look_is_found_by_the_sweep_with_no_step_back():
    """e2eb_a1 the other way round: the estimate says 0.153, the ball lies at x 0.045. The first look misses it; the
    sweep finds it in the lowest look. --direct: nearer than the bite region ends the try with the Chinese line; no
    backward command at any time, no "lost at the feet"."""
    for kw in (dict(direct=True), dict(no_back=True)):
        duck, ctl = now_view_aim((0.045, 0.0), (0.153, 0.0), **kw)
        logs = []
        ctl.log = logs.append
        run_aim(duck, ctl)
        m = sweep_found(ctl)
        assert m is not None and abs(m["x"] - 0.045) < 0.015, (kw, m, [r.get("why") for r in ctl.trace])
        assert not any("lost at the feet" in r.get("why", "") for r in ctl.trace), kw
        if kw.get("direct"):   # 2026-11-30: too near steps back (BACK_VX) after the measurement, never before it
            assert any("不后退就挪不进咬合区" in s and "后退重来" in s for s in logs), logs[-5:]
            assert all(c["vx"] == sp.BACK_VX for c in back_cmds(duck)), back_cmds(duck)[:2]
        else:
            assert not back_cmds(duck), (kw, back_cmds(duck)[:2])
            assert "back" not in [r.get("phase") for r in ctl.trace if "meas" not in r], kw
            assert not duck.picks and ctl.phase == "failed", (kw, ctl.result)


def test_a_ball_at_015_after_a_lowest_first_look_is_found_by_the_sweep():
    """The estimate is at the toes, so the first look is the lowest one (to about x 0.07); the ball lies at x 0.15.
    The sweep's next look finds it. In --direct no backward command follows (it moves forward toward the region)."""
    for kw in (dict(), dict(direct=True)):
        duck, ctl = now_view_aim((0.15, 0.0), (0.03, 0.0), **kw)
        ctl.step()
        duck.advance()
        assert ctl.head["head_pitch"] == apc.NEAR_HEAD["head_pitch"], ctl.head   # the first look is the lowest
        run_aim(duck, ctl)
        m = sweep_found(ctl)
        assert m is not None and abs(m["x"] - 0.15) < 0.02, (kw, m, [r.get("why") for r in ctl.trace])
        if kw.get("direct"):
            assert not back_cmds(duck), back_cmds(duck)[:2]


def test_direct_backward_commands_are_only_step_backs_in_these_cases():
    for ball, est in (((0.045, 0.0), (0.153, 0.0)), ((0.15, 0.0), (0.03, 0.0)), ((0.09, 0.02), (0.21, 0.02)),
                      ((0.03, 0.0), (0.12, 0.0))):
        duck, ctl = now_view_aim(ball, est, direct=True)
        run_aim(duck, ctl)
        assert only_step_backs(duck), (ball, est)


def test_without_flags_a_ball_the_sweep_finds_inside_the_window_is_picked_with_no_step_back():
    duck, ctl = now_view_aim((0.09, 0.02), (0.21, 0.02))
    run_aim(duck, ctl, stop=("done", "failed", "verify", "hold"))
    m = sweep_found(ctl)
    assert m is not None and ctl.in_window(m["x"], m["y"]), (m, [r.get("why") for r in ctl.trace])
    assert len(duck.picks) == 1 and abs(duck.picks[0]["x"] - 0.09) < 0.015, duck.picks
    assert not back_cmds(duck), back_cmds(duck)[:2]


def test_without_flags_a_step_back_only_follows_a_measurement_nearer_than_the_window():
    """The old reason to retreat stays: a ball the camera measured nearer than the pick window. Missed by the first
    look (estimate 0.10, ball 0.04), found by the sweep, then one step back and a pick."""
    duck, ctl = now_view_aim((0.04, 0.0), (0.10, 0.0))
    run_aim(duck, ctl, stop=("done", "failed", "verify", "hold"))
    m = sweep_found(ctl)
    assert m is not None and m["x"] < sp.SPOT[0] - sp.PICK_WIN, m
    t_meas = next(r["t"] for r in ctl.trace if r.get("meas") is m)
    backs = [t for t, c in duck.sent if c.get("vx", 0) < 0]
    assert backs and min(backs) >= round(t_meas, 2) - 1e-9, (backs[:2], t_meas)
    assert len(duck.picks) == 1, (ctl.result, [r.get("why") for r in ctl.trace])


def test_a_walk_lost_at_the_feet_with_the_measured_view_finds_the_ball_without_a_step_back():
    """The default walk coasts the ball to x ~0.05 and its stop look does not show it (LOST_AT_FEET), or the near pose
    does; either way seepick finds it standing and never steps back unseen."""
    duck = NowViewDuck((0.6, 0.0), ["hold"])
    duck.coast_m = 0.09
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=real_approach(duck), tries=1, now=lambda: duck.t, log=lambda s: None, no_back=True)
    run_aim(duck, ctl)
    assert not back_cmds(duck)
    assert any("meas" in r and r["phase"] == "aim" for r in ctl.trace), [r.get("why") for r in ctl.trace]


# --- --press: the direct flow's moves are the walker's own presses ----------------------------------------------------
class PressDuck(GotoDuck):
    """bw-s3-wh-2 as N0 read it: no step under 0.2 m/s or 0.25 rad/s; at vx 0.25 it walks 0.35 of the command
    (a 1.0 s press ends 8.75 cm ahead), turns in place at the commanded rate."""

    def advance(self, dt=0.05):
        c = self.cmd
        if c.get("mode") == "walk" and (abs(float(c.get("vx", 0) or 0)) < 0.2 and abs(float(c.get("vy", 0) or 0)) < 0.2
                                        and abs(float(c.get("vtheta", 0) or 0)) < 0.25):
            self.cmd = dict(c, vx=0.0, vy=0.0, vtheta=0.0)
        self.gain = 0.35
        super().advance(dt)
        if self.cmd is not c and self.cmd.get("mode") == c.get("mode") == "walk":
            self.cmd = c


PRESS_TABLE = dict(source="test duck", fwd=[[0.6, 0.0525], [1.0, 0.0875], [1.5, 0.13125]])


def press_ctl(duck, x, y, **kw):
    return direct_ctl(duck, x, y, press=True, press_table=PRESS_TABLE, **kw)


def press_rows(ctl):
    return [r for r in ctl.trace if r.get("phase") == "press" and "kind" in r]


def test_press_table_arithmetic():
    t = sp.PRESS_TABLE_SIM
    assert sp.press_seconds(0.088, t) == 1.0 and sp.press_seconds(0.0446, t) == 0.6
    assert sp.press_seconds(0.02, t) == sp.PRESS_S[0]            # the shortest press lands within PRESS_LAND_TOL
    assert sp.press_seconds(0.012, t) is None                    # a gap under the shortest press: no press
    assert sp.press_seconds(0.30, t) == sp.PRESS_S[1]            # further than the longest press: the longest, then measure
    assert abs(sp.press_distance(1.25, t) - (0.088 + 0.1327) / 2) < 1e-9


def test_press_table_is_read_from_a_robot_slow_moves_result(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps(dict(press=dict(table=[[1.0, 0.11], [0.6, 0.06]]))))
    t = sp.load_press_table(str(f))
    assert t["fwd"] == [[0.6, 0.06], [1.0, 0.11]] and "robot_slow_moves" in t["source"]
    f.write_text(json.dumps(dict(source="x", fwd=[[0.6, 0.06]])))
    try:
        sp.load_press_table(str(f))
    except ValueError:
        pass
    else:
        raise AssertionError("a one-row table was accepted")


def test_the_slow_goto_moves_do_nothing_on_a_walker_that_does_not_step_slowly():
    """The defect --press answers: --direct's moves command 0.08 m/s, and this walker stands still under 0.2."""
    duck = PressDuck((0.175, 0.025), ["hold"])
    ctl = run_goto(direct_ctl(duck, 0.16, 0.025), duck)
    assert not duck.picks
    fwd = [c for c in moves_sent(duck) if (c.get("vx") or 0) >= 0]
    assert fwd and all(abs(c.get("vx") or 0) < 0.2 for c in fwd)


def test_press_one_forward_press_brings_the_ball_in_and_bites():
    duck = PressDuck((0.205, 0.025), ["hold"])
    ctl = run_goto(press_ctl(duck, 0.19, 0.025), duck)
    rows = press_rows(ctl)
    assert [r["kind"] for r in rows] == ["fwd"], (ctl.phase, direct_rows(ctl))
    assert len(duck.picks) == 1 and sp.bite_inside(*picked_at(ctl)), ctl.attempts
    mv = moves_sent(duck)
    assert mv and all(c["vx"] == sp.PRESS_VX and not c.get("vy") and not c.get("vtheta") for c in mv)
    # walked with the head at the walk default, and every moving command is bounded by for_s
    assert all(c["head"] == sp.HB_HEAD and 0 < c["for_s"] <= sp.ap.CMD_FOR_S for c in mv)


def test_press_a_ball_off_to_the_side_is_turned_to_then_pressed_to():
    duck = PressDuck((0.20, -0.07), ["hold"])
    ctl = run_goto(press_ctl(duck, 0.185, -0.07), duck)
    rows = press_rows(ctl)
    assert [r["kind"] for r in rows] == ["turn", "fwd"], (ctl.phase, direct_rows(ctl), rows)
    assert rows[0]["turned_deg"] < -15
    assert len(duck.picks) == 1 and sp.bite_inside(*picked_at(ctl)), ctl.attempts
    assert all(abs(c.get("vtheta") or 0) in (0.0, sp.PRESS_VTH) and (c.get("vx") or 0) in (0.0, sp.PRESS_VX)
               for c in moves_sent(duck))


def test_press_a_gap_under_the_shortest_press_steps_back_then_presses_in():
    duck = PressDuck((0.122, 0.025), ["hold"])
    lines = []
    ctl = run_goto(press_ctl(duck, 0.107, 0.025, log=lines.append), duck)
    assert any("没有这么短的一步" in s and "后退重来" in s for s in lines), lines
    assert [c["vx"] for c in moves_sent(duck) if c["vx"] < 0] and only_step_backs(duck)
    assert any(c["vx"] == sp.PRESS_VX for c in moves_sent(duck))


def test_press_never_sends_a_slow_command_and_backs_only_by_step_backs():
    for ball in ((0.205, 0.025), (0.20, -0.07), (0.07, 0.02), (0.24, 0.06)):
        duck = PressDuck(ball, ["hold"])
        run_goto(press_ctl(duck, ball[0] - 0.015, ball[1]), duck)
        for c in moves_sent(duck):
            assert (c.get("vx") or 0) in (0.0, sp.PRESS_VX, sp.BACK_VX) and not c.get("vy"), c
            assert abs(c.get("vtheta") or 0) in (0.0, sp.PRESS_VTH), c


def test_the_look_down_is_ramped_and_raising_is_not():
    duck = PressDuck((0.205, 0.025), ["hold"])
    ctl = run_goto(press_ctl(duck, 0.19, 0.025), duck)
    heads = [(t, c["head"]) for t, c in duck.sent if c.get("mode") == "walk" and "neck_pitch" in (c.get("head") or {})]
    down = [(b["neck_pitch"] - a["neck_pitch"], tb - ta) for (ta, a), (tb, b) in zip(heads, heads[1:])
            if b["neck_pitch"] < a["neck_pitch"]]
    assert down and all(-d <= sp.HEAD_LOWER_RATE * max(dt, 0.05) + 1e-6 for d, dt in down)
    assert min(h["neck_pitch"] for _, h in heads) <= sp.ap.NEAR_HEAD["neck_pitch"] + 1e-6   # the look-down is reached
    low, home = dict(neck_pitch=-0.75, head_pitch=1.45, head_yaw=0.0), dict(sp.HB_HEAD)
    assert sp.ramp_lower(low, home, 0.05) == home                # raising goes out in one write
    assert sp.ramp_lower(dict(neck_pitch=0.35, head_pitch=0.35), dict(neck_pitch=-0.75, head_pitch=1.45, head_yaw=0.3),
                         0.05) == dict(neck_pitch=0.295, head_pitch=0.405, head_yaw=0.3)


def test_after_a_pick_the_next_look_down_is_ramped_from_the_joints_as_they_read():
    duck = PressDuck((0.103, 0.025), ["miss", "hold"])
    ctl = press_ctl(duck, 0.088, 0.025, tries=2)
    while ctl.phase not in ("done", "failed") and duck.t < 60.0 and len(duck.picks) < 2:
        ctl.step()
        duck.advance()
    assert len(duck.picks) == 2, (ctl.phase, ctl.result)
    t_pick = duck.picks[0][0] if isinstance(duck.picks[0], (tuple, list)) else None
    walk = [(t, c["head"]["neck_pitch"]) for t, c in duck.sent
            if c.get("mode") == "walk" and "neck_pitch" in (c.get("head") or {})]
    steps = [abs(b - a) for (ta, a), (tb, b) in zip(walk, walk[1:]) if b < a]
    assert steps and max(steps) <= sp.HEAD_LOWER_RATE * 0.1 + 1e-6, max(steps)   # no one-write drop, before or after the pick


def test_a_head_write_without_a_neck_does_not_let_the_next_look_down_jump():
    """The approach's walking head names no neck; the next look-down is ramped from the neck as it reads."""
    duck = PressDuck((0.205, 0.025), ["hold"])
    ctl = press_ctl(duck, 0.19, 0.025)
    walk = {"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0}
    ctl.send_fn(dict(walk, head={"head_pitch": 0.5, "head_yaw": 0.0}))
    duck.advance()
    neck0 = duck.state()["q"]["neck_pitch"]
    ctl.send_fn(dict(walk, head=dict(sp.ap.NEAR_HEAD)))
    sent = duck.sent[-1][1]["head"]["neck_pitch"]
    assert neck0 - sent <= sp.HEAD_LOWER_RATE * sp.HEAD_RAMP_DT_MAX + 1e-6 and sent > sp.ap.NEAR_HEAD["neck_pitch"] + 0.5
    assert ctl.head_lowering()


def test_close_pass_without_leg_motion_reports_stall_and_changes_the_next_plan():
    # 2026-11-30, 00:29:43: 0.244 s of a requested 1.5 s pass, no leg onset, yaw -1.25 deg.
    duck = PressDuck((0.035, 0.006), ["hold"])
    lines = []
    ctl = press_ctl(duck, 0.035, 0.006, log=lines.append)
    ctl.localizer = object()
    ctl.fused_position = lambda st: (0.029, 0.007)
    ctl.no_direct_back = True
    ctl.head = dict(sp.HB_HEAD)
    ctl.pr = dict(seg=("past", 1.5, -sp.GOTO_VTH_MIN), sub="post", t_sub=0.0, yaw0=0.0,
                  ball=(0.035, 0.006), started_at=None, moved_s=0.244)
    ctl.p_press(dict(yaw=math.radians(-1.25)), sp.PRESS_POST_S)
    row = press_rows(ctl)[0]
    assert row["outcome"] == "no leg motion detected" and not row["motion_started"]
    assert "no leg motion detected" in "\n".join(lines) and ctl.phase == "aim"
    assert ctl.plan_press(0.034, 0.007) is None  # next aim measured essentially the same ball
    assert ctl.plan_press(0.057, 0.007)[0] == "past"  # different placement still uses the pass


def test_turn_outcome_uses_settled_heading_and_preserves_signed_direction():
    planned = math.radians(16.5)
    assert sp.press_readback("turn", planned, 5.08, True) == "heading missed"
    assert sp.press_readback("turn", planned, -16.5, True) == "heading missed"
    assert sp.press_readback("turn", -planned, -15.0, True) == "heading reached"
    assert sp.press_readback("fwd", 0.4, 14.2, True) == "leg motion detected; travel unverified"


def test_a_turn_press_ignores_a_heading_that_jumps_and_ends_on_its_time_limit_if_the_heading_stalls():
    duck = PressDuck((0.20, -0.07), ["hold"])
    ctl = press_ctl(duck, 0.185, -0.07)
    real_state, frozen = duck.state, {}

    def stalled():
        s = real_state()
        if ctl.phase == "press" and ctl.pr and ctl.pr["sub"] == "move":
            s = dict(s, yaw=frozen.setdefault("yaw", s["yaw"]))   # the IMU heading stops changing during the turn
        return s
    ctl.state_fn = stalled
    t_move = None
    while ctl.phase not in ("done", "failed") and duck.t < 40.0 and not press_rows(ctl):
        if ctl.phase == "press" and ctl.pr["sub"] == "move" and t_move is None:
            t_move = duck.t
        ctl.step()
        duck.advance()
    row = press_rows(ctl)[0]
    limit = abs(row["planned"]) / sp.PRESS_TURN_REAL * 1.3 + 1.0
    assert row["kind"] == "turn" and row["moved_s"] <= limit + 0.1, (row, limit)
    # a single row that reads heading 0.0 does not end or reverse the turn
    duck2 = PressDuck((0.20, -0.07), ["hold"])
    ctl2 = press_ctl(duck2, 0.185, -0.07)
    real2, n = duck2.state, {"k": 0}

    def one_bad():
        s = real2()
        if ctl2.phase == "press" and ctl2.pr and ctl2.pr["sub"] == "move":
            n["k"] += 1
            if n["k"] == 5:
                s = dict(s, yaw=s["yaw"] + 2.0)
        return s
    ctl2.state_fn = one_bad
    run_goto(ctl2, duck2)
    rows = press_rows(ctl2)
    assert rows[0]["kind"] == "turn" and abs(rows[0]["turned_deg"] - math.degrees(rows[0]["planned"])) < 8, rows[0]


# --- the pictures behind the measurements (FrameLog; fetch problems F07 / F14) ---------------------------------------
def run_frames(duck, frames, max_s=120.0):
    ctl = sp.SeePick(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(), duck.send, duck.detect,
                     make_approach=lambda: apc.Approach(KIN, lambda: duck.frame, duck.state, lambda t: duck.state(),
                                                        duck.send, duck.detect, now=lambda: duck.t, log=lambda s: None),
                     now=lambda: duck.t, log=lambda s: None, frames=frames)
    while ctl.phase not in ("done", "failed") and duck.t < max_s:
        ctl.step()
        duck.advance()
    return ctl


def index_rows(fl):
    return [json.loads(ln) for ln in (fl.dir / "index.jsonl").read_text().splitlines() if ln.strip()]


def test_every_sighting_the_bite_and_the_result_are_kept_as_pictures(tmp_path):
    fl = sp.FrameLog(tmp_path / "pick-frames", stamp="run1")
    ctl = run_frames(PickDuck((0.5, -0.04), ["miss", "hold"]), fl)
    fl.close()
    assert ctl.result["ok"], ctl.result
    rows = index_rows(fl)
    sights = [r for r in rows if r["kind"] == "sighting"]
    acc = [r for r in sights if r["accepted"]]
    assert len(acc) >= sp.AIM_MIN_FRAMES * 2   # two aims, each measured from at least AIM_MIN_FRAMES frames
    measured = [r["meas"]["frame"] for r in ctl.trace if "meas" in r]
    assert sorted(r["frame"] for r in acc) == sorted(measured)   # one accepted line per measurement, same frame ids
    for r in acc:
        assert r["why"] is None and len(r["bbox"]) == 4 and set(r["head"]) == set(sp.FRAME_HEAD_KEYS)
        assert isinstance(r["x"], float) and isinstance(r["y"], float) and r["phase"] and r["t_cap"] <= r["t"]
        data = (fl.dir / r["file"]).read_bytes()
        assert data[:2] == b"\xff\xd8"
    assert all(r["why"] for r in sights if not r["accepted"])
    assert [r["kind"] for r in rows if r["kind"] != "sighting"] == ["bite", "result", "bite", "result"]
    assert [r["held"] for r in rows if r["kind"] == "result"] == [False, True]
    assert all((fl.dir / r["file"]).exists() for r in rows if r["kind"] != "sighting")
    assert fl.failed == 0 and fl.saved == len({r["frame"] for r in rows if r.get("file")})
    assert "saved" in fl.summary() and str(fl.dir) in fl.summary()
    assert str(tmp_path) in str(fl.dir)


def test_decisions_are_the_same_with_pictures_on_or_off(tmp_path):
    def one(frames):
        duck = PickDuck((0.5, -0.04), ["miss", ("slip", 2.0), "hold"])
        ctl = run_frames(duck, frames)
        return duck, ctl
    d_off, c_off = one(None)
    fl = sp.FrameLog(tmp_path, stamp="on")
    d_on, c_on = one(fl)
    assert fl.saved > 0
    assert c_on.result == c_off.result
    assert d_on.picks == d_off.picks and d_on.t == d_off.t
    assert json.dumps(c_on.trace, default=float) == json.dumps(c_off.trace, default=float)


def test_a_save_that_raises_never_stops_the_pick(tmp_path, monkeypatch):
    class Broken:
        failed = 0

        def sighting(self, *a, **k):
            raise OSError("disk full")

        def event(self, *a, **k):
            raise PermissionError("no")
    c_off = run(PickDuck((0.5, -0.04), ["hold"]))
    br = Broken()
    c_br = run_frames(PickDuck((0.5, -0.04), ["hold"]), br)
    assert c_br.result == c_off.result and br.failed > 0
    # a real FrameLog whose encoder fails, and one whose folder cannot be made: counted, never raised
    fl = sp.FrameLog(tmp_path / "a", stamp="r")
    monkeypatch.setattr(fl, "_jpeg", lambda frame: (_ for _ in ()).throw(OSError("No space left on device")))
    c_fl = run_frames(PickDuck((0.5, -0.04), ["hold"]), fl)
    assert c_fl.result == c_off.result and fl.saved == 0 and fl.failed > 0
    assert "0 saved" in fl.summary()
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    off = sp.FrameLog(blocker, stamp="r")
    c_off2 = run_frames(PickDuck((0.5, -0.04), ["hold"]), off)
    assert c_off2.result == c_off.result and off.why_off and off.failed > 0 and "off" in off.summary()
    # a missing frame at the bite is counted
    duck = PickDuck((0.5, -0.04), ["hold"])
    fl2 = sp.FrameLog(tmp_path / "b", stamp="r")
    ctl = run_frames(duck, fl2)
    fails = fl2.failed
    ctl.latest_frame = lambda: None
    ctl.frame_event("bite")
    assert fl2.failed == fails + 1


def test_the_size_cap_removes_the_oldest_run_folders(tmp_path):
    root = tmp_path / "pick-frames"
    for i, name in enumerate(["old", "mid", "new"]):
        d = root / name
        d.mkdir(parents=True)
        (d / "sight_1.jpg").write_bytes(b"\xff\xd8" + b"0" * 1000)
        (d / "index.jsonl").write_text("{}\n")
        os.utime(d, (1000 + i * 100, 1000 + i * 100))
    keep_out = tmp_path / "outside.jpg"   # beside the tree: never touched
    keep_out.write_bytes(b"x")
    # cap 2600 B with 500 B left for this run: the three old runs (about 1003 B each) must come down to two
    fl = sp.FrameLog(root, stamp="now", cap_bytes=2600, run_bytes=500)
    assert [p.name for p in fl.removed] == ["old"]
    assert not (root / "old").exists() and (root / "mid").exists() and (root / "new").exists() and fl.dir.exists()
    assert keep_out.exists()
    # this run stops writing at its own share; the tree stays under the cap
    big = np.full((H, W, 3), 0, np.uint8)
    big[::2, ::3] = 255   # a picture that does not compress to nothing
    for k in range(50):
        fl.event("bite", (big, 0.0, k), 0.0, 1.0)
    fl.close()
    total = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    assert fl.bytes <= 500 and total <= 2600, (fl.bytes, total)


def test_the_learned_detector_alone_decides_a_standing_box_and_the_colour_filter_does_not():
    """Shawn 2026-11-28: near the ball the learned detector decides, no position rule on top of it."""
    alone = lambda f, accept=None, ctx=None, late_ok=True: None   # noqa: E731
    alone.late_always, alone.pending = True, False
    both = lambda f, accept=None, ctx=None, late_ok=True: None    # noqa: E731
    both.pending = False
    assert sp.learned_decides(alone, "aim")
    assert not sp.learned_decides(alone, "pick")     # the body moves in the bite: a blurred frame may box a foot
    assert not sp.learned_decides(both, "aim")       # colour boxes keep the rule behind the toe line
    assert not sp.learned_decides(lambda f, accept=None: None, "aim")


# --- --walk-to: walk to the bite place and bite; no fine moves (Shawn 2026-11-30) ------------------------------------
def test_walk_to_bites_a_ball_near_the_region_without_moving():
    duck = GotoDuck((0.105, 0.03), ["hold"])
    ctl = direct_ctl(duck, 0.105, 0.03)
    ctl.walk_to = True
    run_goto(ctl, duck)
    assert len(duck.picks) == 1 and not moves_sent(duck), (ctl.phase, direct_rows(ctl))


def test_walk_to_steps_back_from_a_too_near_ball_then_walks_again():
    duck = GotoDuck((0.04, 0.02), ["hold"])
    lines = []
    ctl = direct_ctl(duck, 0.04, 0.02, log=lines.append, tries=2)
    ctl.walk_to = True
    ctl.obj = dict(x=0.04, y=0.02, size=0.013, t=0.0)
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "back" and ctl.back_to == sp.WALK_TO_BACK_X, ctl.phase
    assert any("后退" in s for s in lines)


def test_walk_to_never_makes_a_fine_move():
    for ball in ((0.13, 0.07), (0.16, 0.025), (0.10, -0.04)):
        duck = GotoDuck(ball, ["hold"])
        ctl = direct_ctl(duck, *ball)
        ctl.walk_to = True
        ctl.obj = dict(x=ball[0], y=ball[1], size=0.013, t=0.0)
        ctl.enter("align")
        ctl.step()
        assert ctl.phase in ("back", "approach", "pick", "failed"), (ball, ctl.phase)
        assert not any(r.get("decision") == "move" for r in direct_rows(ctl)), ball


def test_walk_to_step_back_is_one_continuous_back_then_a_new_approach():
    duck = GotoDuck((0.04, 0.02), ["hold"])
    ctl = direct_ctl(duck, 0.04, 0.02, tries=3)
    ctl.walk_to = True
    approaches = []
    ctl.make_approach = lambda: approaches.append(1) or type("A", (), {"phase": "search", "step": lambda s: None,
                                                                         "trace": [], "result": {}})()
    ctl.obj = dict(x=0.04, y=0.02, size=0.013, t=0.0)
    ctl.est_now = lambda st: (0.30, 0.02)      # the fused estimate says the ball is far enough
    ctl.enter("align")
    ctl.step()
    assert ctl.phase == "back"
    duck.advance()
    ctl.step()
    assert ctl.phase == "approach" and approaches, ctl.phase
    assert not any(r.get("phase") == "aim" and "sweep" in (r.get("why") or "") for r in ctl.trace)
