"""walk_wired.py on a 2S pack, end to end with the real Brain and policies: a fake servo link (goals become present
positions, Alert bit on every packet), an upright IMU and a simulated clock. No hardware.

  ~/.venvs/microduck-walk/bin/python -m unittest test_walk_wired_battery -v
"""
import collections
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pi"))
import walk_wired as ww  # noqa: E402
from test_battery import World  # noqa: E402
from walk_brain import IMU_MOUNT_QUAT, MOUNT_FIX, STAND, qmul, to_model, to_tick  # noqa: E402
from dxl_fast import _packet  # noqa: E402

IDS = ww.IDS


def conj(q):
    return (q[0], -q[1], -q[2], -q[3])


UPRIGHT_SENSOR_QUAT = qmul(qmul((1.0, 0.0, 0.0, 0.0), conj(IMU_MOUNT_QUAT)), conj(MOUNT_FIX))


class Done(Exception):
    pass


class FakeClock:
    def __init__(self, world, profile, end, hooks=()):
        self.t, self.world, self.profile, self.end, self.hooks = 0.0, world, profile, end, list(hooks)

    def perf_counter(self):
        return self.t

    def time(self):
        return 1e9 + self.t

    def sleep(self, s):
        self.t += max(s, 0.0)
        self.world.set_all(144, 2, self.profile(self.t))
        while self.hooks and self.t >= self.hooks[0][0]:
            self.hooks.pop(0)[1]()
        if self.t >= self.end:
            raise Done


def make_link(world, clock, reads):
    class FakeLink:
        """sync_read / sync_write on the World; goal positions become present positions at once."""

        def __init__(self, port, baud=None, imu_bus=None):
            self.ser = mock.Mock()
            self.status = collections.deque()
            self.lock = threading.Lock()
            self.imu, self.imu_count = None, 0
            self.alert_ok = False
            self.late = 0

        def sync_write(self, addr, size, values):
            for i, v in values.items():
                world.write(i, addr, size, v)
                if addr == ww.ADDR_GOAL:
                    world.regs[i][132:136] = int(v).to_bytes(4, "little", signed=True)

        def sync_read(self, addr, size, ids, timeout=0.01, allow_alert=None):
            # a read takes bus time; the torque-refusal path loops on reads without sleeping
            clock.t += 0.002
            if clock.t >= clock.end:
                raise Done
            reads.append(addr)
            world.read_ids = getattr(world, "read_ids", []) + [(addr, tuple(ids))]
            if clock.t < getattr(world, "imu_stop_at", float("inf")):  # the Pi stream stops (power cut)
                self.imu = (clock.t, (0, *UPRIGHT_SENSOR_QUAT, 0.0, 0.0, 0.0, 0.0, 0.0, -9.8, 0.002, 1))
                self.imu_count += 1
            alert_ok = self.alert_ok if allow_alert is None else allow_alert  # same rule as walk_wired.Link
            return {i: bytes(world.regs[i][addr:addr + size]) for i in ids
                    if i in world.regs and (world.err(i) == 0 or alert_ok)}

    return FakeLink


class WiredBattery(unittest.TestCase):
    def run_wired(self, world, profile, cmd, end, supply="auto", hooks=lambda d, cmd_path: (), old_marker=False,
                  extra_args=("--max-action", "1e9", "--max-walk-action", "1e9", "--hard-max-action", "1e9")):  # the fake world has no physics: the policy runs away
        reads, wants = [], []

        class SpyBrain(ww.Brain):
            def tick(self, want, now, *a):
                wants.append((now - 1e9, dict(want)))
                return super().tick(want, now, *a)

        with tempfile.TemporaryDirectory() as d:
            cmd_path, marker = os.path.join(d, "cmd.json"), os.path.join(d, "stop.json")
            with open(cmd_path, "w") as fh:
                json.dump(cmd, fh)
            if old_marker:
                with open(marker, "w") as fh:
                    json.dump({"volts": 6.5}, fh)
            clock = FakeClock(world, profile, end, hooks(d, cmd_path))
            argv = ["walk_wired.py", "--port", "fake", "--cmd", cmd_path, "--log", os.path.join(d, "log.jsonl"),
                    "--yaw-trim-file", os.path.join(d, "yaw_trim.json"),
                    "--battery-marker", marker, "--supply", supply] + list(extra_args)
            out = io.StringIO()
            self.poweroffs = []  # (clock s, torque values written to ID1 so far) per poweroff request; never the real one

            def fake_poweroff():
                self.poweroffs.append((clock.t, [v for a, i, v in world.log if a == ww.ADDR_TORQUE and i == IDS[0]]))
                return True, "fake systemctl poweroff"
            with mock.patch.object(ww, "time", clock), mock.patch.object(ww, "Link", make_link(world, clock, reads)), \
                    mock.patch.object(ww, "Brain", SpyBrain), mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(ww, "request_poweroff", fake_poweroff), contextlib.redirect_stdout(out):
                with self.assertRaises(Done):
                    ww.main()
            marker_data = None
            if os.path.exists(marker):
                with open(marker) as fh:
                    marker_data = json.load(fh)
            with open(os.path.join(d, "log.jsonl")) as fh:
                self.log_lines = [json.loads(ln) for ln in fh]
            last_log = self.log_lines[-1] if self.log_lines else None
        return out.getvalue(), marker_data, wants, reads, last_log

    def first(self, key, value):
        """Wall time (s from the start) of the first log line with key == value."""
        return next(ln["t"] - 1e9 for ln in self.log_lines if ln.get(key) == value)

    def test_walk_for_s_stops_on_walk61_at_zero_command(self):
        w = World(shutdown=52, hw_err=0, volts_dv=74)
        text, marker, wants, reads, last_log = self.run_wired(w, lambda t: 74, {"mode": "walk", "vx": 0.03, "for_s": 3},
                                                              end=6.0, supply="bench")
        self.assertIn("STOP -> zero command: walk for_s 3 elapsed", text)
        self.assertEqual(last_log["mode"], "walk")
        # walk61 brings its own stride to rest, as in Pollen's simulator; no swap to stand61 mid-stride
        self.assertEqual(last_log["policy"], "walk")
        self.assertTrue(all(ln.get("policy") in (None, "walk") for ln in self.log_lines))
        # the Brain gets the command through Pollen's cmd_alpha EMA: a ramp up to 0.03, never above it
        early = [w_.get("vx") for t, w_ in wants if t < 2.5 and w_.get("mode") == "walk"]
        self.assertTrue(all(0.0 <= v <= 0.03 + 1e-9 for v in early))
        self.assertTrue(all(b_ >= a_ - 1e-12 for a_, b_ in zip(early, early[1:])))
        self.assertAlmostEqual(early[-1], 0.03, places=4)
        self.assertTrue(all(w_ == {"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0} for t, w_ in wants if t > 4.0))  # the EMA reaches zero ~0.5 s after the stop
        self.assertEqual({v for a, i, v in w.log if a == ww.ADDR_TORQUE}, {1})

    def test_imu_loss_is_reported_and_freezes_the_policy(self):
        w = World(shutdown=52, hw_err=0, volts_dv=74)
        w.imu_stop_at = 3.0
        text, marker, wants, reads, last_log = self.run_wired(w, lambda t: 74, {"mode": "walk", "vx": 0.03}, end=5.0,
                                                              supply="bench")
        self.assertEqual(text.count("IMU LOST"), 1)
        lost_t = next(ln["t"] - 1e9 for ln in self.log_lines if ln["imu_age"] > ww.IMU_LOST_S and ln["t"] - 1e9 > 2)
        self.assertLess(lost_t, 3.0 + ww.IMU_LOST_S + 0.05)
        # blind: no policy step once the sample is older than the Brain accepts
        self.assertTrue(all(ln["action"] is None for ln in self.log_lines if ln["t"] - 1e9 > 3.0 + ww.IMU_LOST_S))

    def test_runaway_action_stops_into_stand(self):
        # The fake world has no physics (a goal becomes the position), so the policies used to run away here on their
        # own; with the goals clamped to the trained joint ranges (2026-10-23) they no longer do. The runaway is now
        # a policy output: 1 s into the walk the left knee asks 3.5 rad, over the 3.0 rad hard limit.
        class Runaway:
            def __init__(self, real):
                self.real, self.calls = real, 0

            def __getattr__(self, name):
                return getattr(self.real, name)

            def run(self, outputs, feeds):
                out = self.real.run(outputs, feeds)
                self.calls += 1
                if self.calls > 50:
                    out[0][0][ww.OBSERVATION_DOF_ORDER.index("left_knee")] = 3.5
                return out

        class RunawayBrain(ww.Brain):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                for key in ("walk", "stand"):
                    self.sessions[key] = Runaway(self.sessions[key])

        w = World(shutdown=52, hw_err=0, volts_dv=74)
        with mock.patch.object(ww, "Brain", RunawayBrain):
            text, marker, wants, reads, last_log = self.run_wired(w, lambda t: 74, {"mode": "walk", "vx": 0.3},
                                                                  end=10.0, supply="bench", extra_args=())
        self.assertIn("STOP -> stand: policy action", text)
        self.assertEqual(last_log["mode"], "stand")
        self.assertEqual({v for a, i, v in w.log if a == ww.ADDR_TORQUE}, {1})
        # the over-limit action is never written: every goal stays within the walking limit of the policy start pose
        sent = [(i, v) for a, i, v in w.log if a == ww.ADDR_GOAL]
        self.assertTrue(sent)
        worst = max(abs(to_model(ww.NAMES[i - 1], v) - STAND[ww.NAMES[i - 1]]) for i, v in sent)
        self.assertLessEqual(worst, ww.HARD_MAX_ACTION + 0.01)

    def test_over_limit_stops_only_a_sustained_or_extreme_action(self):
        over, why = ww.over_limit(1.86, 0, 1.8)  # one slippery catch tick (real robot 2026-10-15)
        self.assertEqual((over, why), (1, None))
        over, why = ww.over_limit(1.2, over, 1.8)
        self.assertEqual((over, why), (0, None))
        for _ in range(ww.OVER_LIMIT_TICKS - 1):
            over, why = ww.over_limit(2.0, over, 1.8)
            self.assertIsNone(why)
        over, why = ww.over_limit(2.0, over, 1.8)
        self.assertIn("for 3 ticks", why)
        self.assertIn("> 3.0", ww.over_limit(3.2, 0, 1.8)[1])

    def test_action_limit_keeps_walking_limit_while_the_gait_settles(self):
        self.assertEqual(ww.action_limit(True, 0.0, 1.0, 1.8), 1.8)
        self.assertEqual(ww.action_limit(False, 0.5, 1.0, 1.8), 1.8)  # walk61 bringing the stride to rest
        self.assertEqual(ww.action_limit(False, ww.WALK_SETTLE_S + 0.01, 1.0, 1.8), 1.0)
        self.assertEqual(ww.action_limit(False, float("inf"), 1.0, 1.8), 1.0)  # never stepped

    def test_walking_stops_at_zero_command_and_keeps_torque(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)
        text, marker, wants, reads, last_log = self.run_wired(
            w, lambda t: 76 if t < 5 else 68, {"mode": "walk", "vx": 0.3}, end=18.0)  # stop near 11 s (10 s median)
        self.assertIn("torque on at present positions", text)
        self.assertIn("battery guard armed", text)
        self.assertIn("BATTERY LOW", text)
        self.assertIn("BATTERY STOP: 6.8 V", text)
        self.assertEqual(marker["holding"], "policy at zero command, torque on")
        # the guard never writes torque off
        self.assertEqual({v for a, i, v in w.log if a == ww.ADDR_TORQUE}, {1})
        # after the stop every command is walk at zero velocity (walk61 at rest), whatever the control file says
        stop_t = next(t for t, want in wants if want.get("vx") == 0.0)
        after = [want for t, want in wants if t >= stop_t]
        self.assertGreater(len(after), 300)
        self.assertTrue(all(want == {"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0} for want in after))
        before = [want.get("vx") for t, want in wants if t < stop_t and want.get("mode") == "walk"]
        self.assertTrue(all(0.0 < v <= 0.3 + 1e-9 for v in before))
        self.assertAlmostEqual(max(before), 0.3, places=3)
        # signalled 1.5 s after the stop, not before; never an open-loop ramp
        self.assertGreaterEqual(self.first("battery_signalled", True) - self.first("battery", "stop"), 1.5)
        self.assertLess(self.first("battery_signalled", True) - self.first("battery", "stop"), 1.6)
        stop_text = text[text.index("BATTERY STOP"):]
        self.assertNotIn("mode -> stand", stop_text)
        self.assertIn("Holding: policy at zero command, torque on", stop_text)
        self.assertEqual((last_log["battery"], last_log["battery_dv"], last_log["mode"]), ("stop", 68, "walk"))

    def test_the_floor_turns_torque_off_and_it_stays_off(self):
        # a charged pack, then at the stop, then under the floor; no seat in the fake world, so by timeout
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)
        text, marker, wants, reads, last_log = self.run_wired(
            w, lambda t: 76 if t < 5 else (68 if t <12 else 55), {"mode": "walk"}, end=30.0)
        self.assertIn("BATTERY STOP", text)
        self.assertIn("BATTERY FLOOR: 5.5 V", text)
        self.assertEqual([v for a, i, v in w.log if a == ww.ADDR_TORQUE and i == IDS[0]], [1, 0])
        floor_t = self.first("battery", "floor")
        self.assertTrue(any(want.get("mode") == "sit" for t, want in wants if t >= floor_t))
        off_t = next(ln["t"] - 1e9 for ln in self.log_lines if ln["t"] - 1e9 > floor_t and not ln["torque"])
        self.assertLess(off_t - floor_t, 6.5)
        self.assertEqual((last_log["battery"], last_log["torque"]), ("floor", False))
        self.assertEqual(marker["stop_at_v"], 6.8)

    def test_the_floor_powers_the_a7z_off_once_after_torque_off(self):
        # FAULTS.json a7z-power-loss T3: the 2026-11-20 cuts, the pack drained on after the floor's torque off
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)
        text, *_ = self.run_wired(w, lambda t: 76 if t < 5 else (68 if t <12 else 55), {"mode": "walk"}, end=30.0,
                                  supply="battery")
        self.assertIn("BATTERY FLOOR: powering the A7Z off in 3 s", text)
        self.assertIn("BATTERY FLOOR: poweroff requested (fake systemctl poweroff)", text)
        self.assertEqual(len(self.poweroffs), 1)
        t_off, torque_writes = self.poweroffs[0]
        self.assertEqual(torque_writes, [1, 0])  # torque was already off when the poweroff was asked for
        torque_off_t = next(ln["t"] - 1e9 for ln in self.log_lines
                            if ln["t"] - 1e9 > self.first("battery", "floor") and not ln["torque"])
        self.assertGreaterEqual(t_off - torque_off_t, ww.FLOOR_POWEROFF_WAIT_S - 0.05)
        self.assertLess(t_off - torque_off_t, ww.FLOOR_POWEROFF_WAIT_S + 0.2)
        # the log was on the card before the request: lines up to the poweroff tick are in the file
        self.assertGreaterEqual(self.log_lines[-1]["t"] - 1e9, t_off - 0.05)

    def test_auto_supply_on_the_pack_powers_off_too(self):
        # --supply auto is the default; armed at 7.6 V it is on the pack, the same as --supply battery
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)
        self.run_wired(w, lambda t: 76 if t < 5 else (68 if t <12 else 55), {"mode": "walk"}, end=30.0)
        self.assertEqual(len(self.poweroffs), 1)

    def test_bench_supply_never_powers_off(self):
        w = World(shutdown=53, volts_dv=68)
        text, *_ = self.run_wired(w, lambda t: 68 if t < 3 else 55, {"mode": "stand"}, end=20.0, supply="bench")
        self.assertNotIn("powering the A7Z off", text)
        self.assertEqual(self.poweroffs, [])
        auto_bench = World(shutdown=53, volts_dv=68)  # auto on the bench rail: never armed
        text, *_ = self.run_wired(auto_bench, lambda t: 68 if t < 3 else 55, {"mode": "stand"}, end=20.0)
        self.assertEqual(self.poweroffs, [])

    def test_above_the_floor_never_powers_off(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=68)
        text, *_ = self.run_wired(w, lambda t: 68, {"mode": "monitor"}, end=20.0, supply="battery")
        self.assertIn("BATTERY STOP", text)
        self.assertNotIn("BATTERY FLOOR", text)
        self.assertEqual(self.poweroffs, [])

    def test_one_low_read_never_powers_off(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=68)
        self.run_wired(w, lambda t: 55 if 6.0 <= t < 7.0 else 68, {"mode": "monitor"}, end=20.0, supply="battery")
        self.assertEqual(self.poweroffs, [])

    def test_no_floor_poweroff_flag_keeps_the_a7z_on(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)
        text, *_ = self.run_wired(w, lambda t: 76 if t < 5 else (68 if t <12 else 55), {"mode": "walk"}, end=30.0,
                                  supply="battery",
                                  extra_args=("--max-action", "1e9", "--max-walk-action", "1e9", "--hard-max-action",
                                              "1e9", "--no-floor-poweroff"))
        self.assertIn("BATTERY FLOOR: 5.5 V", text)
        self.assertNotIn("powering the A7Z off", text)
        self.assertEqual(self.poweroffs, [])

    def test_request_poweroff_falls_back_to_sudo_and_reports(self):
        calls = []

        def run(cmd, **kw):
            calls.append((cmd, kw.get("stdin")))
            return mock.Mock(returncode=1 if cmd[0] == "systemctl" else 0, stderr="Access denied")
        self.assertEqual(ww.request_poweroff(run), (True, "sudo -n systemctl poweroff"))
        self.assertEqual([c for c, _ in calls], [["systemctl", "--no-ask-password", "poweroff"],
                                                 ["sudo", "-n", "systemctl", "poweroff"]])
        self.assertTrue(all(s is ww.subprocess.DEVNULL for _, s in calls))

        def fails(cmd, **kw):
            raise FileNotFoundError(cmd[0])
        ok, what = ww.request_poweroff(fails)
        self.assertFalse(ok)
        self.assertIn("sudo -n systemctl poweroff", what)

    def test_a_low_pack_calls_out_faster_as_it_empties(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)
        with mock.patch.object(ww, "Voice") as voice:
            self.run_wired(w, lambda t: 76 if t < 5 else (68 if t <25 else 55), {"mode": "walk"}, end=40.0)
        self.assertGreater(voice.return_value.quack.call_count, 10)
        quiet = World(shutdown=52, hw_err=0x01, volts_dv=76)
        with mock.patch.object(ww, "Voice") as voice:
            self.run_wired(quiet, lambda t: 76, {"mode": "walk"}, end=10.0)
        voice.return_value.quack.assert_not_called()

    def test_walk_start_sags_never_call_out(self):
        # 2026-11-22 c1s1b-1122: one-sample sags to 6.6-6.8 V at walk starts on a 7.7 V pack latched warn and the duck
        # called out every 10 s for the rest of the run
        w = World(shutdown=52, hw_err=0x01, volts_dv=77)
        with mock.patch.object(ww, "Voice") as voice:
            text, *_ = self.run_wired(w, lambda t: 66 if int(t) % 6 == 3 else (68 if int(t) % 6 == 4 else 77),
                                      {"mode": "walk", "vx": 0.3}, end=40.0, supply="battery")
        self.assertNotIn("BATTERY", text)
        voice.return_value.quack.assert_not_called()

    def test_a_sag_that_warned_clears_and_the_calls_stop(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=77)
        with mock.patch.object(ww, "Voice") as voice:
            text, *_ = self.run_wired(w, lambda t: 69 if 6 <= t < 14 else 77, {"mode": "walk", "vx": 0.3}, end=60.0,
                                      supply="battery")
        self.assertIn("BATTERY LOW: 6.9 V (10 s median)", text)
        self.assertIn("battery low cleared: 7.7 V (10 s median)", text)
        self.assertNotIn("BATTERY STOP", text)
        warn_t = self.first("battery", "warn")
        clear_t = next(ln["t"] - 1e9 for ln in self.log_lines if ln["t"] - 1e9 > warn_t and ln["battery"] == "ok")
        self.assertLess(clear_t, 40.0)
        calls = voice.return_value.quack.call_count
        self.assertGreaterEqual(calls, 1)
        self.assertLessEqual(calls, 4)  # every 10 s while warned, none after the clear

    def test_above_the_floor_torque_stays_on_after_a_stop(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)
        text, *_ = self.run_wired(w, lambda t: 76 if t < 5 else 68, {"mode": "walk"}, end=20.0)
        self.assertIn("BATTERY STOP", text)
        self.assertNotIn("BATTERY FLOOR", text)
        self.assertEqual({v for a, i, v in w.log if a == ww.ADDR_TORQUE}, {1})

    def test_the_switch_reaches_a_driving_brain(self):
        # the 2026-11-02 run: started on the charger pack with the guard off, pack changed while walking
        w = World(shutdown=52, hw_err=0x01, volts_dv=69)
        with tempfile.TemporaryDirectory() as sd:
            sw = os.path.join(sd, "supply")

            def press():
                with open(sw, "w") as fh:
                    fh.write("battery\n")
            text, marker, *_ = self.run_wired(
                w, lambda t: 69 if t < 5 else 68, {"mode": "walk"}, end=14.0, supply="bench",
                hooks=lambda d, cmd_path: [(3.0, press)],
                extra_args=("--max-action", "1e9", "--max-walk-action", "1e9", "--hard-max-action", "1e9", "--supply-file", sw))
        self.assertIn("backpack switch: 2S pack, battery guard on", text)
        self.assertIn("BATTERY STOP: 6.8 V", text)
        self.assertIsNotNone(marker)

    def test_standing_stop_returns_to_plain_stand(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)
        text, marker, wants, reads, _ = self.run_wired(
            w, lambda t: 76 if t < 5 else 68, {"mode": "stand", "head_pitch": 0.2}, end=16.0)
        self.assertEqual(marker["holding"], "STAND, torque on")
        self.assertEqual({v for a, i, v in w.log if a == ww.ADDR_TORQUE}, {1})
        final = {i: w.read(i, ww.ADDR_GOAL, 4) for i in IDS}
        self.assertEqual(final, {i: to_tick(n, STAND[n]) for i, n in zip(IDS, ww.NAMES)})  # override dropped

    def test_stop_during_an_override_ramp_signals_only_on_stand(self):
        # stand mode; a new head_pitch override starts a 1.5 s ramp at 10.5 s; the stop (10 s median) lands at about
        # 11 s, inside it
        w = World(shutdown=52, hw_err=0x01, volts_dv=76)

        def override(d, cmd_path):
            def write():
                with open(cmd_path, "w") as fh:
                    json.dump({"mode": "stand", "head_pitch": 0.2}, fh)
                os.utime(cmd_path, (2e9, 2e9))
            return [(10.5, write)]
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 76 if t < 5 else 68, {"mode": "stand"},
                                                       end=17.0, hooks=override)
        stop_t, signal_t = self.first("battery", "stop"), self.first("battery_signalled", True)
        self.assertTrue(10.5 < stop_t < 12.0, stop_t)
        self.assertGreater(signal_t, 13.4)  # override ramp ends at 12.0, then 1.5 s back to STAND
        at_signal = next(ln for ln in self.log_lines if ln.get("battery_signalled"))
        stand_q = [STAND[n] for n in ww.NAMES]
        self.assertTrue(all(abs(q - sq) < 0.002 for q, sq in zip(at_signal["q"], stand_q)))
        self.assertEqual(marker["holding"], "STAND, torque on")

    def test_bench_drops_alert_packets_as_before(self):
        # bench supply, factory Shutdown, ID4 latched overload: its packets are dropped, so torque never comes on
        w = World(shutdown=53, volts_dv=68)
        w.regs[4][70] = 0x20
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 68, {"mode": "stand"}, end=3.0, supply="bench")
        self.assertNotIn(ww.ADDR_TORQUE, {a for a, i, v in w.log})
        self.assertNotIn("torque on", text)

    def test_hardware_fault_on_the_pack_freezes_the_policy(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=80)

        def overload(d, cmd_path):
            def fault():
                w.regs[4][70] = 0x21
            return [(5.0, fault)]
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 80, {"mode": "walk", "vx": 0.3}, end=9.0,
                                                       hooks=overload)
        self.assertIn("HARDWARE ERROR (address 70) on ['right_hip_roll']", text)
        self.assertEqual({v for a, i, v in w.log if a == ww.ADDR_TORQUE}, {1})
        before = [ln for ln in self.log_lines if 3.0 < ln["t"] - 1e9 < 5.0]
        after = [ln for ln in self.log_lines if ln["t"] - 1e9 > 6.2]
        self.assertTrue(all(ln["fresh"] and ln["action"] is not None for ln in before))
        self.assertTrue(after and all(not ln["fresh"] and ln["action"] is None for ln in after))

    def test_restart_on_a_drained_pack_is_refused(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=66)
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 66, {"mode": "walk", "vx": 0.3}, end=4.0,
                                                       supply="battery", old_marker=True)
        self.assertIn("records a battery stop", text)
        self.assertNotIn(ww.ADDR_TORQUE, {a for a, i, v in w.log})
        self.assertIsNotNone(marker)

    def test_a_charged_pack_clears_the_marker(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=81)
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 81, {"mode": "stand"}, end=3.0,
                                                       old_marker=True)
        self.assertIn("torque on at present positions", text)
        self.assertIsNone(marker)

    def test_torque_off_stays_off_after_a_stop(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=68)

        def walk_later(d, cmd_path):
            def write():
                with open(cmd_path, "w") as fh:
                    json.dump({"mode": "walk", "vx": 0.3}, fh)
                os.utime(cmd_path, (2e9, 2e9))
            return [(8.0, write)]  # after the stop (judged from the 5th sample, then 3 values: about 6 s)
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 68, {"mode": "monitor"}, end=11.0, hooks=walk_later,
                                                       supply="battery")
        self.assertEqual(marker["holding"], "nothing, torque off")
        self.assertNotIn(ww.ADDR_TORQUE, {a for a, i, v in w.log})
        self.assertTrue(all(want == {"mode": "monitor"} for t, want in wants if t > 8.0))

    def test_bench_supply_reads_no_voltage(self):
        w = World(shutdown=53, volts_dv=68)
        text, marker, wants, reads, last_log = self.run_wired(w, lambda t: 64, {"mode": "stand"}, end=6.0,
                                                              supply="bench")
        # No battery-guard voltage read (all 14 servos). Only the optional one-servo rail diagnostic.
        volt_reads = [ids for addr, ids in w.read_ids if addr == ww.ADDR_PRESENT_VOLTAGE]
        self.assertTrue(volt_reads)
        self.assertTrue(all(len(ids) == 1 for ids in volt_reads))
        self.assertIsNone(marker)
        self.assertEqual(last_log["battery"], None)

    def test_auto_on_the_bench_rail_never_stops(self):
        w = World(shutdown=53, volts_dv=68)
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 68 if t < 3 else 64, {"mode": "stand"}, end=8.0)
        self.assertIn(ww.ADDR_PRESENT_VOLTAGE, reads)
        self.assertNotIn("BATTERY", text)
        self.assertIn("battery guard not armed: the servos read 6.8 V", text)

    def test_auto_on_the_charger_backpack_rail_never_stops(self):
        # the XL4015 rail behind the 5991 idles at 7.2-7.3 V and sags to about 7.0 V, at the 2S pack's warn line: auto
        # must not arm on it
        w = World(shutdown=52, hw_err=0x01, volts_dv=73)
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 73 if t < 3 else 70, {"mode": "stand"}, end=12.0)
        self.assertNotIn("BATTERY", text)
        self.assertIn("battery guard not armed: the servos read 7.3 V", text)
        self.assertIsNone(marker)
        self.assertEqual(self.poweroffs, [])
        self.assertIsNone(marker)

    def test_torque_refused_on_a_real_hardware_error(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=80)
        w.regs[4][70] = 0x21  # overload latched as well as the voltage flag
        text, marker, wants, reads, _ = self.run_wired(w, lambda t: 80, {"mode": "stand"}, end=3.0)
        self.assertIn("torque refused", text)
        self.assertIn("right_hip_roll", text)
        self.assertNotIn(ww.ADDR_TORQUE, {a for a, i, v in w.log})


class LinkAlert(unittest.TestCase):
    """The real Link.sync_read parser: Alert passes, an instruction error does not."""

    def link_answering(self, world, alert_ok=True, late_ids=()):
        link = ww.Link.__new__(ww.Link)
        link.status = collections.deque()
        link.alert_ok = alert_ok
        link.late = 0

        class Ser:
            def write(self, pkt):
                addr, size = struct.unpack_from("<HH", pkt, 8)
                for i in (*late_ids, *pkt[12:-2]):
                    err = world.err(i) | (0x07 if world.regs[i][64] == 9 else 0)
                    body = b"\xff\xff\xfd\x00" + bytes([i]) + struct.pack("<H", size + 4) + bytes([0x55, err]) + \
                        bytes(world.regs[i][addr:addr + size])
                    link.status.append(body + struct.pack("<H", 0))
        link.ser = Ser()
        return link

    def test_alert_packets_are_read(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=82)
        got = self.link_answering(w).sync_read(ww.ADDR_PRESENT_VOLTAGE, 2, IDS, timeout=0.01)
        self.assertEqual({i: int.from_bytes(b, "little") for i, b in got.items()}, {i: 82 for i in IDS})

    def test_bench_link_is_strict_unless_asked(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=82)
        link = self.link_answering(w, alert_ok=False)
        self.assertEqual(link.sync_read(ww.ADDR_PRESENT_VOLTAGE, 2, IDS, timeout=0.01), {})
        self.assertEqual(len(link.sync_read(ww.ADDR_PRESENT_VOLTAGE, 2, IDS, timeout=0.01, allow_alert=True)), 14)

    def test_error_packets_are_dropped(self):
        w = World(shutdown=52, hw_err=0x01, volts_dv=82)
        w.regs[3][64] = 9  # marker for the fake: answer this ID with an access error
        got = self.link_answering(w).sync_read(ww.ADDR_PRESENT_VOLTAGE, 2, IDS, timeout=0.01)
        self.assertEqual(sorted(got), [i for i in IDS if i != 3])

    def test_same_size_reply_for_other_id_does_not_complete_a_read(self):
        world = World(shutdown=52, hw_err=0x01, volts_dv=82)
        link = self.link_answering(world, late_ids=(2,))
        self.assertEqual(link.sync_read(ww.ADDR_PRESENT_VOLTAGE, 2, [1]), {1: b"\x52\x00"})


if __name__ == "__main__":
    unittest.main()


def test_imu_frame_ok_rejects_corrupt_frames():
    import math
    from walk_wired import imu_frame_ok
    good = (7, 1.0, 0.0, 0.0, 0.0, 0.1, -0.2, 0.0, 0.0, 0.0, 9.8, 0.008, 1)
    assert imu_frame_ok(good)
    assert not imu_frame_ok(good[:1] + (2.2e76, 0.0, 0.0, 0.0) + good[5:])   # the 10/15 garbage frame
    assert not imu_frame_ok(good[:1] + (math.nan, 0.0, 0.0, 0.0) + good[5:])
    assert not imu_frame_ok(good[:5] + (99.0, 0.0, 0.0) + good[8:])           # gyro beyond the BNO range
    assert not imu_frame_ok(good[:11] + (-1.0, 1))                            # negative age
