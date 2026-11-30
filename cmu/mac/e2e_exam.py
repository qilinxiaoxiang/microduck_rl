"""The 10-placement fetch exam of battery-walk line E (TRAIN-CONTRACT.json stage E0R): Shawn places the ball 15 to 25 cm
ahead (|y| up to 8 cm), the duck makes one attempt from a stand, and each placement gets one results line (held, fell,
kicked). The same exam judges two routes, so E1's end-to-end file is compared with today's route on equal terms:

  --route today   today's route: seepick.SeePick from the stand (approach stop, near-ball moves, seepick61), one try;
                  extra seepick flags go after --seepick-args (with "=": --seepick-args="--stop-near --direct")
  --route e2e     the end-to-end fetch (walk_brain E2E_* note; the policy set must hold e2e61.onnx): look at the ball
                  standing (seepick's aim and look sweep), head back to the walker's default, then
                  {"mode": "seepick", "policy": "e2e", "object": ...} with every new sighting written as it comes
                  (capture-time foot frame and capture time, no freeze); walk_wired hands back to walking at zero
                  command 8.0 s later (the training episode); the jaw is never released

  python3 fetch_home.py --exam e2e10 --route e2e       on the A7Z, walk_wired running, jaw calibrated, walk mode

Per placement, printed as it happens (Chinese, for the person at the robot): the ball as the duck measured it standing
("脚尖前 N cm"), during the attempt every sighting the policy is given and the jaw, then the verdict. After the
attempt a standing look (seepick's aim and sweep, no motion of the legs) finds the ball again for the kick estimate.
Verdicts: held = walk_wired's jaw_holding on at least 3 of 5 rows over the last 0.5 s, the mode back in walk; fell =
duck_posture class tipped / lying / upside down, or a guard put the brain in monitor or stand; kicked_est (an estimate,
the raw positions are in the line) = not held and the ball found again more than 4 cm sideways or 3 cm further from the
toes than at the start, or not found in the sweep. A placement the standing look does not find is re-placed (up to two
times) before it is logged as "not seen".

Results: ~/duck-logs/e2e-exam/<route>_<stamp>.jsonl, one line per placement (with the walk_wired log path and byte
offsets of the attempt, for ducklog) and a last summary line; the console prints the counts against the stage's
numbers (E0R: the 10 placements logged; killed below 8 logged).
"""
import argparse
import contextlib
import json
import math
import os
import shlex
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import approach as ap  # noqa: E402
import duck_posture  # noqa: E402
import pick_lease  # noqa: E402
import seepick as sp  # noqa: E402

TRIALS = 10
PLACE_X, PLACE_ABS_Y = (0.15, 0.25), 0.08   # the stage's placement window, m ahead of the toes / sideways
LOOK_EST = (0.20, 0.0)      # where the first standing look aims (the middle of the window, from the foot-frame origin)
REPLACE_MAX = 2             # re-placements of a ball the standing look does not find
RAISE_S = 1.2               # head back to the walker's default before the switch (the e2e start is a settled stand)
E2E_GATE = 0.08             # m: a sighting further than this from the last one is not the ball (it is logged)
E2E_MAX_S = 12.0            # the hand-back comes 8.0 s after the switch; past this the attempt is reported as stuck
REFUSED_S = 1.0             # s: still not in seepick mode this long after the switch: the brain refused it
CMD_PERIOD = 0.1           # s: the e2e command is rewritten at least this often
PRINT_S = 0.5               # live line period during the attempt
KICK_DY, KICK_DX = 0.04, 0.03
LOGGED_MIN = 8              # E0R kill: fewer than 8 of the 10 placements logged
FELL_WORDS = ("tipped", "lying", "upside")


def posture(st):
    if not st:
        return None, {}
    q = st.get("q") or {}
    ql = [q[n] for n in duck_posture.NAMES] if all(n in q for n in duck_posture.NAMES) else None
    return duck_posture.classify(st["gb"], ql)


class Look(sp.SeePick):
    """seepick's standing aim and look sweep at an estimate, nothing else: no align move, no pick, no blind bite."""

    def __init__(self, *a, est=LOOK_EST, **kw):
        super().__init__(*a, pick_here=tuple(est), dry=True, tries=1, **kw)

    def p_start(self, st, now):
        self.try_n, self.align_n, self.app, self.meas, self.backs, self.here_blind = 1, 0, None, [], 0, False
        self.enter("aim", f"look at x {self.pick_here[0]:.3f} y {self.pick_here[1]:.3f}")

    def p_align(self, st, now):
        self.finish(True, "seen", stop=False)

    def next_try(self, why):
        self.finish(False, f"not seen: {why}", stop=False)

    def retry_here(self, why):
        self.next_try(why)


class E2ERun(sp.SeePick):
    """One end-to-end attempt from a measured ball: raise -> e2e -> verify (see the module docstring)."""

    def __init__(self, *a, obj, live=print, **kw):
        super().__init__(*a, dry=False, tries=1, **kw)
        self.obj, self.live = dict(obj), live
        self.sightings, self.seen_e2e, self.print_t, self.switch_t = [], False, 0.0, None

    def elsewhere(self):
        """Sightings during the attempt outside the gate (seepick's trace rows): where a bump may have sent the ball."""
        return [[round(v, 4) for v in r["gated"]] + [round(r["t_cap"], 3)] for r in self.trace
                if r.get("phase") == "e2e" and "gated" in r]

    def e2e_cmd(self):
        o = self.obj
        return {"mode": "seepick", "policy": "e2e", "phase": 1.0,
                "object": {"x": round(o["x"], 4), "y": round(o["y"], 4), "size": round(o["size"], 4), "t": o["t"]}}

    def track(self, st, gate_m):
        m = self.measure(st, gate=(self.obj["x"], self.obj["y"]), gate_m=gate_m)
        if m is not None:
            self.obj = m
            self.sightings.append(dict(t=round(m["t"], 3), x=round(m["x"], 4), y=round(m["y"], 4),
                                       size=round(m["size"], 4), phase=self.phase))
        return m

    def p_start(self, st, now):
        self.enter("raise", "head back to the walker's default before the switch")

    def p_raise(self, st, now):
        self.stand()
        self.track(st, E2E_GATE)
        if now - self.t_phase >= RAISE_S:
            self.send_fn(self.e2e_cmd())
            self.cmd_t, self.switch_t = now, now
            self.live(f"  开始端到端：球 x {self.obj['x']:.3f} y {self.obj['y']:.3f}（{now - self.obj['t']:.1f} s 前看到）")
            self.enter("e2e", "e2e command written")

    def p_e2e(self, st, now):
        if st["mode"] == "seepick":
            self.seen_e2e = True
        elif self.seen_e2e:
            self.enter("verify", "handed back to walking at zero command")
            return
        elif now - self.t_phase > REFUSED_S:
            self.finish(False, f"the brain did not switch to the e2e policy in {REFUSED_S} s (mode {st['mode']}; "
                               "walk_wired refuses it without e2e61.onnx in its policy set)", stop=True)
            return
        if now - self.t_phase > E2E_MAX_S:
            self.finish(False, f"no hand-back {E2E_MAX_S} s after the switch (mode {st['mode']})", stop=False)
            return
        before = len(self.sightings)
        self.track(st, E2E_GATE)
        if (st.get("sp_phase") or 0.0) < 0.85 and (len(self.sightings) > before or now - self.cmd_t >= CMD_PERIOD):
            self.send_fn(self.e2e_cmd())   # never rewritten around the hand-back (a new command would restart it)
            self.cmd_t = now
        if now - self.print_t >= PRINT_S:
            self.print_t = now
            toe = sp.toe_line(self.kin, st)
            seen = len(self.sightings) > before
            self.live(f"  {now - self.switch_t:4.1f} s  {'看到' if seen else '记着'}球 {sp.toe_text(self.obj['x'], self.obj['y'], toe)}"
                      f"（{now - self.obj['t']:.1f} s 前）  颌 {st.get('jaw_deg')}°  {'咬住' if st.get('jaw_holding') else '没咬住'}")

    def p_verify(self, st, now):
        if now - self.t_phase < sp.VERIFY_S:
            return
        rows = [self.state_at(t) for t in (now - sp.VERIFY_S + k * sp.VERIFY_S / 4 for k in range(5))]
        held = sum(bool(r and r.get("jaw_holding")) for r in rows) >= 3
        self.finish(held, "holding" if held else "nothing between the bills", stop=False)


def run_ctl(ctl, max_s):
    end = time.time() + max_s
    while ctl.phase not in ("done", "failed"):
        if time.time() > end and ctl.time_limit(f"time limit {max_s} s"):
            break
        ctl.step()
        time.sleep(0.05)
    return ctl.result or {}


def detector(a):
    import functools
    lo, hi = sp.COLORS[a.color]
    if a.detector == "yoloe":
        return ap.make_detector("yoloe", lo, hi, threads=2, period0=ap.YOLOE_PERIOD0)
    import ball_detect
    return ball_detect.BallDetect(lo, hi, ap.MIN_AREA, learned=functools.partial(ball_detect.learned_target.detect, threads=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--exam", choices=("e2e10",), required=True)
    p.add_argument("--route", choices=("today", "e2e"), required=True)
    p.add_argument("--trials", type=int, default=TRIALS)
    p.add_argument("--first", type=int, default=1, help="placement number to start at (a resumed exam)")
    p.add_argument("--seepick-args", default="--press", help="default --press: the near-ball moves of 2026-11-28; ""--route today: seepick flags, written with '=': --seepick-args=\"--stop-near --direct\"")
    p.add_argument("--color", default="orange", choices=sorted(sp.COLORS))
    p.add_argument("--detector", choices=("colour+yoloe", "yoloe"), default=os.environ.get("SEEPICK_DETECTOR", "colour+yoloe"))
    p.add_argument("--cmd", default="/tmp/duck_cmd.json")
    p.add_argument("--log", default=None, help="walk_wired log (default: the running walk_wired's)")
    p.add_argument("--out", default=None, help="results file (default ~/duck-logs/e2e-exam/<route>_<stamp>.jsonl)")
    p.add_argument("--no-lease", action="store_true")
    sp.add_frames_args(p)
    a = p.parse_args(argv)
    from duck_kin import DuckKin
    log_path = a.log or ap.find_log()
    if not log_path:
        sys.exit("no walk_wired log found: start the brain from the app first")
    out = os.path.expanduser(a.out or f"~/duck-logs/e2e-exam/{a.route}_{time.strftime('%m%d-%H%M%S')}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    kin, tail, cam = DuckKin(), sp.SeeTail(log_path), ap.ShmCamera()
    raw_send = ap.send_file(a.cmd)
    lease = pick_lease.PickLease(a.cmd, log=lambda s: print(s, flush=True))
    send = raw_send if a.no_lease else lease.guard(raw_send)
    frames = sp.frames_from_args(a, f"e2e-exam-{a.route}")
    detect = detector(a)
    common = dict(kin=kin, latest_frame=cam.latest, state=tail.latest, state_at=tail.at, send=send, detect=detect,
                  log=lambda s: print("    " + s, flush=True), frames=frames)
    today_kw, stop_near, fusion = {}, False, False
    if a.route == "today":
        sa = shlex.split(a.seepick_args)
        known = {"--stop-near", "--direct", "--no-back", "--goto", "--handback-early", "--press", "--fusion"}
        if set(sa) - known:
            sys.exit(f"--seepick-args: only {sorted(known)} are passed through, not {sorted(set(sa) - known)}")
        stop_near, fusion = "--stop-near" in sa, "--fusion" in sa
        today_kw = dict(direct="--direct" in sa, no_back="--no-back" in sa, goto="--goto" in sa,
                        handback_early="--handback-early" in sa, press="--press" in sa)
    print(f"考试 {a.exam}，路线 {a.route}，{a.trials} 次；结果写到 {out}；walk_wired 日志 {log_path}", flush=True)
    counts = dict(logged=0, held=0, fell=0, kicked_est=0, not_seen=0)
    try:
        with (contextlib.nullcontext() if a.no_lease else lease), open(out, "a") as res:
            for n in range(a.first, a.first + a.trials):
                row = dict(trial=n, route=a.route, log=log_path)
                held = fell = False
                for k in range(REPLACE_MAX + 1):
                    st = tail.latest()
                    if not st or st["mode"] != "walk":
                        input(f"\n第 {n} 次：鸭子现在是 {st['mode'] if st else '无状态'} 模式。请在遥控页让它站好（走路模式），好了按回车 ")
                    input(f"\n第 {n} 次{'（重放）' if k else ''}：请把球放在脚尖前 15–25 cm、左右 8 cm 以内，手拿开后按回车 ")
                    look = Look(est=LOOK_EST, make_approach=lambda: None, **common)
                    r = run_ctl(look, 30.0)
                    if r.get("ok") and look.obj:
                        break
                    print(f"  没看到球（{r.get('why')}）", flush=True)
                st0 = tail.latest()
                toe = sp.toe_line(kin, st0) if st0 else sp.TOE_X
                if not (r.get("ok") and look.obj):
                    row.update(result="not seen", why=r.get("why"))
                    counts["not_seen"] += 1
                else:
                    b0 = dict(look.obj)
                    row["ball_start"] = {k2: round(b0[k2], 4) for k2 in ("x", "y", "size")} | {"toe_x": round(toe, 4)}
                    print(f"  球在{sp.toe_text(b0['x'], b0['y'], toe)}，宽 {b0['size'] * 1000:.0f} mm", flush=True)
                    off0 = os.path.getsize(log_path)
                    t0 = time.time()
                    if a.route == "e2e":
                        ctl = E2ERun(obj=b0, make_approach=lambda: None, live=lambda s: print(s, flush=True), **common)
                        r = run_ctl(ctl, E2E_MAX_S + 10.0)
                        row["e2e"] = dict(sightings=len(ctl.sightings), last=ctl.sightings[-1] if ctl.sightings else None,
                                          seen_elsewhere=ctl.elsewhere())
                        held = bool(r.get("ok"))
                    else:
                        ctl = sp.SeePick(tries=1, make_approach=lambda: sp.press_stop(ap.Approach(
                                             kin, cam.latest, tail.latest, tail.at, ctl.send_fn, detect,
                                             log=lambda s: print("    approach " + s, flush=True), fusion=fusion,
                                             **sp.near_stop_kw(stop_near)), today_kw["press"]),
                                         **today_kw, **common)
                        r = run_ctl(ctl, 120.0)
                        held = bool(r.get("ok")) and any(x.get("holding") for x in (r.get("attempts") or []))
                        row["today"] = dict(attempts=r.get("attempts"))
                    st1 = tail.latest()
                    cls, nums = posture(st1)
                    guard = "walk_wired is in" in str(r.get("why"))
                    fell = bool(cls and cls.startswith(FELL_WORDS)) or (guard and not held)
                    row.update(result=r.get("why"), held=held, fell=fell, posture=cls, posture_nums=nums,
                               log_bytes=[off0, os.path.getsize(log_path)], t=[round(t0, 2), round(time.time(), 2)],
                               jaw_deg=(st1 or {}).get("jaw_deg"))
                    print(f"  结果：{'咬住了' if held else '没咬住'}{'，摔倒' if fell else ''}（{cls}）", flush=True)
                    after = None
                    if not held and not fell and st1 and st1["mode"] == "walk":
                        est = (row["e2e"]["last"] or b0) if a.route == "e2e" else b0
                        look2 = Look(est=(est["x"], est["y"]), make_approach=lambda: None, **common)
                        r2 = run_ctl(look2, 30.0)
                        after = dict(look2.obj) if r2.get("ok") and look2.obj else None
                    if after is not None:
                        row["ball_after"] = {k2: round(after[k2], 4) for k2 in ("x", "y", "size")}
                    kicked = (not held and not fell and
                              (after is None or abs(after["y"] - b0["y"]) > KICK_DY or after["x"] > b0["x"] + KICK_DX))
                    row["kicked_est"] = bool(kicked)
                    if not held and not fell:
                        print("  球" + ("找不到了（按踢走算）" if after is None else
                                       f"现在在{sp.toe_text(after['x'], after['y'], toe)}") +
                              ("，估计被踢走" if kicked else ""), flush=True)
                    counts["logged"] += 1
                    counts["held"] += held
                    counts["fell"] += fell
                    counts["kicked_est"] += kicked
                res.write(json.dumps(row) + "\n")
                res.flush()
                print(f"  已记录 {counts['logged']} 次：咬住 {counts['held']}，摔倒 {counts['fell']}，踢走（估计）"
                      f"{counts['kicked_est']}，没看到 {counts['not_seen']}", flush=True)
                if fell:
                    input("  摔倒了：请把鸭子扶起来、在遥控页让它站好，好了按回车 ")
                elif held:
                    input("  请从嘴里取下球，好了按回车 ")
            verdict = ("logged" if counts["logged"] >= a.trials else
                       ("killed (fewer than 8 logged)" if counts["logged"] < LOGGED_MIN else "partial"))
            res.write(json.dumps(dict(summary=counts, trials=a.trials, verdict=verdict)) + "\n")
    except KeyboardInterrupt:
        if lease.lost is None:
            raw_send({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0})
        print("\n中断：已写入走路模式零速度", flush=True)
    except pick_lease.LeaseLost as e:
        print(f"停止：{e}", flush=True)
    finally:
        cam.close()
        if frames is not None:
            frames.close()
    print(json.dumps(counts), flush=True)
    print(f"结果文件 {out}", flush=True)


if __name__ == "__main__":
    main()
