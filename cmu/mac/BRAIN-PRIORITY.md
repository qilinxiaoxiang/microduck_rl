# Brain priority while the fetch runs (proposal, not deployed)

Fault: `brain-loop-stall-220ms` in `microduck-sim/FAULTS.json`, occurrence 2026-11-30 13:17:16 (e2e_1130h) and
hypothesis `H-seepick-load-20261130`. During a TB2 step back the IMU sample went 64 ms stale (IMU_STALE_S 0.060,
`walk_brain.py:106`), the brain ran 6 blind ticks, cold-started the policy and the duck fell. Loops over 40 ms and IMU
gaps over 45 ms ran at 10-11 per 30 s while seepick ran and 0 per 30 s without it (correlation only). A7Z load was about
5.5 with irq mmc0 at 20 % CPU.

Today nothing protects the brain: `a7z/duck-run.sh` starts `walk_wired.py` with ordinary priority on any core, and the
fetch script starts seepick and `fetch_home.py --track` the same way. This page gives the launch change, the robot test
that decides it, and the rollback. Status: written 2026-11-30 with the robot powered off; no script is changed yet.

## 1. What runs, and which threads matter

Brain. `~/duck-run.sh <suffix>` (repo `guide/firmware/a7z/duck-run.sh`) is the only launcher used in the fetch work. The
app's `duck-command.py` runs it, and so does `microduck_rl/cmu/deploy/deploy_policy.py --restart` (`restart_if_idle`,
`ssh a7z ~/duck-run.sh <suffix>`). It runs
`setsid nohup /home/radxa/.venvs/duck-policy/bin/python walk_wired.py --port /dev/ttyAS2 --baud 500000 --imu-bus 7 ...`.
`t1_robot_test.py restart` is a second launcher with its own command line. It is not used in the fetch work and is left
alone here.

All brain threads live in one Python process (`walk_wired.py`), so they share the process's CPU affinity and scheduling
class when these are set at launch:

- Control loop, the main thread, 50 Hz (`run()`; `loop_ms` in each log row).
- IMU: `Link._local_imu` (walk_wired.py:582) polls `imu_reader.ThreadedIMUReader(i2c_bus=7, 100 Hz)`, which has its own
  reader thread on I2C bus 7. A stall here is the 64 ms `imu_age` that caused the fall.
- Servo bus: `Link._reader` (walk_wired.py:606) reads the UART `/dev/ttyAS2` (OpenRB J12, 500 kbaud). `sync_read` waits
  for it on the control thread.
- Writers: LogWriter and its 50 ms fsync thread, `stdout-writer`, `cmd-writer`, `io-jobs`, the touch poller. All of them
  block on I/O, and a blocked thread releases the core.

Fetch. The 2026-11-30 runs used `~/run_e2e_1130*.sh` on the A7Z, which runs from `~/rt/microduck-sim/guide/firmware/mac`:

```
$PY fetch_home.py --mark-start
$PY fetch_home.py --track --max-s 600 > /tmp/e2e_track_1130b.out 2>&1 &
$PY seepick.py --color orange --detector yoloe --walk-to --handback-early --tries 6
$PY fetch_home.py --go-home --max-s 60
```

- seepick `--detector yoloe` loads YOLOE `learned_target.onnx` with 2 intra-op threads. A pass takes about 0.74 s on the
  A7Z, measured unpinned (approach.py:236).
- FrameLog (`seepick.py` FrameLog `_save`) writes every measured frame as a JPEG of about 30-60 kB into
  `~/duck-logs/pick-frames/<stamp>/` on the SD card, synchronously in seepick's own loop. e2e_1130h wrote 152 files,
  9.1 MB. These writes are the extra mmc0 interrupt and writeback load.
- Services that always run: duck-camera (a7z_cam.py, about 20 % CPU) and duck-blackbox, which runs as root at nice -5,
  fsyncs to the SD card every 0.1 s and causes the mmc0 irq work (CURRENT-STATE `a7z_background_processes`).

## 2. Cores

The A7Z SoC has two Cortex-A76 cores and six Cortex-A55 cores. From the repo:

- cpu6 is an A76 at 2.0 GHz, and cpu2 is an A55 at 1.78 GHz (`namecall-20261029/NAMECALL.md` 9.5, measured with
  `kws_a7z_cost.py`). The brain was seen running on cpu7 and on cpu2 because it is not pinned.
- cpu7 being the second A76 is an inference from that numbering (A55 cores 0-5, A76 cores 6-7). Step 0 of the test
  checks it before anything is pinned.
- Closed head under load: both clusters throttle to 416 MHz, and the brain then needs about one full core (loop p90
  24.6 ms; CURRENT-STATE `a7z_closed_head_thermal_and_resets`).

Plan: the brain gets cpu7 to itself. Everything the fetch starts runs on cpu0-6, so the detector keeps cpu6 (A76) plus
the A55 cores.

## 3. Launch change

### 3a. Permission for real-time priority (one-time install)

`chrt -f` needs CAP_SYS_NICE or an RLIMIT_RTPRIO limit. The brain must not run as root: its log files, `~/duck-policy`
and `$HOME` all belong to radxa. The repo already raises one limit for radxa the same way. `install_teleop.sh:112-115`
writes `/etc/security/limits.d/90-duck-memlock.conf` through `sudo -n tee` (radxa's sudo is passwordless; every install
script uses `sudo -n`). pam_limits applies it at the next ssh login. The same pattern grants the priority limit:

```
ssh a7z 'f=/etc/security/limits.d/91-duck-rtprio.conf; want="radxa - rtprio 45"
  [ "$(cat $f 2>/dev/null)" = "$want" ] || { echo "$want" | sudo -n tee $f >/dev/null && echo "installed $f"; }'
ssh a7z 'ulimit -r'          # new login: prints 45
```

Caveat: the app's `duck-command.py` keeps one ssh session open, and that session keeps its old limit. Restart the app,
or reconnect it, once after the install.

A route that needs no install: run `sudo -n chrt -a -f -p 40 <pid>` and `sudo -n taskset -a -c -p 7 <pid>` right after
the start (`-a` covers threads that already exist, and later threads inherit from their creators). It works today, but
it races the threads being created during the first second, and it runs root commands on every start. Use it only for
the one-off test if the install is not done yet.

### 3b. duck-run.sh, launch line (replaces the `setsid nohup` line)

```
BRAIN_CPU=7; BRAIN_RT=40     # cpu7 = second A76 (checked in test step 0); 40 is below the kernel's irq threads (50)
# mmc0 (SD card) interrupts off the brain core; the irq number changes between boots, so look it up by name
for irq in $(awk -F: '/mmc0/ {gsub(/ /,"",$1); print $1}' /proc/interrupts); do
  echo 0-5 | sudo -n tee /proc/irq/$irq/smp_affinity_list >/dev/null || echo "duck-run: mmc0 irq $irq affinity not set" >&2
done
rt=(); chrt -f $BRAIN_RT true 2>/dev/null && rt=(chrt -f $BRAIN_RT) || echo "duck-run: no SCHED_FIFO (rtprio limit, 91-duck-rtprio.conf)" >&2
setsid nohup taskset -c $BRAIN_CPU "${rt[@]}" /home/radxa/.venvs/duck-policy/bin/python walk_wired.py --port /dev/ttyAS2 \
  --baud 500000 --imu-bus 7 --supply $supply --supply-file ~/duck-supply ${models:+--models "$models"} "${brain_args[@]}" \
  --log ~/duck-logs/duck_wired_log_$suf.jsonl > "$out" 2>&1 < /dev/null &
```

Why the line is built this way:

- `taskset` and `chrt` exec python in place, so the process command line stays
  `/home/radxa/.venvs/duck-policy/bin/python walk_wired.py ...`. The pkill pattern in duck-run.sh and `BRAIN` in
  deploy_policy.py still match.
- Every thread is created after launch and inherits cpu7 and SCHED_FIFO 40. That includes the IMU, ThreadedIMUReader,
  the UART reader and the writers.
- Priority 40 sits below the threaded irq handlers, which run at FIFO 50, so the brain cannot starve the I2C or UART
  interrupts it waits on. It sits above every normal task, so seepick, the camera, blackbox and ssh can never take cpu7
  from it.
- The mmc0 interrupt and its irq thread move to cpu0-5, so SD-card bursts cannot preempt the brain on cpu7.
- When the priority is refused, the brain still starts and the .out file says why. Test step 2 fails on that line, so
  a missing priority is never mistaken for a pass.
- Check with `cat /proc/sys/kernel/sched_rt_runtime_us`: it should be 950000 (the default). The kernel then keeps 5 % of
  each second for other tasks on cpu7, which guards against a runaway FIFO thread. Every brain thread sleeps or blocks
  each tick, so this cap is never reached in normal running.
- If `irqbalance` is installed (`systemctl is-active irqbalance`), it can undo the affinity. Then add
  `IRQBALANCE_BANNED_CPULIST=7` to `/etc/default/irqbalance` (an install-time change, outside duck-run.sh).

### 3c. The fetch processes (run_e2e script)

```
cd ~/rt/microduck-sim/guide/firmware/mac
PY="taskset -c 0-6 nice -n 10 /home/radxa/.venvs/duck-policy/bin/python"
FR=/dev/shm/pick-frames                       # frames on tmpfs during the run: no SD writes on the walk's hot path
$PY fetch_home.py --mark-start
$PY fetch_home.py --track --max-s 600 > /tmp/e2e_track.out 2>&1 &
TR=$!
$PY seepick.py --color orange --detector yoloe --walk-to --handback-early --tries 6 --frames-dir $FR
$PY fetch_home.py --go-home --max-s 60
kill $TR 2>/dev/null
# after the robot has stopped: move this run's frames to the SD card at idle I/O priority, then free the RAM
mkdir -p ~/duck-logs/pick-frames && nice -n 19 ionice -c3 cp -r $FR/. ~/duck-logs/pick-frames/ && \
  find $FR -mindepth 1 -delete
```

- `nice -n 10` puts the detector and the trackers below the camera and ssh. The brain on FIFO is above all of them
  whatever their nice value.
- `--frames-dir` is an existing seepick flag (seepick.py:2041), so no code changes. FrameLog keeps one run under
  FRAMES_RUN_BYTES (100 MB; a typical run is 9-55 MB). The `cp` and `find` after each run leave tmpfs empty, so the RAM
  shared with the brain and YOLOE (about 273 MB peak) holds at most one run of frames.
- `ionice -c3` has effect only if the mmcblk0 scheduler honours it
  (`cat /sys/block/mmcblk0/queue/scheduler`: bfq yes, mq-deadline or none no). The copy happens after the motion either
  way.
- Optional, to keep cpu7 completely clear: systemd drop-ins with `CPUAffinity=0-6` for duck-camera and duck-blackbox
  (`sudo systemctl edit <unit>`, then restart the unit). The FIFO brain already preempts both, so this is only needed
  if the test still shows gaps.

## 4. Robot test (about 2 minutes of robot time; Shawn has nothing to do; the duck stands in walk mode)

The duck stands on the floor in walk mode at zero command. seepick's `--observe` mode runs the detector and saves frames
without sending any motion. Each window is 30 s.

0. Read only: `ssh a7z 'lscpu | grep -iE "model name|cpu\(s\)"; grep -H . /sys/devices/system/cpu/cpu{2,6,7}/cpu_capacity; cat /proc/sys/kernel/sched_rt_runtime_us; ulimit -r; grep mmc0 /proc/interrupts'`.
   Pass: cpu7's capacity equals cpu6's (A76) and is higher than cpu2's. Otherwise set `BRAIN_CPU` to the A76 found.
1. Before (current launch): brain started by today's duck-run.sh, `echo '{"mode": "walk", "vx": 0, "vy": 0, "vtheta": 0}' > /tmp/duck_cmd.json`,
   then `~/.venvs/duck-policy/bin/python seepick.py --color orange --detector yoloe --observe 30` with frames to `~/duck-logs` as on
   11-30, plus `fetch_home.py --track --max-s 40 &`. Note the A7Z clock at the start and end.
2. After: restart the brain with the 3b line (`deploy_policy.py use --name <active set> --restart`, or `~/duck-run.sh
   prio1130`, after the 2 s zero-command check), read `chrt -p $(pgrep -f '^/home/radxa/.venvs/duck-policy/bin/python walk_wired.py')`
   (must say SCHED_FIFO, priority 40) and `taskset -cp <pid>` (must say 7). Then run the same 30 s with the 3c
   launch (`taskset -c 0-6 nice -n 10`, `--frames-dir /dev/shm/pick-frames`).
3. During both windows: `cat /sys/class/thermal/thermal_zone*/temp` and
   `cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq` at start and end. A throttled run (416 MHz) is reported
   as such.
4. Copy only the two windows off the robot (`ssh a7z 'tail -n 6000 <brain log>' > local.jsonl`, never parsed on the
   A7Z) and count on the Mac:

```
python3 - local.jsonl T0 T1 <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
rows = [r for r in rows if float(sys.argv[2]) <= r.get("t", 0) <= float(sys.argv[3])]
dts = [b["t"] - a["t"] for a, b in zip(rows, rows[1:])]
n = len(rows)
print(f"rows {n}  imu_stall rows {sum('imu_stall' in r for r in rows)}  "
      f"loop_ms>40 {sum(r.get('loop_ms', 0) > 40 for r in rows)}  row gap>40ms {sum(d > 0.040 for d in dts)} "
      f"({100 * sum(d > 0.040 for d in dts) / max(n, 1):.2f} %)  imu_age>45ms {sum((r.get('imu_age') or 0) > 0.045 for r in rows)}")
EOF
```

Pass, on the "after" window: 0 rows carrying `imu_stall` (blind or holdoff), and under 1 % of rows with `loop_ms` over
40 ms or a row-to-row gap over 40 ms. The "before" window should show the 11-30 rate (about 10 per 30 s); if it shows
none, the load was not reproduced and the comparison proves nothing. Also record seepick's printed pass time on cores
0-6 against the 0.74 s baseline. If the after window fails, rerun with `--no-frames`. A pass then points to the frame
writes, and a fail points to CPU or the detector. This is the separating test in `H-seepick-load-20261130`. Put the
counts into that hypothesis and the fault's occurrence list in FAULTS.json (`faults_check.py`). The fault closes only
after a fetch run with step backs shows no blind tick.

## 5. Rollback

- Brain: put back the old `setsid nohup /home/radxa/.venvs/duck-policy/bin/python walk_wired.py ...` line (git), copy
  duck-run.sh to the A7Z (`install_teleop.sh`), and restart through `deploy_policy.py ... --restart`. A brain restart
  keeps torque.
- At once, without a restart: `sudo -n chrt -a -o -p 0 <pid>; taskset -a -c -p 0-7 <pid>`.
- Limits file: `sudo -n rm /etc/security/limits.d/91-duck-rtprio.conf` (takes effect at the next login).
- IRQ: `echo 0-7 | sudo -n tee /proc/irq/<mmc0 irq>/smp_affinity_list`; a reboot also resets it.
- Fetch: drop `taskset ... nice` from `PY` and drop `--frames-dir`.

## 6. Open risks

- One core under throttle. At 416 MHz the brain already needs about one core. Pinned to cpu7, its threads share that
  one core (they share one GIL anyway). If a hot run shows loops over 20 ms with no stalls, widen the brain to `6-7`.
  The detector then runs on A55 cores only and slows down. Measure that before choosing.
- Detector speed. On cores 0-6 at nice 10, YOLOE's two threads may land on A55 cores (about 2.7 times slower per the
  namecall ratio), which lengthens the burst walk. Pinning the detector to cpu6 alone is the alternative, but it would
  share cpu6 with the camera.
- Cause not proven. The 11-30 evidence is a correlation. Loops over 40 ms at load 5.5 on 8 cores suggest that SD-card
  and irq work, or a GIL-holding thread inside the brain, matters more than plain CPU shortage. FIFO plus moving the
  irq helps against the first and does nothing against the second. The `--no-frames` rerun and the before/after counts
  separate these cases.
- FIFO hazards. A brain thread that spins without sleeping would hold cpu7, capped at 95 % by RT throttling. Every
  current loop sleeps (`time.sleep(0.0002)` in `sync_read`, 2 ms in the IMU poll). Any new busy-wait in walk_wired.py
  must keep that property.
- `t1_robot_test.py restart` and any hand-typed `walk_wired.py` start stay unprotected until they get the same prefix.
