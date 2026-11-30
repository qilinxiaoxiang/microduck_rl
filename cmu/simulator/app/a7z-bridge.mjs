// Dev-server bridge from the robot's A7Z to /robot-live.html.
// One SSH session runs desktop/duck-telemetry.py on the A7Z (piped over stdin, nothing installed there) and its JSON
// lines are pushed to every open page as Server-Sent Events at /api/a7z/stream. The session starts with the first
// page and stops 10 s after the last one closes. Health samples (2 Hz) are kept for 30 minutes so a reloaded page
// redraws its charts. MICRODUCK_ROBOT_HOST overrides the SSH alias for tests.
// With no brain running on the A7Z, the session also reads the servos and the IMU read-only (duck-telemetry.py `bus`,
// duck_sense.py on the A7Z). It leaves that out while walk_wired.py runs on this Mac: a Mac brain drives the servos over
// the OpenRB's USB port, and a request from the A7Z would take the bus away from it. The check runs once a second and
// restarts the session when the answer changes.
// `touch` adds the head's touch pads (the XIAO on header pins 29/31) to every record.
//
// Remote control: POST /api/a7z/cmd with {"op": "set", "cmd": {...}} or {"op": "merge", "patch": {...}} writes
// walk_wired.py's control file through a second SSH session running desktop/duck-command.py (passed as base64 on the
// command line, nothing installed). The answer carries what was written, or the error. MICRODUCK_CMD_PATH overrides
// the control-file path the writer finds on the A7Z. A set or merge with "start": true starts walk_wired.py on the A7Z
// first when none runs there (duck-command.py; nothing restarts it after an A7Z reboot), unless walk_wired.py runs on
// this Mac: that brain owns the servo bus over USB, and a second brain on the A7Z would fight it, so the request fails.
//
// One driver at a time: the lease lives on the A7Z (duck-command.py), because a bridge runs per machine (the MacBook's
// app, the Mac mini's site) and all of them write the one control file. Requests carry the page's
// {"client": {"id", "name"}}; a refusal comes back as HTTP 409. The bridge asks who drives once a second while a page is
// open, which also keeps the writer session up, so a page learns the driver and the backpack before its first command.
// The stream URL carries ?client=<id>, so the lease ends when that page closes; every page gets {"driver": ...} on change.
//
// Backpack: {"op": "supply", "supply": "bench"|"battery"} tells the brain which pack is on (duck-command.py writes
// ~/duck-supply, ~/duck-run.sh passes it as --supply and an idle brain is restarted); it needs the lease like a move.
//
// Head camera: GET /api/a7z/camera is an MJPEG stream (multipart/x-mixed-replace) of the Innomaker U20CAM-720P on the
// A7Z's USB-C port 2 (D-023). The camera itself is opened only by a7z_cam.py on the A7Z (robotics guide/firmware/mac/a7z_cam.py),
// which the find-and-walk task (approach.py) starts for its run and stops after, or the page's camera switch.
// A third SSH session runs CAMERA_PIPELINE, `a7z_cam.py --mjpeg`, while a page is open and stops 2 s after the last
// viewer leaves; it sends frames while the daemon runs and "a7z_cam: idle" on stderr once a second while it does not
// (camera state "idle"). The daemon runs from boot (duck-camera.service). The page's switch (Shawn 2026-10-26):
// POST /api/a7z/campower?on=0 stops the daemon (`a7z_cam.py --stop`); on=1 reruns the watch session with --hold, which
// starts it and stops it again when the session ends (on=0, the last page closed, a dropped link). The daemon reads the camera's
// 1280x720 MJPEG through OpenCV, decodes every third frame (about 8-10 fps) and scales it to an upright 640x360 picture.
// /api/a7z/camera?stab=1 is the same stream after desktop/duck-stabilize.py (optical-flow roll and shift correction on
// this Mac, started while such a viewer is open); its once-a-second motion figures arrive as camera.stab.
//
// Graceful power-off: POST /api/a7z/shutdown with {"client": {...}} runs desktop/duck-shutdown.sh on this machine, the
// script the Mac app's button runs. Someone else driving gets a 409 (the lease, duck-command.py "claim"). While it runs
// this bridge opens no SSH session to the A7Z and refuses commands, and every page gets {"shutdown": {state, line}}:
// state running, off, unreachable (it did not answer, nothing was sent) or failed. off and unreachable clear themselves
// when the A7Z is back.
// Policy set: GET /api/a7z/models answers which policy files the A7Z brain runs (desktop/duck-models.py, read-only).
// Ball pick (Shawn 2026-11-28, a remote button for bending to pick up the ball): POST /api/a7z/pick with {"client": {...}}
// runs guide/firmware/mac/pickrun.py once on this machine (MICRODUCK_PICKRUN, its Python MICRODUCK_PICKRUN_PY, default
// python3): walk mode at zero command, a still stand, then pick_map.py --tries 1 on the A7Z (find the ball, bite once,
// read the jaw); pickrun copies the record back and appends its results.jsonl beside itself. One pick at a time (a second
// gets 409), PICK_TIMEOUT_S at most. The answer comes at once ("running"); ?wait=1 answers when it ends. GET answers the
// last pick, and every page gets {"pick": {state, line, result, record, results, tail}} on change; state is running,
// stopping, done (pickrun classified it), stopped (Stop or Torque off ended it), failed. pickrun and pick_map write the
// control file themselves, not through the lease: the bridge claims the lease for the pressing page first (someone else
// driving: 409), renews it every PICK_RENEW_S so no other page or bridge can drive meanwhile, and refuses every command
// from its own pages but a stop. A stop (Stop or Torque off) is written at once, then pickrun and pick_map on the A7Z are
// killed, then the stop is written again, so a last pick_map write cannot replace it. Body "dry_run": true runs
// pickrun --dry-run (reads only, moves nothing), for tests and deploy checks.
// MICRODUCK_PY names the Python with OpenCV (default ~/.venvs/microduck-walk/bin/python).
//
// Pick-and-rise (Michael's method, beside Shawn's Ball pick above): POST /api/a7z/altpick with {"op": "start", "variant":
// V, "client": {...}} runs one ALT_PICK_VARIANTS script on the A7Z in a fourth SSH session; it takes the lease like a move
// (409 for someone else). V "dock": seepick.py --dock-only (the ball dock, dockpick.py) from MICRODUCK_A7Z_MAC; V "pickrise":
// pickrise.py (step-look walk, the dk kneel, hold-on, monitor; cmu/pick_rise/EXPERIMENT-pickrise.md) from the staging tree
// cmu/step/step.sh installs (MICRODUCK_A7Z_STEP_MAC). Its output lines reach every page as {"altPick": {state, variant,
// line}}: running, then done or failed (the script's result line) or stopped. {"op": "stop"} ends it: the session's stdin
// closes, the A7Z side sends the script SIGTERM, which writes its own stop (zero-command walk while walking, monitor during
// a kneel). One pick of either kind at a time: a Ball pick refuses while this runs, and this while a Ball pick runs.
import {spawn, spawnSync} from "node:child_process";
import {appendFile, existsSync, readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {homedir} from "node:os";
import {fileURLToPath} from "node:url";

const HISTORY_S = 1800, SILENT_S = 3, ACK_S = 3, START_ACK_S = 30;  // START_ACK_S covers duck-command.py START_S
const GATE_PASS = "verdict: candidate matches or beats the reference on every real case";  // deploy_policy.py PASS
const MODELS_CACHE_S = 4;  // GET /api/a7z/models: one SSH read serves every page for this long
const WRITER_RETRY_S = 5;  // an unreachable A7Z gets one ssh attempt this often from the driver poll, not one a second
const CAMERA_LINGER_S = 2, CAMERA_SILENT_S = 6, BOUNDARY = "duckframe";
// the reader runs in the background and the shell waits on it, so its own exit (and error) ends the session; a second
// background job reads this session's stdin (kept as fd 3: a background job's own stdin is /dev/null), and when SSH drops (a closed page, a Vite restart, a lost link) it sees
// EOF and ends the reader.
const CAMERA_PIPELINE = hold => "exec 3<&0; nice -n 10 ~/.venvs/duck-policy/bin/python ~/rt/microduck-sim/guide/firmware/mac/a7z_cam.py" +
  ` --mjpeg${hold ? " --hold" : ""} & g=$!; (cat <&3 >/dev/null; kill $g) >/dev/null 2>&1 & wait $g`;
const PICK_TIMEOUT_S = 240, PICK_RENEW_S = 5;  // pickrun: 4 s settle + pick_map's own 150 s timeout + copies
const PICK_RESULTS_EN = {"叼住": "held", "咬空": "empty bite", "摔倒": "fell", "没开始": "not started", "中途停": "stopped midway",
  "跳过": "skipped", "没看到球": "no ball seen", "dry-run": "dry run (nothing moved)"};
// pickrun's summary -> the page's English line
export function pickLine(e) {
  const r = PICK_RESULTS_EN[e.result] ?? e.result ?? "unknown";
  const parts = [`Pick: ${r}`];
  if (e.ahead_cm != null) parts.push(`ball ${e.ahead_cm.toFixed(1)} cm ahead of the toes, ${Math.abs(e.left_cm ?? 0).toFixed(1)} cm ${(e.left_cm ?? 0) >= 0 ? "left" : "right"}`);
  if (e.jaw_deg != null) parts.push(`jaw ${e.jaw_deg.toFixed(1)} deg`);
  if (e.max_tilt_after_handback_deg != null) parts.push(`tilt after hand-back ${Math.round(e.max_tilt_after_handback_deg)} deg`);
  // the page is English: pickrun's own reasons are Chinese (written for the Mac terminal), so show why_en, or point at the record
  if (e.why_en) parts.push(`reason: ${e.why_en}`);
  else if (e.why && !/[㐀-鿿]/.test(e.why)) parts.push(`reason: ${e.why}`);
  else if (e.why) parts.push("reason: see the run record");
  return parts.join(" · ");
}
// ── pick-and-rise (Michael's method): the remote's Dock to ball and Pick-rise buttons, POST /api/a7z/altpick ──
// MICRODUCK_A7Z_MAC: the A7Z folder seepick.py runs from, e.g. a staging copy (~/dock-stage/microduck-sim/guide/firmware/mac)
const A7Z_MAC = process.env.MICRODUCK_A7Z_MAC ?? "~/rt/microduck-sim/guide/firmware/mac";
// MICRODUCK_A7Z_STEP_MAC: where cmu/step/step.sh installs steplook.py, pickrise.py and arms.json (its $MAC), never ~/rt
const A7Z_STEP_MAC = process.env.MICRODUCK_A7Z_STEP_MAC ?? "~/dock-stage/microduck-sim/guide/firmware/mac";
// per button: the folder, the script and its arguments. dock: the ball dock alone (dockpick.py --dock-only:
// dock_commander.onnx over nudge61.onnx, then stand61). pickrise: the whole demo; pickrise.py itself refuses a brain
// whose dk kneel is not arms.json's (step.sh install copies the kneel only once its gate passed or was waived)
export const ALT_PICK_VARIANTS = {
  dock: {dir: A7Z_MAC, script: "seepick.py", args: "--color orange --dock-only"},
  pickrise: {dir: A7Z_STEP_MAC, script: "pickrise.py", args: "", minFreeMb: 1024},
};
// step.sh need_space: the brain logs about 5 MB/min and crashed on a full disk on 2026-11-21; a refusal is a result line
const ALT_FREE_CHECK = mb => `f=$(df -Pm ~ | awk 'NR==2{print $4}'); [ "$f" -ge ${mb} ] || ` +
  `{ echo "{\\"ok\\": false, \\"why\\": \\"only $f MB free on the A7Z (need ${mb}): free space first\\"}"; exit 1; }; `;
// (cd first: a backgrounded `cd && python` list is a subshell, and the TERM would miss python)
const ALT_PICK_PIPELINE = ({dir, script, args, minFreeMb}) => `exec 3<&0; ${minFreeMb ? ALT_FREE_CHECK(minFreeMb) : ""}` +
  `cd ${dir} || exit 1; ~/.venvs/duck-policy/bin/python -u` +
  ` ${script} ${args} 2>&1 & g=$!; (cat <&3 >/dev/null; kill -TERM $g) >/dev/null 2>&1 & wait $g`;
const SSH_OPTS = ["-T","-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2"];

export function a7zBridge({script, commandScript, stabilizeScript, shutdownScript,
                           modelsScript = fileURLToPath(new URL("../desktop/duck-models.py", import.meta.url)),
                           deployRuns = process.env.MICRODUCK_DEPLOY_RUNS ?? fileURLToPath(new URL("../../microduck_rl/cmu/deploy/runs", import.meta.url)),
                           python = process.env.MICRODUCK_PY ?? `${homedir()}/.venvs/microduck-walk/bin/python`, host = process.env.MICRODUCK_ROBOT_HOST ?? "a7z",
                           cmdPath = process.env.MICRODUCK_CMD_PATH,
                           pickScript = process.env.MICRODUCK_PICKRUN ?? fileURLToPath(new URL("../../guide/firmware/mac/pickrun.py", import.meta.url)),
                           pickPython = process.env.MICRODUCK_PICKRUN_PY ?? "python3"}) {
  return {
    name: "a7z-bridge",
    apply: "serve",
    configureServer(server) {
      const clients = new Set(), history = [];
      // lastData: the last A7Z record; watchedSince: when a page last arrived after none (no session runs without one)
      let lastData = 0, watchedSince = 0, lastBrain = null;
      let child = null, buffer = "", lastLine = 0, linger = null, retry = null, childBus = null, paused = false;
      // a python process running walk_wired.py, not any command line that mentions it (a grep, an editor, a shell)
      const macBrain = () => spawnSync("pgrep", ["-f", "^[^ ]*[Pp]ython[^ ]*( -[^ ]+)* ([^ ]*/)?walk_wired\\.py"]).status === 0;
      let driverNow = null, driverShown = "null", driverAsked = false, writerDown = 0;
      let shutdown = null;
      const poweringOff = () => shutdown?.state === "running";
      const showDriver = v => {
        driverNow = v ?? null;
        const key = JSON.stringify(driverNow && {id: driverNow.id, name: driverNow.name});
        if (key !== driverShown) { driverShown = key; send({driver: driverNow}); }
      };
      const pollDriver = () => {
        if (!clients.size || driverAsked || poweringOff() || (!writer && Date.now() - writerDown < WRITER_RETRY_S * 1000)) return;
        driverAsked = true;
        command({op: "driver"}).then(a => {
          if (!a.ok) return;
          showDriver(a.driver);
          if (writer && a.supply !== writer.supply) {  // switched through another bridge
            writer.supply = a.supply;
            send({command: {path: writer.path, supply: a.supply}});
          }
        }).catch(() => {}).finally(() => { driverAsked = false; });
      };
      const send = message => { const text = `data: ${JSON.stringify(message)}\n\n`; for (const c of clients) c.write(text); };
      function start() {
        clearTimeout(retry);
        if (child || !clients.size || paused || poweringOff()) return;
        const bus = !macBrain();
        const proc = spawn("ssh", [...SSH_OPTS, host, `exec nice -n 10 python3 -u - duck-telemetry fast touch${bus ? " bus" : ""}`],
          {stdio: ["pipe", "pipe", "pipe"]});
        child = proc; childBus = bus; lastLine = Date.now(); buffer = "";
        let stderr = "";
        // an ssh that exits before reading the piped script (unreachable A7Z, the tests' stand-in) gives EPIPE here;
        // unhandled it ends the whole service, as the writer's did (below). The exit handler retries.
        proc.stdin.on("error", () => {});
        proc.stdin.end(readFileSync(script));
        proc.stderr.on("data", d => { stderr = (stderr + d).slice(-400); });
        proc.stdout.on("data", d => {
          buffer += d;
          for (let i; (i = buffer.indexOf("\n")) >= 0;) {
            const line = buffer.slice(0, i); buffer = buffer.slice(i + 1);
            let record;
            try { record = JSON.parse(line); } catch { continue; }
            lastLine = lastData = Date.now();
            if (shutdown && shutdown.state !== "running" && shutdown.state !== "failed") { shutdown = null; send({shutdown}); }
            if (record.temps) {
              history.push(record);
              while (history.length && history[0].t < record.t - HISTORY_S) history.shift();
            }
            if (record.brain) lastBrain = record.brain;
            send(record);
          }
        });
        proc.on("exit", code => {
          if (child === proc) child = null;
          send({link: "closed", code, error: stderr.trim().split("\n").pop() ?? ""});
          if (clients.size) retry = setTimeout(start, 2000);
        });
        send({link: "connecting", host});
      }
      // A session whose A7Z vanished (reset, power cut) can hang until TCP gives up; drop it and reconnect.
      setInterval(() => {
        if (child && Date.now() - lastLine > SILENT_S * 1000) child.kill();
        else if (child && childBus === macBrain()) child.kill();  // a Mac brain started or stopped: restart with/without bus
        pollDriver();  // a lease another bridge's page took, or one that went idle
        // Heartbeat: proves the page's stream is alive (a page that hears nothing for a few seconds reopens it), and
        // carries how long this service has had no A7Z record, so a phone resumed from the background shows the real
        // outage, not the time it was asleep. Seconds, so the two clocks never meet.
        if (clients.size) send({alive: {lost_s: Math.max(0, (Date.now() - Math.max(lastData, watchedSince)) / 1000)}});
      }, 1000).unref();
      server.middlewares.use("/api/a7z/stream", (req, res) => {
        res.writeHead(200, {"Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive"});
        res.write(`data: ${JSON.stringify({history, host, link: child ? "open" : "connecting", camera: camState, driver: driverNow, shutdown, pick: pickView(), altPick: altPickState})}\n\n`);
        if (writer?.supply) res.write(`data: ${JSON.stringify({command: {path: writer.path, supply: writer.supply}})}\n\n`);
        if (!clients.size) watchedSince = Date.now();
        clients.add(res); clearTimeout(linger); start();
        const clientId = new URL(req.originalUrl ?? req.url, "http://x").searchParams.get("client");
        req.on("close", () => {
          clients.delete(res);
          if (clientId) command({op: "release", id: clientId}).then(a => { if (a.ok) showDriver(a.driver); }).catch(() => {});
          if (!clients.size) linger = setTimeout(() => { child?.kill(); writer?.proc.kill(); }, 10000);
        });
      });

      // ── Command writer: one SSH session, requests matched to answers by sequence number ──
      let writer = null, seq = 0, lastHeld = null;
      function startWriter() {
        if (writer) return writer;
        const code = readFileSync(commandScript).toString("base64");
        const remote = `exec python3 -u -c 'import sys,base64;exec(base64.b64decode(sys.argv[1]))' ${code}` +
          (cmdPath ? ` cmd=${cmdPath}` : "");
        const proc = spawn("ssh", [...SSH_OPTS, host, remote], {stdio: ["pipe", "pipe", "pipe"]});
        const w = {proc, pending: new Map(), buffer: "", stderr: "", ready: null};
        w.ready = new Promise((resolve, reject) => { w.onReady = resolve; w.onFail = reject; });
        w.ready.catch(() => {});
        // an SSH session that dies between "ready" and a write gives EPIPE here; unhandled, it took the whole service
        // (and every page's stream) down (Mac mini 2026-11-10 and 11-11). The exit handler answers the pending request.
        proc.stdin.on("error", () => {});
        proc.stderr.on("data", d => { w.stderr = (w.stderr + d).slice(-400); });
        proc.stdout.on("data", d => {
          w.buffer += d;
          for (let i; (i = w.buffer.indexOf("\n")) >= 0;) {
            const line = w.buffer.slice(0, i); w.buffer = w.buffer.slice(i + 1);
            let msg;
            try { msg = JSON.parse(line); } catch { continue; }
            if (msg.ready) {
              w.path = msg.path; w.supply = msg.supply; w.onReady(msg); showDriver(msg.driver);
              send({command: {path: msg.path, current: msg.current, supply: msg.supply}}); continue;
            }
            w.pending.get(msg.n)?.(msg); w.pending.delete(msg.n);
          }
        });
        proc.on("exit", code => {
          if (writer === w) { writer = null; writerDown = Date.now(); showDriver(null); }
          const error = w.stderr.trim().split("\n").pop() || `ssh exited ${code}`;
          w.onFail(new Error(error));
          for (const done of w.pending.values()) done({ok: false, error});
          w.pending.clear();
        });
        writer = w;
        return w;
      }
      async function command(req, ackS = ACK_S) {
        if (poweringOff()) throw new Error("A7Z is shutting down");
        const w = startWriter();
        await Promise.race([w.ready, new Promise((_, rej) => setTimeout(() => rej(new Error("A7Z did not answer in time")), ACK_S * 1000 + 4000))]);
        const n = ++seq;
        return new Promise(resolve => {
          const timer = setTimeout(() => { w.pending.delete(n); resolve({ok: false, error: "no answer from the A7Z writer"}); }, ackS * 1000);
          w.pending.set(n, msg => { clearTimeout(timer); resolve(msg); });
          w.proc.stdin.write(JSON.stringify({...req, n}) + "\n");
        });
      }
      // ── Head camera: one SSH gst session shared by every viewer, frames cut out by their Content-Length ──
      const viewers = new Set(), stabViewers = new Set();
      let stab = null;
      const part = jpeg => Buffer.concat([Buffer.from(`--${BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpeg.length}\r\n\r\n`), jpeg, Buffer.from("\r\n")]);
      // the stabilizer: frames in and out as a 4-byte length and a JPEG, motion figures on stderr
      function startStab() {
        if (stab || !stabViewers.size) return;
        const proc = spawn(python, [stabilizeScript], {stdio: ["pipe", "pipe", "pipe"]});
        const s = {proc, buf: Buffer.alloc(0), err: ""};
        stab = s;
        proc.stdin.on("error", () => {});
        proc.on("error", e => { s.err += `\n${e.message}`; });
        proc.stdout.on("data", d => {
          s.buf = Buffer.concat([s.buf, d]);
          while (s.buf.length >= 4 && s.buf.length >= 4 + s.buf.readUInt32BE(0)) {
            const n = s.buf.readUInt32BE(0), jpeg = s.buf.subarray(4, 4 + n);
            s.buf = s.buf.subarray(4 + n);
            for (const v of stabViewers) v.write(part(jpeg));
          }
        });
        proc.stderr.on("data", d => {
          s.err = (s.err + d).slice(-2000);
          for (const line of String(d).split("\n")) {
            try { const m = JSON.parse(line); if (m.stab) camSend({stab: m.stab}); } catch {}
          }
        });
        proc.on("close", code => {
          if (stab === s) stab = null;
          if (stabViewers.size) camSend({stab: {error: s.err.trim().split("\n").pop() || `stabilizer exited ${code}`}});
        });
      }
      let cam = null, camLinger = null, camRetry = null, camFrames = [], camLast = 0, camIdle = false, camWant = false;
      let camState = {state: "off", on: false};
      const camSend = patch => { camState = {...camState, ...patch}; send({camera: camState}); };
      function startCamera() {
        clearTimeout(camRetry);
        if (cam || !viewers.size || poweringOff()) return;
        const proc = spawn("ssh", [...SSH_OPTS, host, CAMERA_PIPELINE(camWant)], {stdio: ["pipe", "pipe", "pipe"]});
        const c = {proc, buf: Buffer.alloc(0), stderr: "", hold: camWant};
        cam = c; camLast = Date.now(); camFrames = []; camIdle = false;
        camSend({state: "starting", error: "", fps: 0});
        proc.stderr.on("data", d => {
          if (/a7z_cam: idle/.test(String(d))) { camLast = Date.now(); camIdle = true; }  // the A7Z camera is not running
          c.stderr = (c.stderr + String(d).replace(/a7z_cam: idle\n?/g, "")).slice(-600);
        });
        proc.stdout.on("data", d => {
          c.buf = Buffer.concat([c.buf, d]);
          for (;;) {
            const head = c.buf.indexOf("\r\n\r\n");
            if (head < 0) break;
            const length = /Content-Length: *(\d+)/i.exec(c.buf.subarray(0, head).toString("latin1"));
            if (!length) { c.buf = c.buf.subarray(head + 4); continue; }
            const end = head + 4 + Number(length[1]);
            if (c.buf.length < end) break;
            const jpeg = c.buf.subarray(head + 4, end);
            c.buf = c.buf.subarray(end);
            camLast = Date.now(); camFrames.push(camLast); camIdle = false;
            for (const v of viewers) if (!stabViewers.has(v)) v.write(part(jpeg));
            if (stabViewers.size) {
              startStab();
              if (stab?.proc.stdin.writableLength < 2e6) {   // a stalled stabilizer drops frames instead of queueing them
                const head = Buffer.alloc(4); head.writeUInt32BE(jpeg.length);
                stab.proc.stdin.write(Buffer.concat([head, jpeg]));
              }
            }
          }
          if (c.buf.length > 4e6) c.buf = Buffer.alloc(0);  // no header found in 4 MB: not our stream, start over
        });
        proc.on("exit", code => {
          if (cam === c) cam = null;
          const error = c.stderr.trim().split("\n").filter(l => !/quantum|store now|upgraded/.test(l)).pop() ?? "";
          if (!viewers.size) return camSend({state: "off", fps: 0, on: camWant = false});
          if (c.switched) return startCamera();   // the switch changed: reopen with or without --hold at once
          camSend({state: "closed", fps: 0, error: error || `a7z_cam --mjpeg exited ${code}`});
          camRetry = setTimeout(startCamera, 3000);
        });
      }
      setInterval(() => {
        if (!cam) return;
        const now = Date.now();
        camFrames = camFrames.filter(t => t > now - 2000);
        if (now - camLast > CAMERA_SILENT_S * 1000) { cam.stderr += "\nno new frame for 6 s"; cam.proc.kill(); return; }
        camSend({state: camFrames.length ? "streaming" : camIdle ? "idle" : "starting", fps: camFrames.length / 2});
      }, 1000).unref();
      // a Vite restart (config edit) builds a new bridge in the same process: end this one's SSH sessions
      server.httpServer?.on("close", () => {
        for (const p of [child, writer?.proc, cam?.proc, stab?.proc, altPick?.proc]) p?.kill();
        viewers.clear(); stabViewers.clear();
      });
      server.middlewares.use("/api/a7z/campower", (req, res) => {
        if (req.method !== "POST") { res.statusCode = 405; return res.end(); }
        camWant = new URL(req.originalUrl ?? req.url, "http://x").searchParams.get("on") === "1";
        camSend({on: camWant, state: camWant ? "starting" : camState.state});
        if (cam && cam.hold !== camWant) { cam.switched = true; cam.proc.kill(); }
        else startCamera();
        res.setHeader("Content-Type", "application/json");
        if (camWant) return res.end(JSON.stringify({ok: true, on: true}));
        // off: also a daemon this switch did not start (the boot service, another page, approach.py)
        const stop = spawn("ssh", [...SSH_OPTS, host, "~/.venvs/duck-policy/bin/python ~/rt/microduck-sim/guide/firmware/mac/a7z_cam.py --stop"],
          {stdio: ["ignore", "ignore", "pipe"]});
        let err = "";
        stop.stderr.on("data", d => { err += d; });
        stop.on("close", code => res.end(JSON.stringify(code === 0 ? {ok: true, on: false}
          : {ok: false, on: false, error: err.split("\n").filter(l => l && !/quantum|store now|upgraded/.test(l)).pop() ?? `exit ${code}`})));
      });
      server.middlewares.use("/api/a7z/camera", (req, res) => {
        res.writeHead(200, {"Content-Type": `multipart/x-mixed-replace; boundary=${BOUNDARY}`, "Cache-Control": "no-cache, no-store",
                            Connection: "keep-alive"});
        viewers.add(res); clearTimeout(camLinger);
        if (new URL(req.originalUrl ?? req.url, "http://x").searchParams.get("stab") === "1") { stabViewers.add(res); startStab(); }
        startCamera();
        req.on("close", () => {
          viewers.delete(res); stabViewers.delete(res);
          if (!stabViewers.size && stab) { stab.proc.kill(); camSend({stab: null}); }
          if (!viewers.size) camLinger = setTimeout(() => { clearTimeout(camRetry); cam?.proc.kill(); }, CAMERA_LINGER_S * 1000);
        });
      });

      // Boot self-check (robotics guide/firmware/pi/duck_selfcheck.py, duck-selfcheck.service): GET returns the A7Z's
      // latest.json; POST reruns it. The telemetry session holds the servo bus, i2c-7 and i2c-0 through duck_sense.py,
      // so a rerun stops it first and restarts it after; a brain on the A7Z keeps its devices (the check skips them).
      const SELFCHECK = "~/rt/microduck-sim/guide/firmware/pi/duck_selfcheck.py", SELFCHECK_OUT = "~/duck-logs/selfcheck/latest.json";
      let selfRun = null;
      const remote = (cmd, timeoutS) => new Promise(resolve => {
        const p = spawn("ssh", [...SSH_OPTS, host, cmd], {stdio: ["ignore", "pipe", "pipe"]});
        let out = "", err = "";
        const kill = setTimeout(() => p.kill(), timeoutS * 1000);
        p.stdout.on("data", d => { out += d; });
        p.stderr.on("data", d => { err += d; });
        p.on("close", code => { clearTimeout(kill); resolve({code, out, err: err.split("\n").filter(l => l && !/quantum|store now|upgraded/.test(l)).pop() ?? ""}); });
      });
      const parsed = r => { try { return {ok: true, record: JSON.parse(r.out)}; } catch { return {ok: false, error: r.err || "no boot check record yet"}; } };
      async function rerunSelfcheck() {
        paused = true;
        const old = child;
        if (old) { old.kill(); await new Promise(done => { old.once("exit", done); setTimeout(done, 3000); }); }
        await new Promise(done => setTimeout(done, 1500));   // duck_sense.py on the A7Z lets go of the bus and IMU
        try {
          return parsed(await remote(`DUCK_SELFCHECK_TRIGGER=app python3 ${SELFCHECK} >/dev/null 2>&1; cat ${SELFCHECK_OUT}`, 60));
        } finally {
          paused = false; start();
        }
      }
      server.middlewares.use("/api/a7z/selfcheck", async (req, res) => {
        let answer;
        if (req.method === "POST") {
          selfRun ??= rerunSelfcheck().finally(() => { selfRun = null; });
          answer = await selfRun;
          if (answer.ok) send({selfcheck: answer.record});
        } else {
          answer = parsed(await remote(`cat ${SELFCHECK_OUT}`, 10));
        }
        res.writeHead(answer.ok ? 200 : 502, {"Content-Type": "application/json"});
        res.end(JSON.stringify(answer));
      });

      // ── Pick-and-rise (Michael's method): ALT_PICK_VARIANTS on the A7Z, started and stopped by Dock to ball / Pick-rise ──
      let altPick = null, altPickState = null;
      const showAltPick = patch => { altPickState = {...altPickState, ...patch}; send({altPick: altPickState}); };
      function startAltPick(variant) {
        const v = ALT_PICK_VARIANTS[variant];
        const proc = spawn("ssh", [...SSH_OPTS, host, ALT_PICK_PIPELINE(v)], {stdio: ["pipe", "pipe", "pipe"]});
        const p = {proc, variant, buf: "", result: null, stopped: false};
        altPick = p;
        proc.stdin.on("error", () => {});
        showAltPick({state: "running", variant, line: `Starting ${v.script}…`, started: Date.now()});
        const lines = d => {
          p.buf += d;
          for (let i; (i = p.buf.indexOf("\n")) >= 0; p.buf = p.buf.slice(i + 1)) {
            const line = p.buf.slice(0, i).trim();
            if (!line || /quantum|store now|upgraded/.test(line)) continue;
            try { const r = JSON.parse(line); if (r && "ok" in r) { p.result = r; continue; } } catch { /* a log line */ }
            showAltPick({line});
          }
        };
        proc.stdout.on("data", lines);
        proc.stderr.on("data", lines);
        proc.on("exit", code => {
          if (altPick === p) altPick = null;
          const r = p.result;
          showAltPick({state: p.stopped ? "stopped" : r ? (r.ok ? "done" : "failed") : "failed",
            line: r ? `${r.ok ? "Succeeded" : "Failed"}: ${r.why}` : p.stopped ? "Stopped" : `${v.script} exited (${code})`, result: r});
        });
      }
      server.middlewares.use("/api/a7z/altpick", (req, res) => {
        if (req.method !== "POST") { res.statusCode = 405; return res.end(); }
        let body = "";
        req.on("data", d => { body += d; });
        req.on("end", async () => {
          const reply = (status, answer) => { res.writeHead(status, {"Content-Type": "application/json"}); res.end(JSON.stringify(answer)); };
          let r;
          try { r = JSON.parse(body); } catch { return reply(400, {ok: false, error: "request is not JSON"}); }
          if (r.op === "stop") {
            if (altPick) { altPick.stopped = true; altPick.proc.stdin.end(); setTimeout(() => altPick?.proc.kill(), 3000); }
            return reply(200, {ok: true, altPick: altPickState});
          }
          if (r.op !== "start" || !(r.variant in ALT_PICK_VARIANTS)) return reply(400, {ok: false, error: `unknown pick request ${body}`});
          if (altPick) return reply(409, {ok: false, error: "a pick is already running: stop it first"});
          if (picking()) return reply(409, {ok: false, picking: true, error: "A Ball pick (Shawn's) is running: press Stop first"});
          if (poweringOff()) return reply(502, {ok: false, error: "the A7Z is powering off"});
          if (macBrain()) return reply(502, {ok: false, error: "walk_wired.py is running on this Mac: the pick buttons only drive the brain on the A7Z"});
          const claim = await command({op: "claim", client: r.client}).catch(e => ({ok: false, error: e.message}));
          if (claim.busy) { showDriver(claim.driver); return reply(409, {ok: false, ...claim}); }
          if (!claim.ok) return reply(502, {ok: false, error: claim.error ?? "no answer from the A7Z"});
          startAltPick(r.variant);
          reply(200, {ok: true, altPick: altPickState});
        });
      });

      // Policy set (Shawn 2026-11-22: "遥控上最好显示每个活动调用的是什么模型 这样方便我们部署和调试"): GET returns
      // desktop/duck-models.py's answer, read-only over SSH: the running brain's --models directory (else the set the next
      // start loads), every *61.onnx's sha256 and the set's MANIFEST.json. One read at a time, kept MODELS_CACHE_S.
      // A set with no MANIFEST on the A7Z (copied by hand) gets its gate from this machine's deploy runs, when they hold the
      // same files: microduck_rl cmu/deploy/runs/<name>/suite-current.out (deploy_policy.py), as local_gate.
      let models = null, modelsRun = null;
      const localGate = answer => {
        if (!answer.ok || answer.manifest || !/^[\w-]+$/.test(answer.name ?? "")) return answer;
        try {
          const run = `${deployRuns}/${answer.name}`;
          const walk = answer.files?.["walk61.onnx"]?.sha256;
          if (!walk || createHash("sha256").update(readFileSync(`${run}/models/walk61.onnx`)).digest("hex") !== walk) return answer;
          const text = readFileSync(`${run}/suite-current.out`, "utf8").split("\n");
          const verdict = text.find(l => l.startsWith("verdict: "));
          if (!verdict) return answer;
          const variant = /variant current = ([^,]+)/.exec(text[0] ?? "")?.[1] ?? null;
          return {...answer, local_gate: {verdict, passed: verdict === GATE_PASS, variant,
            worse: text.filter(l => l.startsWith("  ") && l.includes(" worse: ")).map(l => l.trim().replace(/\s+worse:/, ":"))}};
        } catch { return answer; }  // no deploy runs on this machine, or none for this set
      };
      const readModels = () => new Promise(resolve => {
        const p = spawn("ssh", [...SSH_OPTS, host, "python3 -u -"], {stdio: ["pipe", "pipe", "pipe"]});
        let out = "", err = "";
        const kill = setTimeout(() => p.kill(), 15000);
        p.stdin.on("error", () => {});
        p.stdin.end(readFileSync(modelsScript));
        p.stdout.on("data", d => { out += d; });
        p.stderr.on("data", d => { err += d; });
        p.on("error", e => { err += `\n${e.message}`; });
        p.on("close", code => {
          clearTimeout(kill);
          try { resolve(localGate(JSON.parse(out.trim().split("\n").pop()))); }
          catch { resolve({ok: false, error: err.split("\n").filter(l => l && !/quantum|store now|upgraded/.test(l)).pop() ?? `exit ${code}`}); }
        });
      });
      server.middlewares.use("/api/a7z/models", async (req, res) => {
        if (req.method !== "GET") { res.statusCode = 405; return res.end(); }
        let answer;
        if (poweringOff()) answer = {ok: false, error: "A7Z is shutting down"};
        else if (models && Date.now() - models.at < MODELS_CACHE_S * 1000) answer = models.answer;
        else {
          modelsRun ??= readModels().then(a => { models = {at: Date.now(), answer: a}; return a; }).finally(() => { modelsRun = null; });
          answer = await modelsRun;
        }
        res.writeHead(answer.ok ? 200 : 502, {"Content-Type": "application/json", "Cache-Control": "no-store"});
        res.end(JSON.stringify(answer));
      });

      // ── Graceful power-off: the page's button, the Mac app's script ──
      const SHUTDOWN_STATES = {0: "off", 2: "unreachable"};
      function runShutdown() {
        const show = (state, line) => { shutdown = {state, line}; send({shutdown}); };
        show("running", "Connecting to A7Z…");
        // the script stops every Python program there: nothing here may start one again meanwhile
        for (const p of [child, writer?.proc, cam?.proc, altPick?.proc]) p?.kill();
        const proc = spawn("/bin/sh", [shutdownScript, host], {stdio: ["ignore", "pipe", "pipe"]});
        let buf = "", line = "", err = "", ended = false;
        const end = (code, why) => {
          if (ended) return;
          ended = true;
          show(SHUTDOWN_STATES[code] ?? "failed", why ?? (line || `shutdown script exit code ${code}`));
          start(); startCamera();   // reconnects by itself once the A7Z is powered again
        };
        proc.stdout.on("data", d => {
          buf += d;
          for (let i; (i = buf.indexOf("\n")) >= 0; buf = buf.slice(i + 1)) if ((line = buf.slice(0, i).trim())) show("running", line);
        });
        proc.stderr.on("data", d => { err = (err + d).slice(-300); });
        proc.on("error", e => end(null, `shutdown script failed to start: ${e.message}`));
        proc.on("close", code => end(code, line ? undefined : err.trim() || undefined));
      }
      server.middlewares.use("/api/a7z/shutdown", (req, res) => {
        if (req.method !== "POST") { res.statusCode = 405; return res.end(); }
        let body = "";
        req.on("data", d => { body += d; });
        req.on("end", async () => {
          const reply = (status, answer) => { res.writeHead(status, {"Content-Type": "application/json"}); res.end(JSON.stringify(answer)); };
          if (poweringOff()) return reply(200, {ok: true, shutdown});
          if (picking()) return reply(409, {ok: false, picking: true, error: "A ball pick is running: press Stop first"});
          let client;
          try { ({client} = JSON.parse(body)); } catch { return reply(400, {ok: false, error: "request is not JSON"}); }
          // no answer from the writer is no refusal: the script itself says whether the A7Z is there
          const claim = await command({op: "claim", client}).catch(() => ({}));
          if (claim.busy) { showDriver(claim.driver); return reply(409, {ok: false, ...claim}); }
          if (claim.ok === false && !claim.driver && claim.error?.includes("driver id")) return reply(400, claim);
          runShutdown();
          reply(200, {ok: true, shutdown});
        });
      });

      // ── Ball pick: pickrun.py on this machine, one at a time ──
      let pick = null, pickProc = null, pickWaiters = [];
      const picking = () => pick?.state === "running" || pick?.state === "stopping";
      const pickView = () => pick && {...pick, tail: undefined};
      const showPick = patch => { pick = {...pick, ...patch}; send({pick: pickView()}); };
      const isStop = r => r?.op === "set" && r.cmd && (["monitor", "off"].includes(r.cmd.mode)
        || (r.stop === true && r.cmd.mode === "walk" && !r.cmd.vx && !r.cmd.vy && !r.cmd.vtheta));
      // the page's normal stop for the mode the brain reports: zero walk marked stop in walk mode, else monitor (hold pose)
      const normalStop = () => lastBrain?.mode === "walk" ? {op: "set", cmd: {mode: "walk", vx: 0, vy: 0, vtheta: 0}, stop: true}
        : {op: "set", cmd: {mode: "monitor"}};
      const killPick = why => new Promise(done => {
        const proc = pickProc;
        if (!proc) return done();
        pick.ended_by = why;
        showPick({state: "stopping", line: `Stopping the pick (${why})…`});
        try { process.kill(-proc.pid, "SIGTERM"); } catch { proc.kill("SIGTERM"); }
        // pick_map runs on the A7Z under ssh without a terminal: killing the local ssh does not end it there
        const k = spawn("ssh", [...SSH_OPTS, host, "pkill -f pick_map.py; true"], {stdio: "ignore"});
        const t = setTimeout(() => k.kill(), 6000);
        k.on("error", () => {});
        k.on("close", () => { clearTimeout(t); done(); });
      });
      function startPick(client, dryRun, note) {
        const args = [pickScript, ...(dryRun ? ["--dry-run"] : ["--note", note])];
        const proc = spawn(pickPython, args, {stdio: ["ignore", "pipe", "pipe"], detached: true});
        pickProc = proc;
        pick = {state: "running", started: Date.now() / 1000, by: client.name ?? null, dry_run: dryRun,
          line: dryRun ? "Pick dry run: reading the robot state…" : "Picking… (Stop or Torque off ends it)"};
        send({pick: pickView()});
        let out = "", err = "";
        proc.stdout.on("data", d => { out = (out + d).slice(-20000); });
        proc.stderr.on("data", d => { err = (err + d).slice(-2000); });
        const renew = setInterval(() => command({op: "claim", client}).catch(() => {}), PICK_RENEW_S * 1000);
        const timeout = setTimeout(async () => {
          await killPick(`no result after ${PICK_TIMEOUT_S} s`);
          command(normalStop()).catch(() => {});
        }, PICK_TIMEOUT_S * 1000);
        const finish = code => {
          if (pickProc !== proc) return;
          pickProc = null; clearInterval(renew); clearTimeout(timeout);
          const lines = out.split("\n"), tail = lines.filter(l => l && !l.startsWith("PICKRUN_RESULT ")).slice(-25).join("\n");
          let e = null;
          const last = lines.reverse().find(l => l.startsWith("PICKRUN_RESULT "));
          try { e = last && JSON.parse(last.slice(15)); } catch { /* reported as failed below */ }
          const errLine = err.trim().split("\n").filter(l => !/Pseudo-terminal/.test(l)).pop();
          if (pick.ended_by) pick = {...pick, state: "stopped", line: `Pick stopped: ${pick.ended_by}; the robot got the stop`};
          else if (e) pick = {...pick, state: "done", line: pickLine(e)};
          else pick = {...pick, state: "failed", line: `Pick failed: ${errLine || `pickrun exit code ${code}`}`};
          pick = {...pick, ended: Date.now() / 1000, code, result: e?.result ?? null, summary: e,
            record: e?.record ?? null, results: e?.results ?? null, tail: [tail, err.trim()].filter(Boolean).join("\n")};
          send({pick: pickView()});
          for (const w of pickWaiters.splice(0)) w();
        };
        proc.on("error", e => { err += `\npickrun.py failed to start: ${e.message}`; finish(null); });
        proc.on("close", finish);
      }
      server.middlewares.use("/api/a7z/pick", (req, res) => {
        const reply = (status, answer) => { res.writeHead(status, {"Content-Type": "application/json", "Cache-Control": "no-store"}); res.end(JSON.stringify(answer)); };
        if (req.method === "GET") return reply(200, {ok: true, running: picking(), pick, script: pickScript, installed: existsSync(pickScript)});
        if (req.method !== "POST") { res.statusCode = 405; return res.end(); }
        let body = "";
        req.on("data", d => { body += d; });
        req.on("end", async () => {
          let r;
          try { r = JSON.parse(body || "{}"); } catch { return reply(400, {ok: false, error: "request is not JSON"}); }
          if (!r.client?.id) return reply(400, {ok: false, error: "The page sent no driver id, reload the page and try again"});
          if (picking()) return reply(409, {ok: false, running: true, error: "A pick is already running", pick: pickView()});
          if (altPick) return reply(409, {ok: false, running: true, error: `"${altPick.variant === "pickrise" ? "Pick-rise" : "Dock to ball"}" (Michael's) is running: press Stop first`});
          if (poweringOff()) return reply(409, {ok: false, error: "A7Z is shutting down"});
          if (!existsSync(pickScript)) return reply(502, {ok: false, error: `pickrun.py is not on this machine (${pickScript})`});
          if (macBrain()) return reply(409, {ok: false, error: "walk_wired.py is running on this Mac; the pick needs the A7Z brain"});
          const dryRun = r.dry_run === true;
          if (!dryRun) {
            const claim = await command({op: "claim", client: r.client}).catch(e => ({ok: false, error: e.message}));
            if (claim.busy) { showDriver(claim.driver); return reply(409, {ok: false, ...claim}); }
            if (!claim.ok) return reply(502, {ok: false, error: claim.error ?? "no answer from the A7Z writer"});
            showDriver(claim.driver);
            if (picking()) return reply(409, {ok: false, running: true, error: "A pick is already running", pick: pickView()});
          }
          startPick(r.client, dryRun, `phone remote (${String(r.client.name ?? "").slice(0, 40)})`);
          const wait = new URL(req.originalUrl ?? req.url, "http://x").searchParams.get("wait") === "1";
          if (wait) await new Promise(done => pickWaiters.push(done));
          reply(200, {ok: true, pick});
        });
      });

      server.middlewares.use("/api/a7z/cmd", (req, res) => {
        if (req.method !== "POST") { res.statusCode = 405; return res.end(); }
        let body = "";
        req.on("data", d => { body += d; });
        req.on("end", async () => {
          let answer, r;
          try {
            r = JSON.parse(body);
            if (!["set", "merge", "read", "take", "supply"].includes(r.op)) throw new Error(`unknown op ${r.op}`);
            if (picking() && r.op !== "read") {
              if (!isStop(r)) {
                res.writeHead(409, {"Content-Type": "application/json"});
                return res.end(JSON.stringify({ok: false, picking: true, error: "A ball pick is running: only Stop and Torque off are sent until it ends"}));
              }
              // the stop now, then end pickrun and pick_map, then the stop again over any last pick_map write
              await command({op: r.op, client: r.client, cmd: r.cmd, stop: r.stop}).catch(() => {});
              await killPick(r.cmd.mode === "off" ? "Torque off pressed" : "Stop pressed");
            }
            const start = r.start === true && (r.op === "set" || r.op === "merge");
            if (start && macBrain()) throw new Error("walk_wired.py is running on this Mac, so no second brain is started on the A7Z");
            const req = {op: r.op, client: r.client,
              ...(r.op === "set" ? {cmd: r.cmd, stop: r.stop} : r.op === "merge" ? {patch: r.patch} : r.op === "supply" ? {supply: r.supply} : {})};
            // the backpack switch may restart an idle brain, so it gets the start timeout
            // held-walk repeats (a walk with for_s): where a late one lost its time. page_gap = between the page's two
            // sends (its timer), arrive_gap = between their arrivals here (page timer + phone link), ack = the A7Z hop.
            const held = r.op === "set" && r.cmd?.mode === "walk" && r.cmd.for_s != null && (r.cmd.vx || r.cmd.vtheta);
            const t0 = Date.now();
            answer = await command(start ? {...req, start} : req, start || r.op === "supply" ? START_ACK_S : ACK_S);
            if (held) {
              const p = lastHeld, ack = Date.now() - t0;
              lastHeld = {t: t0, sent: r.sent_ms, id: r.client?.id};
              if (p && p.id === r.client?.id && t0 - p.t < 5000 && (t0 - p.t > 400 || ack > 300))
                appendFile(`${homedir()}/Library/Logs/microduck-remote-cmd.jsonl`, JSON.stringify({t: t0 / 1000,
                  arrive_gap_ms: t0 - p.t, page_gap_ms: r.sent_ms != null && p.sent != null ? r.sent_ms - p.sent : null,
                  ack_ms: ack, for_s: r.cmd.for_s, client: r.client?.name}) + "\n", () => {});
            }
            if ("driver" in answer) showDriver(answer.driver);
            if (answer.ok && r.op === "supply" && writer) writer.supply = answer.supply;
          } catch (e) {
            answer = {ok: false, error: e.message};
          }
          if (answer.ok && r?.op === "supply") send({command: {path: writer?.path, supply: answer.supply}});
          else if (answer.ok && r?.op !== "take") send({command: {path: writer?.path, current: answer.wrote ?? answer.current, supply: writer?.supply}});
          res.writeHead(answer.ok ? 200 : answer.busy ? 409 : 502, {"Content-Type": "application/json"});
          res.end(JSON.stringify({...answer, path: writer?.path}));
        });
      });
    },
  };
}
