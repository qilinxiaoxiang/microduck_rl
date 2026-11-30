// The phone remote's Pick ball (POST /api/a7z/pick): a real bridge in a Vite server, a stand-in `ssh` that runs
// duck-command.py on this machine and logs every session, and a stand-in pickrun.py (its name decides how it behaves).
// Checks: a pick starts once and a second is refused, the page's own commands are refused while it runs but a stop is
// written before and after the pick is killed (and pick_map is killed on the A7Z), another driver blocks the start, the
// result line, and a pickrun that fails. Nothing here talks to a robot.
import assert from "node:assert/strict";
import {mkdtempSync, writeFileSync, readFileSync, chmodSync, existsSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const A = {id: "a", name: "Shawn"}, B = {id: "b", name: "Teammate"};
const here = p => fileURLToPath(new URL(p, import.meta.url));
const sleep = ms => new Promise(done => setTimeout(done, ms));
const dir = mkdtempSync(join(tmpdir(), "duck-pick-"));
const cmdFile = join(dir, "duck_cmd.json"), log = join(dir, "log"), runs = join(dir, "runs");
writeFileSync(cmdFile, JSON.stringify({mode: "walk", vx: 0, vy: 0, vtheta: 0}));
writeFileSync(log, "");
writeFileSync(runs, "");
writeFileSync(join(dir, "ssh"), `#!/bin/bash
while [[ $1 == -* ]]; do [[ $1 == -T ]] && shift || shift 2; done
shift
case "$*" in *duck-telemetry*|*a7z_cam*) exit 1;; *pick_map*) echo "remote: $*" >> ${log}; exit 0;; esac
exec bash -c "$*"
`);
chmodSync(join(dir, "ssh"), 0o755);
// stand-in pickrun: --note carries the page's name, which picks the behaviour
const fake = join(dir, "pickrun.py");
writeFileSync(fake, `import json, sys, time
note = " ".join(sys.argv[1:])
open(${JSON.stringify(runs)}, "a").write(note + "\\n")
if "--dry-run" in sys.argv:
    print("dry run, nothing written or started")
    print("PICKRUN_RESULT " + json.dumps({"result": "dry-run", "plan": ["x"], "results": "/r/results.jsonl"}))
    sys.exit(0)
if "Archive" in note:
    print('PICKRUN_RECORDED {"result":"叼住", "jaw_deg":10.5}', flush=True)
    time.sleep(0.7)
    sys.stdout.write("PICKRUN_ARCH"); sys.stdout.flush(); time.sleep(0.1)
    print('IVING {"result":"摔倒", "max_tilt_after_handback_deg":34}', flush=True)
    time.sleep(1.0)
    print('PICKRUN_RESULT {"result":"摔倒", "record":"/r/archive-record"}', flush=True)
    sys.exit(0)
if "Broken" in note:
    print("A7Z unreachable", file=sys.stderr); sys.exit(1)
time.sleep(30 if "Slow" in note else 1.5)
print("开始：找球、量位置、叼一次 ...")
print("PICKRUN_RESULT " + json.dumps({"stamp": "1128-210000", "result": "叼住", "ahead_cm": 3.2, "left_cm": -0.5,
      "jaw_deg": 12.04, "record": "/r/1128-210000", "results": "/r/results.jsonl"}, ensure_ascii=False))
`);
process.env.PATH = `${dir}:${process.env.PATH}`;
process.env.MICRODUCK_CMD_PATH = cmdFile;
process.env.MICRODUCK_ROBOT_HOST = "fake-a7z";
process.env.HOME = dir;

const {createServer} = await import("vite");
const {a7zBridge, pickLine} = await import("../a7z-bridge.mjs");
const server = await createServer({configFile: false, root: here(".."), logLevel: "silent",
  plugins: [a7zBridge({script: here("../../desktop/duck-telemetry.py"), commandScript: here("../../desktop/duck-command.py"),
    stabilizeScript: here("../../desktop/duck-stabilize.py"), shutdownScript: here("../../desktop/duck-shutdown.sh"),
    pickScript: fake, pickPython: "python3"})],
  server: {host: "127.0.0.1", port: 0, hmr: false}});
await server.listen();
const base = `http://127.0.0.1:${server.httpServer.address().port}`;
const seen = [], ctl = new AbortController();
const stream = await fetch(`${base}/api/a7z/stream`, {signal: ctl.signal});
(async () => {
  let text = "";
  try {
    for await (const chunk of stream.body) {
      text += Buffer.from(chunk).toString();
      for (let i; (i = text.indexOf("\n\n")) >= 0; text = text.slice(i + 2)) {
        const m = JSON.parse(text.slice(0, i).replace(/^data: /, ""));
        if (m.pick) seen.push(m.pick);
      }
    }
  } catch { /* closed below */ }
})();
const post = async (path, body) => {
  const r = await fetch(base + path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  return {status: r.status, ...(await r.json())};
};
const get = async path => (await fetch(base + path)).json();
const until = async (test, what, ms = 15000) => {
  for (const t0 = Date.now(); Date.now() - t0 < ms; await sleep(100)) if (await test()) return;
  assert.fail(`timed out: ${what}`);
};
const cmd = () => JSON.parse(readFileSync(cmdFile));
const walk = {mode: "walk", vx: 0.25, vy: 0, vtheta: 0, for_s: 1.5};

// no driver id: refused before anything runs
assert.equal((await post("/api/a7z/pick", {})).status, 400);
assert.equal((await get("/api/a7z/pick")).running, false);

// start: answered at once as running, a second press refused, the page's own commands refused while it runs
let a = await post("/api/a7z/pick", {client: A});
assert.equal(a.status, 200);
assert.equal(a.pick.state, "running");
const again = await post("/api/a7z/pick", {client: A});
assert.equal(again.status, 409);
assert.match(again.error, /already running/);
const during = await post("/api/a7z/cmd", {op: "set", cmd: walk, client: A});
assert.equal(during.status, 409);
assert.match(during.error, /pick is running/);
assert.equal(cmd().vx, 0, "a walk was written during the pick");
assert.equal((await post("/api/a7z/cmd", {op: "merge", patch: {quack: "new"}, client: A})).status, 409);
// the lease is the presser's (another bridge's page would be refused by duck-command.py)
assert.equal((await post("/api/a7z/cmd", {op: "read"})).ok, true);
await until(async () => (await get("/api/a7z/pick")).pick?.state === "done", "the pick ends");
let s = (await get("/api/a7z/pick")).pick;
assert.equal(s.result, "叼住");
assert.equal(s.line, "Pick: held · ball 3.2 cm ahead of the toes, 0.5 cm right · jaw 12.0 deg");
assert.equal(s.record, "/r/1128-210000");
assert.equal(s.results, "/r/results.jsonl");
assert.match(s.tail, /开始/);
assert.ok(seen.some(p => p.state === "running") && seen.at(-1).state === "done", "pages saw running, then done");
assert.equal(readFileSync(runs, "utf8").trim().split("\n").length, 1, "the second press started pickrun again");
assert.match(readFileSync(runs, "utf8"), /--note phone remote \(Shawn\)/);
// after the pick the page drives again
assert.equal((await post("/api/a7z/cmd", {op: "set", cmd: walk, client: A})).ok, true);

// stop during a pick: the stop is written, pickrun ends, pick_map is killed on the A7Z, the stop stays
a = await post("/api/a7z/pick", {client: {id: "a", name: "Slow"}});
assert.equal(a.status, 200);
await sleep(300);
const stop = await post("/api/a7z/cmd", {op: "set", cmd: {mode: "monitor"}, client: {id: "a", name: "Slow"}});
assert.equal(stop.ok, true);
assert.deepEqual(cmd(), {mode: "monitor"});
assert.match(readFileSync(log, "utf8"), /remote: pkill -f pick_map\.py/);
await until(async () => (await get("/api/a7z/pick")).pick?.state === "stopped", "the pick is stopped");
s = (await get("/api/a7z/pick")).pick;
assert.match(s.line, /^Pick stopped: Stop pressed/);
assert.ok(Date.now() / 1000 - s.started < 10, "pickrun was not killed (it sleeps 30 s)");

// someone else driving: refused, pickrun not started
const before = readFileSync(runs, "utf8");
assert.equal((await post("/api/a7z/cmd", {op: "set", cmd: walk, client: B})).status, 409, "the lease is still A's");
await post("/api/a7z/cmd", {op: "take", client: B});
assert.equal((await post("/api/a7z/cmd", {op: "set", cmd: walk, client: B})).ok, true);
a = await post("/api/a7z/pick", {client: A});
assert.equal(a.status, 409);
assert.match(a.error, /Teammate is driving/);
assert.equal(readFileSync(runs, "utf8"), before, "pickrun ran while someone else drove");
await post("/api/a7z/cmd", {op: "set", cmd: {mode: "monitor"}, client: A});  // a stop hands the lease back

// pickrun fails: state failed with its last error line
a = await post("/api/a7z/pick?wait=1", {client: {id: "a", name: "Broken"}});
assert.equal(a.pick.state, "failed");
assert.equal(a.pick.line, "Pick failed: A7Z unreachable");

// dry run (the deploy check): no lease claim, waits for the answer
a = await post("/api/a7z/pick?wait=1", {client: B, dry_run: true});
assert.equal(a.pick.state, "done");
assert.equal(a.pick.line, "Pick: dry run (nothing moved)");
assert.match(readFileSync(runs, "utf8").trim().split("\n").at(-1), /^--dry-run$/);

// The saved bite record may be corrected by post-handback motion. Release only once that check finishes.
const earlier = post("/api/a7z/pick?wait=1", {client: {id: "a", name: "Archive"}});
await until(() => seen.some(p => p.summary?.jaw_deg === 10.5 && p.state === "running"), "held record streams before saving");
assert.equal((await post("/api/a7z/pick", {client: A})).status, 409);
await until(() => seen.some(p => p.state === "archiving" && p.result === "摔倒"), "fall correction reaches the phone");
const newer = await post("/api/a7z/pick", {client: A});
assert.equal(newer.status, 200);
assert.equal(newer.pick.state, "running");
const firstDone = await earlier;
assert.equal(firstDone.pick.state, "done");
assert.equal(firstDone.pick.record, "/r/archive-record");
assert.equal((await get("/api/a7z/pick")).pick.started, newer.pick.started, "older archive cannot overwrite subsequent pick");
await until(async () => (await get("/api/a7z/pick")).pick.state === "done", "second pick ends");

assert.equal(pickLine({result: "摔倒", why: "x"}), "Pick: fell · reason: x");
assert.equal(pickLine({result: "没开始", why: "舵机没上力", why_en: "servo torque is off"}), "Pick: not started · reason: servo torque is off");
assert.equal(pickLine({result: "中途停", why: "大脑切走了"}), "Pick: stopped midway · reason: see the run record");
assert.ok(existsSync(fake));
ctl.abort();
await server.close();
console.log("pick-bridge: ok");
process.exit(0);
