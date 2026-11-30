// The remote's pick-and-rise buttons, Dock to ball and Pick-rise (POST /api/a7z/altpick): a real bridge in a Vite server,
// a stand-in `ssh` that runs the remote command on this machine, duck-command.py for the lease, a stand-in seepick.py under
// the A7Z's ~/rt/microduck-sim/guide/firmware/mac path and a stand-in pickrise.py under the staging tree step.sh installs
// (~/dock-stage/microduck-sim/guide/firmware/mac). Checks each button's folder, script and arguments (ALT_PICK_VARIANTS),
// the states every page sees ({"altPick": ...}: running -> done from the result line), the lease refusal, one pick at a
// time, and that a stop reaches the script as SIGTERM (its own stop command is its business: test_hold_on.py).
// Shawn's Ball pick (POST /api/a7z/pick, pickrun.py) is pick-bridge.test.mjs.
import assert from "node:assert/strict";
import {mkdtempSync, writeFileSync, readFileSync, mkdirSync, chmodSync, symlinkSync} from "node:fs";
import {execFileSync} from "node:child_process";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const A = {id: "a", name: "Michael"}, B = {id: "b", name: "Teammate"};
const here = p => fileURLToPath(new URL(p, import.meta.url));
const sleep = ms => new Promise(done => setTimeout(done, ms));
const dir = mkdtempSync(join(tmpdir(), "duck-altpick-"));
const cmdFile = join(dir, "duck_cmd.json"), argsLog = join(dir, "args");
writeFileSync(cmdFile, JSON.stringify({mode: "monitor"}));
writeFileSync(join(dir, "ssh"), `#!/usr/bin/env bash
while [[ $1 == -* ]]; do [[ $1 == -T ]] && shift || shift 2; done
shift
case "$*" in *duck-telemetry*|*a7z_cam*) exit 1;; esac
exec bash -c "$*"
`);
chmodSync(join(dir, "ssh"), 0o755);
mkdirSync(join(dir, ".venvs/duck-policy/bin"), {recursive: true});
symlinkSync(execFileSync("which", ["python3"]).toString().trim(), join(dir, ".venvs/duck-policy/bin/python"));
// a script that logs its folder, name and arguments, prints two phases and a result; the "slow" file makes it wait for SIGTERM
const standIn = `import json, os, signal, sys, time
open(${JSON.stringify(argsLog)}, "a").write(("stage" if "dock-stage" in os.getcwd() else "live") + " " + " ".join(sys.argv) + "\\n")
def term(*_):
    print("interrupted: monitor written (hold the pose)", flush=True)
    print(json.dumps({"ok": False, "why": "interrupted"}), flush=True)
    sys.exit(0)
signal.signal(signal.SIGTERM, term)
print("[1.0] start -> aim", flush=True)
if os.path.exists(${JSON.stringify(join(dir, "slow"))}):
    time.sleep(30)
print("[4.0] pick -> done: hold-on 5.0 s: holding, monitor", flush=True)
print(json.dumps({"ok": True, "why": "hold-on 5.0 s: holding, monitor", "tries": 1, "attempts": []}), flush=True)
`;
const live = join(dir, "rt/microduck-sim/guide/firmware/mac"), stage = join(dir, "dock-stage/microduck-sim/guide/firmware/mac");
for (const d of [live, stage]) mkdirSync(d, {recursive: true});
writeFileSync(join(live, "seepick.py"), standIn);
writeFileSync(join(stage, "pickrise.py"), standIn);
process.env.PATH = `${dir}:${process.env.PATH}`;
process.env.MICRODUCK_CMD_PATH = cmdFile;
process.env.MICRODUCK_ROBOT_HOST = "fake-a7z";
process.env.HOME = dir;
delete process.env.MICRODUCK_A7Z_MAC;
delete process.env.MICRODUCK_A7Z_STEP_MAC;

const {createServer} = await import("vite");
const {a7zBridge, ALT_PICK_VARIANTS} = await import("../a7z-bridge.mjs");
const server = await createServer({configFile: false, root: here(".."), logLevel: "silent",
  plugins: [a7zBridge({script: here("../../desktop/duck-telemetry.py"), commandScript: here("../../desktop/duck-command.py"),
    stabilizeScript: here("../../desktop/duck-stabilize.py"), shutdownScript: here("../../desktop/duck-shutdown.sh")})],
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
        if (m.altPick) seen.push(m.altPick);
      }
    }
  } catch { /* aborted at the end */ }
})();
const post = async (path, body) => {
  const r = await fetch(`${base}${path}`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  return {status: r.status, ...(await r.json())};
};
const until = async (pred, what, ms = 15000) => {
  for (const t0 = Date.now(); Date.now() - t0 < ms; await sleep(100)) if (pred()) return;
  assert.fail(`timed out waiting for ${what}; altPick states seen: ${JSON.stringify(seen.map(p => p.state))}`);
};
const runs = () => readFileSync(argsLog, "utf8").trim().split("\n");
writeFileSync(argsLog, "");

try {
  // the two buttons: the dock from the live tree (or MICRODUCK_A7Z_MAC), the pick-rise demo from step.sh's staging tree
  assert.deepEqual(Object.keys(ALT_PICK_VARIANTS).sort(), ["dock", "pickrise"]);
  assert.equal(ALT_PICK_VARIANTS.dock.script, "seepick.py");
  assert.equal(ALT_PICK_VARIANTS.dock.args, "--color orange --dock-only");
  assert.equal(ALT_PICK_VARIANTS.pickrise.script, "pickrise.py");
  assert.match(ALT_PICK_VARIANTS.pickrise.dir, /dock-stage/);

  // unknown variants, the removed T2 buttons included: refused before anything runs
  for (const variant of ["r9", "r1", "baseline"])
    assert.equal((await post("/api/a7z/altpick", {op: "start", variant, client: A})).status, 400);

  // "Dock to ball" runs to its result line; every page sees running, then done with the result
  let a = await post("/api/a7z/altpick", {op: "start", variant: "dock", client: A});
  assert.equal(a.ok, true, JSON.stringify(a));
  await until(() => seen.some(p => p.state === "done"), "dock done");
  assert.deepEqual(runs(), ["live seepick.py --color orange --dock-only"]);
  assert.equal(seen[0].state, "running");
  assert.equal(seen.at(-1).variant, "dock");
  assert.match(seen.at(-1).line, /Succeeded/);
  assert.ok(seen.some(p => /pick -> done/.test(p.line ?? "")), "the script's log lines reach the page");

  // "Pick-rise" runs pickrise.py from the staging tree, not the live one (no pickrise.py there)
  seen.length = 0;
  a = await post("/api/a7z/altpick", {op: "start", variant: "pickrise", client: A});
  assert.equal(a.ok, true, JSON.stringify(a));
  await until(() => seen.some(p => p.state === "done"), "pick-rise done");
  assert.equal(runs().at(-1), "stage pickrise.py");
  assert.equal(seen.at(-1).variant, "pickrise");
  assert.match(seen.at(-1).line, /Succeeded/);

  // A holds the lease: B's pick is refused with the driver's name, and nothing runs
  a = await post("/api/a7z/altpick", {op: "start", variant: "dock", client: B});
  assert.equal(a.status, 409);
  assert.equal(a.driver?.name, "Michael");
  assert.equal(runs().length, 2);

  // a long Pick-rise: a second start of either button is refused, Shawn's Ball pick too, Stop ends it through SIGTERM
  writeFileSync(join(dir, "slow"), "");
  seen.length = 0;
  a = await post("/api/a7z/altpick", {op: "start", variant: "pickrise", client: A});
  assert.equal(a.ok, true, JSON.stringify(a));
  await until(() => seen.some(p => /start -> aim/.test(p.line ?? "")), "pick-rise running");
  assert.equal((await post("/api/a7z/altpick", {op: "start", variant: "dock", client: A})).status, 409);
  const ball = await post("/api/a7z/pick", {client: A});
  assert.equal(ball.status, 409, JSON.stringify(ball));
  assert.match(ball.error, /Pick-rise/);
  await post("/api/a7z/altpick", {op: "stop", client: A});
  await until(() => seen.some(p => p.state === "stopped"), "stopped");
  assert.ok(seen.some(p => /interrupted/.test(p.line ?? "")), "pickrise.py got SIGTERM and ran its own stop");
  console.log("altpick-bridge: ok");
} finally {
  ctl.abort();
  await server.close();
}
process.exit(0);
