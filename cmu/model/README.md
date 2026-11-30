# CMU robot model: masses and looks

> **Which model to use.** `current`. [`current.json`](current.json) is the single pointer to the robot as it is now:
> its variant (`battery-v2m5-w918-20261123` since 2026-11-23: the backpack with the 2S 3000 mAh battery,
> [../hardware/battery-backpack-3000mah/](../hardware/battery-backpack-3000mah/README.md), drawn by `visual-20261122/`,
> total mass matched to the robot weighed at 918 g; `battery-v2m5-20261121`, the same robot at the 1034.76 g estimate,
> was current 2026-11-22 to 11-23),
> mass manifest with sha256, and visual layer. Use the `-CMU-Current`
> training tasks, `apply_masses.py --variant current` (the default), `sim_suite.py --variant current` (the default)
> and `brain_sim_check.py --model asbuilt --manifest current`; `visual.current_model()` and
> `visual.current_manifest_path()` read it from code. The dated variants (`asbuilt`, `plugged`, `battery`,
> `battery-20261104`, the robot from 2026-11-04 to 11-22, `battery-v2m5-20261121`) are history. A newer robot gets a new dated variant and a
> `current.json` update in one commit.

**Current handoff (2026-11-04):** [dated battery model and status](STATUS-2026-11-04.md), [standing/bending scans](scans/2026-11-04/README.md). The `battery-20261104` variant has separately versioned geometry and component estimates. The older `plugged` and `battery` variants and the historical descriptions below remain reproducible baselines; their “today” wording refers to their original dates.

Pollen's MJCF describes Pollen's duck. Our robot carries a head computer, a bench power box or a battery backpack, cables, printed parts and screws that the official bodies do not. This directory turns the measured and estimated extras into signed point masses on the official bodies, so the simulation and the training variants use the robot that exists. All positions are in the official MJCF body frames (metres); all numbers are read from the files named below, never from memory.

![Dated articulated model in MuJoCo](preview-20261104.png)

The preview is the model HOME pose; loose cable routing and the scan-to-body transform are not calibrated.

## Load the dated model

No credentials or robot connection are needed. From the repository root, check scan integrity, load the articulated scene and compare its inertias with the generated component manifest:

```bash
uv run --no-project --with mujoco==3.10.0 python cmu/model/check_delivery.py
```

Success prints both scan checks and a JSON result for `battery-20261104` with 14 actuators. `physical_acceptance: false` means this is a compiled estimated model, not a completed robot trial.

For reinforcement learning on a CUDA machine, use the dated task and start with the repository's five-iteration smoke test:

```bash
uv sync --extra cmu
uv run train Mjlab-Velocity-Flat-MicroDuck-CMU-Battery-20261104 --env.scene.num-envs 64 --agent.max_iterations 5
```

The rough-terrain counterpart replaces `Flat` with `Rough`. Both use `variants/battery-20261104.json`, its generated manifest, and `visual-20261104/`; the older `Battery` task remains unchanged. Export policies through `scripts/export.py` as described in the root README. Model loading and task registration are checked on CPU; a new GPU training run and robot deployment are not part of this model update.

The model retains the walking baseline’s existing contact geometry. The new backpack/head shapes are visual meshes with updated component inertias; their detailed self-contact has not been rebuilt from the scan. Use a separately validated collision model before studying impacts, clearance or pickup contacts.

For a standard MuJoCo viewer, open `cmu/model/scenes/scene_battery-20261104.xml`. Keep the checkout intact: its mesh paths point to the bundled body assets. Regenerate its estimated masses and scene after editing the dated source variant:

```bash
uv run python cmu/model/make_variants.py
uv run python cmu/model/apply_masses.py --variant battery-20261104 --out cmu/model/scenes/scene_battery-20261104.xml
```

## Files

- `apply_masses.py`: the shared function `apply_parts_to_spec(spec, parts)` (the arithmetic of `cmu/finetune/modal/finetune_worker.py::apply_asbuilt_masses`: parallel-axis sum of signed parts, written back as explicit `fullinertia` on each touched body), `variant_parts(variant)` (the full part list of a variant, with the 90 g NP-F970 battery removal from `cmu/whole/electrical/existing-model-mass-audit.json` added to every variant), `battery_removal_part`, `load_manifest`, and a CLI that reports mass and centre of mass and writes a standalone MJCF scene.
- `variants/plugged.json` and `variants/battery.json`: the delta lists (parts removed by id or id prefix, parts added) on top of the 2026-10-15 as-built manifest `cmu/whole/dynamics/asbuilt-20261015/asbuilt-mass-manifest.json`. `battery.json` builds on `plugged.json`. Edit these, never the generated manifests.
- `make_variants.py`: writes `manifests/plugged.json` and `manifests/battery.json` (same schema as the base manifest: a `parts` list, a `build` string that names the variant and the derivation, a `derived` block with the removed and added ids and grams) and prints the mass and centre of mass of the four models.
- `manifests/*.json`: generated, committed; what teammates and the training variants load.
- `scenes/scene_plugged.xml` and `scenes/scene_battery.xml`: standalone MJCF scenes written by the CLI for any MuJoCo tool (viewer, `mujoco.MjModel.from_xml_path`). They start from `src/mjlab_microduck/robot/microduck/scene.xml`, which includes `robot_groundcontact.xml` (the curated floor-contact collision set) and the INIT, STAND, SIT and FOLD keyframes; collision geoms, the 7 sites and the keyframes are untouched. The `head_camera` and `mouth_tip` sites live only in `robot_allcollisions.xml` and are not in these scenes. The mesh directory is written relative to the scene file, so the files load from this checkout without copying assets.
- `visual/`, `fitted.json`, `make_visual.py`, `saddle_d022.py`, `visual.py`, `export_web.py`, `test_visual.py`: the robot's looks (section below).
- `sole/`: the foot sole study and the 1:1 wrap template (its own README).
- `../../src/mjlab_microduck/tasks/cmu_asbuilt.py`: the task hook. It wraps the velocity robot's `spec_fn` so the variant parts are applied before mjlab compiles; observations, rewards, DR and actuators stay Pollen's. Registered at the end of `tasks/__init__.py`.

## How the robot looks (one model everywhere)

Every simulator draws the CMU robot as it is today, never Pollen's duck: our printed parts in their filament colours (colour scheme C), the 2026-10-20 A7Z head shells (no microphones) with the A7Z moved out to the D-022 roof saddle since 2026-10-26 (saddle body white, the board drawn by `saddle_d022.py`; no saddle lid, no 6530B), the rear converter box with its lid (on since 2026-10-26), the V1.24/V1.25 two-half ankles on the V1.22 sleeves and the V1.22 slip-fit feet. Only visual geoms change; collision geoms, inertials, joints, sites and keyframes stay Pollen's, and `test_visual.py` checks that masses, inertias, contact geoms and a 2 s rollout are bit-identical with and without the swap.

- `fitted.json`: what is on the robot now, on top of the assembly guide's whole-robot data (`guide/data/guide-data.json` in the robotics checkout): parts not fitted, colours that differ from the guide (thighs white), prints that differ from the guide's current revision or are pinned against it (`part_files`: the two-half ankle and slip-fit feet, and the A7Z head shells while the guide carries the extension head), parts the guide no longer carries (`extra_parts`: the ankle sleeves), extension parts left off (`not_fitted`: roof saddle, microphones, speaker box, USB camera), `frozen` head electronics kept as the 2026-10-20 meshes because their source data is gone, the jaw hinge, and the `battery` variant (backpack on, bench box off). Edit this file when the robot changes, then rerun the two scripts below.
- `make_visual.py` (cad venv: `/tmp/microduck-cad-venv/bin/python cmu/model/make_visual.py`): assigns every guide part to the official body whose meshes lie closest at the zero pose, moves it into that body frame, merges per body and colour, reduces each merged mesh, and writes `visual/meshes/*.stl` and `visual/visual.json` (the `frozen` groups are read from `visual/frozen/`). A reduction is accepted only if no edge-collapsed vertex lies more than 0.4 mm off the unreduced surface; fast_simplification's default setting put spikes up to 12 mm under the feet (through the floor) and elsewhere, so a failing result is redone with gentler settings and the mesh stays unreduced if none passes. Meshes that differ in the battery variant get a `__battery` file; the rest are shared.
- `visual.py`: `apply_visual_to_spec(spec, variant="")` swaps the official visual geoms for ours in any `MjSpec`. Used by `apply_masses.py --out` (the `scenes/` files), `whole/delay-repair-20260912/evaluate_delay.py::load` and `whole/dynamics/evaluate.py::load` (so `brain_sim_check.py`, `pickup_sim.py` and the sim suite), and `mac/pose_snapshot.py`.
- `export_web.py`: reads the visual path from `current.json` and writes the browser simulator and remote's shared assets to `microduck-simulator/app/public/robot/cmu/{kinematics.json,cmu.glb}` (official body tree, reduced visual meshes, linear-space colours, the jaw hinge). Refresh the assets and `MESH_VERSION` in `app/src/game/duck.js` together when the current visual changes. Browser physics keeps the official collision meshes.
- Foot contact: the V1.22 slip-fit foot bottom (drawn mesh: lowest point 0.5 mm into the floor at stand, the same as the collision foot's soft-contact depth) lies within 0.16 mm of the official `sole_*` + `foot_*` collision surface over the bottom 3 mm (sim contacts reach 1.6 mm above the flat), so the official foot collision already is our foot and stays.

## Variants

- `official`: Pollen's model as exported, no parts.
- `asbuilt`: the robot as built on 2026-10-15 (V1.8 prints, V1.9 rear pack, bench box without lid with two XL4015 and the 5991 PD board, Pi Zero W head with the V1.9 cap and audio), battery removed. This is what `cmu/mac/brain_sim_check.py --model asbuilt` without `--manifest` and the fine-tune worker's default use: the base manifest.
- `plugged`: today's robot on the bench supply. `asbuilt` with the Pi Zero W (9.3 g) replaced by the Radxa Cubie A7Z (18 g, estimate) at the former Pi position and the AC019 antenna (1.5 g, estimate) at the cap's centre of mass, plus the bench box's rear lid, on since 2026-10-26 (7.80 g, the slicer model mass of `rear_lid` in the V1.20 Orange Elegoo G-code, at the mesh centre of mass with mesh inertia) and its four M2 x 10 (0.316 g each, steel estimate): 9.06 g. Since 2026-10-26 the A7Z is on the roof saddle: the A7Z (18 g), its header (2.5 g) and the antenna (1.5 g) sit on `trunk_base` at the D-022 board and rear-wall positions, the saddle body is added (17.74 g, the slicer model mass of `saddle_body` on the V1.33 White Elegoo plate, mesh centre of mass and inertia), the three Pi-era board screws and the CSI ribbon leave the head, and the IMU, UART, 5 V and five amplifier leads are re-run to the saddle header from the guide routes (same g/mm and end masses as the base entries, split by nearest body): +11.90 g net. Not modelled because their fit is not recorded: the saddle lid (5.92 g slicer), the four M2 x 4 board screws, the U20CAM and its cable (the 4 g camera entry stays in the head as before). The Camera Module 3 entry (4 g) stands in for the fitted Radxa Camera 13M 214, which is of the same order and not weighed.
- `battery`: the robot on the 2S battery backpack (D-010). `plugged` with the bench box removed (frame, rear lid, two XL4015, 5991, their screws, the 15 V and 7 V leads: 68.57 g) and the backpack parts from the 2026-10-15 plan added on `trunk_base` (frame 16.05 g, cap 8.05 g, Tattu 2S 650 43 g, switch 14 g, DFR1202 6 g, plugs and leads 10 g: 97.1 g), all plan estimates.

## Use

Train the velocity recipe on a variant (the four task ids are `Mjlab-Velocity-{Flat,Rough}-MicroDuck-CMU-{Plugged,Battery}`; each has its own experiment name, `microduck_velocity_cmu_plugged` or `_battery`):

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck-CMU-Plugged --env.scene.num-envs 64 --agent.max_iterations 5   # smoke test first
uv run train Mjlab-Velocity-Flat-MicroDuck-CMU-Plugged --env.scene.num-envs 4096
```

Report a model and write a scene for other tools:

```bash
uv run --no-sync python cmu/model/apply_masses.py --variant battery --out cmu/model/scenes/scene_battery.xml
uv run --no-sync python cmu/model/make_variants.py      # regenerate manifests/ after editing variants/
uv run --no-sync --with pytest pytest tests/test_cmu_asbuilt_cfg.py
```

In Python: `parts = variant_parts("battery"); apply_parts_to_spec(spec, parts)` on any `mujoco.MjSpec` of the official robot (all official exports share the same bodies and inertials, so the walk, groundcontact and allcollisions models give the same masses).

The CPU sim check takes a generated manifest with `--manifest cmu/model/manifests/battery.json` (its loader still applies the 90 g battery removal, which the generated manifests do not list), and the suite with `cmu/simcheck/sim_suite.py ... --variant battery`; walk61 reference rows for both variants are in `cmu/simcheck/README.md`.

## Measured on 2026-10-19

Total mass and whole-robot centre of mass at the HOME pose (STAND keyframe), in the `trunk_base` frame, x forward and z up, in millimetres. From `make_variants.py` on the scene compiled with the parts applied.

- `official`: 737.24 g; COM x +0.56, y -0.01, z +21.75.
- `asbuilt`: 827.84 g (+90.60 g); COM x -1.65, y -0.26, z +23.66 (shift -2.21, -0.25, +1.91 mm).
- `plugged`: 838.04 g (+100.80 g); COM x -1.17, y -0.26, z +24.93 (shift -1.73, -0.24, +3.18 mm). Since the 2026-10-26
  saddle update (A7Z, header and antenna on the roof saddle, V1.35 saddle body, Radxa 6530B, rear lid, re-run leads):
  901.61 g (+164.37 g); COM x -5.31, y +0.24, z +24.49 (`apply_masses.py --variant plugged`, 2026-10-30; this is what
  the t1 fine-tune trains on).
- `battery`: 875.63 g (+138.39 g); COM x -4.20, y -0.21, z +23.71 (shift -4.76, -0.20, +1.96 mm).

The plugged delta against asbuilt is +10.20 g (18 + 1.5 - 9.3). The battery delta against plugged is +37.59 g (97.1 - 59.51). Each body's before and after grams are printed by the CLI.

## Measured on 2026-10-26 (rear lid on)

Same method as above. `official`, `asbuilt` and `battery` are unchanged (the battery variant takes the lid off with the bench box).

- `plugged`: 847.10 g (+109.86 g); COM x -1.83, y -0.25, z +24.74 (shift -2.39, -0.24, +2.99 mm). Against 2026-10-19: +9.06 g, COM x -0.66, z -0.19 mm.
- `battery` against `plugged`: +28.53 g (97.1 - 68.57).

## Measured on 2026-10-26 (A7Z on the roof saddle)

- `plugged`: 859.00 g (+121.75 g); COM x -4.61, y -0.04, z +22.56 (shift -5.17, -0.03, +0.81 mm). Against the lid-on model of the same day: +11.90 g, COM x -2.78, z -2.18 mm.
- `battery`: 887.53 g (+150.28 g); COM x -6.86, y -0.01, z +21.61 (the saddle rides on the backpack robot too).

## Estimates and the open item

- Estimates: the A7Z mass (Radxa publishes none; bounded 15 to 20 g on 2026-10-19, entered as 18 g), the antenna (1.5 g), every battery-backpack part (plan values from `guide/print/back-plate/battery-backpack-20261015/bp_mass.json`), and the bench-box XL4015 boards (20 g each, inherited from the base manifest). Each part carries `label: estimate` and its source string.
- Open item: weigh the A7Z with its header and the battery backpack parts (frame, cap, battery, switch with leads, DFR1202, plugs and leads), then edit `variants/plugged.json` and `variants/battery.json` and run `uv run --no-sync python cmu/model/make_variants.py`. The tests check that the committed manifests match the variant files.


## Rebuild the dated visual layer

The source snapshot and pinned part meshes are bundled under `visual-20261104/`; no private assembly-guide checkout is required. From this repository root:

```bash
uv run --no-project --python 3.12 --with mujoco==3.15.0 --with trimesh --with scipy --with fast-simplification --with rtree python cmu/model/make_visual.py --fitted cmu/model/fitted-20261104.json --guide cmu/model/visual-20261104/source-guide.json.gz --out cmu/model/visual-20261104
```

Regenerate the dated scene and rerun `check_delivery.py` after visual changes. Source meshes in this model package are simulation references, not a new print release; the V1.41 hatch retention failure remains recorded in the status document.
