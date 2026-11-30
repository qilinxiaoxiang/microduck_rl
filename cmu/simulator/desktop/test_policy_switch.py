"""Exercise saved selection, full-bundle deduplication, idle restart, and startup identity without a robot."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location("writer", Path(__file__).with_name("duck-command.py"))
writer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(writer)


class PolicySwitch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.root = root / "policies"
        self.pointer = root / "duck-policy"
        self.cmd = root / "command"
        self.patch("POLICY_ROOT", str(self.root))
        self.patch("POLICY_POINTER", str(self.pointer))
        self.patch("PATH", str(self.cmd))
        self.patch("MICHAEL_DIR", str(root / "michael"))
        self.patch("S3_HASH", self.hash(b"s3"))
        self.patch("TB2_HASH", self.hash(b"tb2"))
        self.patch("ORIGINAL_PICK", self.hash(b"original"))
        self.patch("LEAN_PICK", self.hash(b"lean"))
        self.bundle(writer.PURE_S3, b"s3", b"original")
        self.bundle("alias", b"s3", b"original")
        self.bundle("different-pick", b"s3", b"other")
        self.bundle("different-flags", b"s3", b"original", flags=["--max-tilt-sit", "45"])
        self.bundle(writer.PURE_TB2, b"tb2", b"lean", exam=True)
        self.bundle(writer.MIXED, b"tb2", b"lean", forward=True, exam=True)
        self.cmd.write_text('{"mode":"walk","vx":0}')
        os.utime(self.cmd, (time.time()-3, time.time()-3))

    def patch(self, name, value):
        p = mock.patch.object(writer, name, value)
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def hash(data):
        return hashlib.sha256(data).hexdigest()

    def bundle(self, name, gait, pick, forward=False, flags=(), exam=False):
        path = self.root / name
        path.mkdir(parents=True)
        data = {"walk61.onnx": gait, "stand61.onnx": gait, "seepick61.onnx": pick}
        if forward:
            data["walkfwd61.onnx"] = b"s3"
        if flags:
            data["brain-args"] = " ".join(flags).encode()
        for key, val in data.items():
            (path/key).write_bytes(val)
        manifest = {"gate_model":{"variant":"robot"}, "gate_passed":not exam, "robot_exam":{"stage":"TB2"} if exam else None,
                    "files": {k:self.hash(v) for k,v in data.items()}, "brain_args":list(flags)}
        (path/"MANIFEST.json").write_text(json.dumps(manifest))

    def test_dedup_full_configuration_and_keep_staged_mixed(self):
        sets = {r["name"]:r for r in writer.policy_catalog()}
        self.assertEqual(sets[writer.PURE_S3]["aliases"], ["alias"])
        self.assertTrue({writer.MIXED, writer.PURE_TB2, "different-pick", "different-flags"} <= sets.keys())

    def test_corruption_or_motion_leave_pointer_unchanged(self):
        self.pointer.write_text("prior")
        self.patch("running_policy", lambda: ("prior", {}))
        self.cmd.write_text('{"mode":"walk","vx":0.25}')
        with self.assertRaisesRegex(ValueError, "Release"):
            writer.select_policy(writer.MIXED)
        (self.root/writer.MIXED/"walkfwd61.onnx").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "manifest"):
            writer.select_policy(writer.MIXED)
        self.assertEqual(self.pointer.read_text(),"prior")

    def test_running_idle_reloads_and_verified_result_is_the_new_process(self):
        name = writer.PURE_TB2
        path = str(self.root / name)
        hashes = json.loads((self.root/name/"MANIFEST.json").read_text())["files"]
        self.patch("running_policy", mock.Mock(side_effect=[("prior", {}), (path, {k:v[:16] for k,v in hashes.items()})]))
        self.patch("run_brain", mock.Mock(return_value="app-test"))
        with mock.patch.object(writer.subprocess, "run", return_value=mock.Mock(returncode=1)):
            result = writer.select_policy(name)
        self.assertEqual(result["loaded"],name)
        self.assertEqual(self.pointer.read_text().strip(),path)
        writer.run_brain.assert_called_once()

    def test_stopped_brain_saves_for_next_start(self):
        self.patch("running_policy", lambda: (None, {}))
        self.patch("run_brain", mock.Mock())
        result = writer.select_policy(writer.PURE_S3)
        self.assertIsNone(result["loaded"])
        writer.run_brain.assert_not_called()


if __name__ == "__main__":
    unittest.main()
