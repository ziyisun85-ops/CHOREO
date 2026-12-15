"""Review provenance and persistence checks; no simulation or checkpoint execution."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import yaml

from source_adapter.g1_review import G1Review, ROOT, file_sha, load_reference, make_server


class G1ReviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.library = self.root / "skills"
        self.evidence = self.root / "evidence"
        self.state = self.root / "reviews"
        self.library.mkdir(); self.evidence.mkdir()
        (self.root / "configs/trackers").mkdir(parents=True)
        (self.root / "model.xml").write_text("<mujoco/>")
        (self.root / "checkpoint.pt").write_bytes(b"frozen test fixture, never executed")
        profile = yaml.safe_load((ROOT / "configs/trackers/gmt_g1.yaml").read_text())
        profile.update(robot_model="model.xml", checkpoint="checkpoint.pt",
                       checkpoint_sha256=file_sha(self.root / "checkpoint.pt"))
        (self.root / "configs/trackers/gmt_g1.yaml").write_text(yaml.safe_dump(profile))
        self.make_asset("sm_aaa")
        self.make_asset("sm_bbb", description="unknown motion imported from fixture")
        self.rows = [self.make_evidence("sm_aaa"), self.make_evidence("sm_bbb", fall=True)]
        self.write_rows()
        self.review = G1Review(self.library, self.state, self.evidence, self.root)

    def tearDown(self):
        self.review.close()
        self.tmp.cleanup()

    def make_asset(self, name, description="抬起左臂"):
        entry = self.library / name
        entry.mkdir()
        qpos = np.zeros((4, 30), dtype=np.float32)
        qpos[:, 2] = .8; qpos[:, 6] = 1
        np.save(entry / "qpos.npy", qpos)
        np.save(entry / "qvel.npy", np.zeros((4, 29), dtype=np.float32))
        np.savez(entry / "features.npz", value=np.arange(4))
        metadata = {"identity": {"asset_id": name, "action_id": name + "_action", "name": name,
                    "robot": "g1", "dof": 23, "fps": 30, "num_frames": 4},
                    "trajectory": {"dof_order": "gmt_g1_23", "root_quat_order": "xyzw", "units": "meters_radians"},
                    "semantics": {"description": description},
                    "arrays": {"qpos": "qpos.npy", "qvel": "qvel.npy", "features": "features.npz"}}
        (entry / "metadata.yaml").write_text(yaml.safe_dump(metadata, allow_unicode=True))

    def make_evidence(self, name, fall=False):
        entry = self.evidence / name
        entry.mkdir()
        trace = np.zeros((5, 30), dtype=np.float32)
        trace[:, 2] = .8; trace[:, 3] = 1
        np.savez(entry / "baseline_trace.npz", qpos=trace)
        return {"asset_id": name, "arm": "baseline", "trial_key": name + "|baseline",
                "fall": fall, "failure_class": "physical_failure" if fall else None,
                "full_duration": not fall, "actual_control_steps": 5,
                "source_files_unchanged": True,
                "source_files_sha256": {key: file_sha(self.library / name / key)
                                        for key in ["metadata.yaml", "qpos.npy", "qvel.npy", "features.npz"]},
                "trace_sha256": file_sha(entry / "baseline_trace.npz"),
                "inputs": {"checkpoint_sha256": file_sha(self.root / "checkpoint.pt"),
                           "robot_xml_sha256": file_sha(self.root / "model.xml")}}

    def write_rows(self):
        (self.evidence / "raw_trials.jsonl").write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def payload(self, name="sm_aaa", **changes):
        detail = self.review.detail(name)
        return {"asset_id": name, "version": detail["version"],
                "trace_sha256": detail["tracker"].get("sha256"),
                "semantic": "pass", "tracking": "pass", "physical": "pass", **changes}

    def test_current_assets_not_a_frozen_catalog_and_failed_trials_retained(self):
        self.make_asset("sm_ccc")
        state = self.review.refresh()
        self.assertEqual(state["counts"]["total"], 3)
        self.assertFalse(self.review.detail("sm_ccc")["tracker"]["available"])
        failed = self.review.detail("sm_bbb")["tracker"]
        self.assertTrue(failed["available"])
        self.assertTrue(failed["trial"]["fall"])
        self.assertNotIn("canonical_human", self.review.library.parts)

    def test_separate_verdicts_append_only_resume_and_exports(self):
        self.review.save(self.payload())
        self.review.save(self.payload(tracking="fail", physical="pass", tags=["偏航"], time_range="0.02–0.08 秒"))
        self.assertEqual(len(self.review.log.read_text().splitlines()), 2)
        self.assertEqual(self.review.snapshot()["counts"]["accepted"], 0)
        self.assertIn("偏航", self.review.export(issues=True))
        before = {p.name: file_sha(p) for p in (self.library / "sm_aaa").iterdir()}
        self.review.close()
        self.review = G1Review(self.library, self.state, self.evidence, self.root)
        row = self.review.detail("sm_aaa")["review"]
        self.assertEqual((row["semantic"], row["tracking"], row["physical"]), ("pass", "fail", "pass"))
        self.assertEqual(before, {p.name: file_sha(p) for p in (self.library / "sm_aaa").iterdir()})
        self.assertEqual(len(self.review.export().splitlines()), 1)

    def test_unknown_semantics_requires_annotation_or_unknown_verdict(self):
        with self.assertRaisesRegex(ValueError, "语义未知"):
            self.review.save(self.payload("sm_bbb"))
        row = self.review.save(self.payload("sm_bbb", semantic="unknown", tracking="unknown", physical="unknown"))
        self.assertEqual(row["status"], "needs_information")
        row = self.review.save(self.payload("sm_bbb", semantic_text="原地抬手"))
        self.assertEqual(row["semantic_text"], "原地抬手")
        self.assertEqual(row["original_semantic_text"], "")

    def test_source_change_invalidates_trace_and_previous_review(self):
        payload = self.payload()
        self.review.save(payload)
        path = self.library / "sm_aaa/qpos.npy"
        qpos = np.load(path); qpos[1, 7] = .5; np.save(path, qpos)
        self.review.refresh()
        detail = self.review.detail("sm_aaa")
        self.assertFalse(detail["tracker"]["available"])
        self.assertIsNone(detail["review"])
        self.assertTrue(detail["stale_review"])
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.review.save(payload)
        with self.assertRaisesRegex(ValueError, "只能记为未验证"):
            self.review.save(self.payload())
        row = self.review.save(self.payload(tracking="unknown", physical="unknown"))
        self.assertEqual(row["status"], "needs_information")

    def test_trace_tamper_checkpoint_change_and_wrong_arm_are_not_matched(self):
        path = self.evidence / "sm_aaa/baseline_trace.npz"
        original = path.read_bytes(); path.write_bytes(original + b"tampered")
        self.assertFalse(self.review.detail("sm_aaa")["tracker"]["available"])
        path.write_bytes(original)
        (self.root / "checkpoint.pt").write_bytes(b"different checkpoint")
        self.review.refresh()
        self.assertFalse(self.review.detail("sm_aaa")["tracker"]["available"])
        self.rows[1]["arm"] = "cycle"; self.write_rows(); self.review.refresh()
        self.assertFalse(self.review.detail("sm_bbb")["tracker"]["available"])

    def test_malformed_trace_with_valid_hash_is_unavailable(self):
        path = self.evidence / "sm_aaa/baseline_trace.npz"
        np.savez(path, qpos=np.zeros((5, 36)))
        self.rows[0]["trace_sha256"] = file_sha(path); self.write_rows(); self.review.refresh()
        self.assertFalse(self.review.detail("sm_aaa")["tracker"]["available"])

    def test_no_duplicate_trial_selection_or_concurrent_writer(self):
        with self.assertRaises(BlockingIOError):
            G1Review(self.library, self.state, self.evidence, self.root)
        self.rows.append(dict(self.rows[0])); self.write_rows()
        with self.assertRaisesRegex(ValueError, "重复 baseline"):
            self.review.refresh()

    def test_quaternion_conversion_and_unknown_joint_order(self):
        entry = self.library / "sm_aaa"
        metadata = yaml.safe_load((entry / "metadata.yaml").read_text())
        qpos, fps = load_reference(entry, metadata)
        np.testing.assert_array_equal(qpos[0, 3:7], [1, 0, 0, 0])
        self.assertEqual(fps, 30)
        metadata["trajectory"]["dof_order"] = "another_23_joint_robot"
        with self.assertRaisesRegex(ValueError, "关节顺序"):
            load_reference(entry, metadata)
        metadata["arrays"]["qpos"] = "../outside.npy"
        (entry / "metadata.yaml").write_text(yaml.safe_dump(metadata))
        self.review.refresh()
        self.assertTrue(self.review.assets["sm_aaa"]["error"])

    def test_render_is_version_bound_and_does_not_hide_input_changes(self):
        detail = self.review.detail("sm_aaa")
        def fake_render(target, *args):
            target.write_bytes(b"saved pose video fixture")
        with patch("source_adapter.g1_review.render_video", side_effect=fake_render) as render:
            video = self.review.video("sm_aaa", "reference", detail["version"])
            self.assertTrue(video.is_file())
            self.review.video("sm_aaa", "reference", detail["version"])
            self.assertEqual(render.call_count, 1)
        def changed_during_render(target, *args):
            fake_render(target)
            with (self.library / "sm_aaa/features.npz").open("ab") as stream:
                stream.write(b"changed while rendering")
        with patch("source_adapter.g1_review.render_video", side_effect=changed_during_render):
            with self.assertRaisesRegex(ValueError, "期间资产变化"):
                self.review.video("sm_aaa", "tracker", detail["version"])

    def test_http_single_asset_csrf_export_and_video_ranges(self):
        server = make_server(self.review, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        root = f"http://127.0.0.1:{server.server_port}"
        def fetch(path, data=None, headers=None):
            return urlopen(Request(root + path, data=None if data is None else json.dumps(data).encode(), headers=headers or {}), timeout=10)
        try:
            with fetch("/") as response:
                self.assertIn("原始 G1 Reference", response.read().decode())
            with fetch("/api/assets/sm_aaa") as response:
                self.assertEqual(json.load(response)["asset_id"], "sm_aaa")
            with self.assertRaises(HTTPError) as error:
                fetch("/api/audit", self.payload())
            self.assertEqual(error.exception.code, 403)
            headers = {"X-Review-Token": self.review.token, "Content-Type": "application/json"}
            with self.assertRaises(HTTPError) as error:
                fetch("/api/audit", self.payload(), {**headers, "Origin": "https://example.com"})
            self.assertEqual(error.exception.code, 403)
            with fetch("/api/audit", self.payload(), headers) as response:
                self.assertEqual(json.load(response)["status"], "accepted")
            with fetch("/reviews.jsonl") as response:
                self.assertEqual(json.loads(response.read())["asset_id"], "sm_aaa")
            video = self.root / "video.mp4"; video.write_bytes(b"0123456789")
            with patch.object(self.review, "video", return_value=video):
                with fetch("/api/video/sm_aaa/reference/version/clip.mp4", headers={"Range": "bytes=2-5"}) as response:
                    self.assertEqual(response.status, 206)
                    self.assertEqual(response.read(), b"2345")
                with fetch("/api/video/sm_aaa/reference/version/clip.mp4", headers={"Range": "bytes=-3"}) as response:
                    self.assertEqual(response.read(), b"789")
                with self.assertRaises(HTTPError) as error:
                    fetch("/api/video/sm_aaa/reference/version/clip.mp4", headers={"Range": "bytes=99-"})
                self.assertEqual(error.exception.code, 416)
            with self.assertRaises(HTTPError) as error:
                fetch("/../checkpoint.pt")
            self.assertEqual(error.exception.code, 404)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
