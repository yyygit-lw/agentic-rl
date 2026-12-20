import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from zoomrl.build import audit, build
from zoomrl.environment import Episode, crop
from zoomrl.scenes import SPLITS, digest, make_scene, plan, render

PILOT = Path(__file__).resolve().parents[1] / "data/pilot-v1"


def zoom(r, c):
    return {"name": "zoom", "arguments": {"row": r, "col": c}}


class PilotTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = PILOT
        if not cls.pilot.exists():
            temp = TemporaryDirectory()
            cls.addClassCleanup(temp.cleanup)
            cls.pilot = Path(temp.name) / "pilot-v1"
            build(cls.pilot)
        cls.rows = [json.loads(x) for x in (cls.pilot/"tasks.jsonl").read_text().splitlines()]
        cls.row = next(r for r in cls.rows if r["answer"].startswith("0"))

    def episode(self):
        return Episode(self.pilot, self.row)

    def test_dataset(self):
        meta = json.loads((self.pilot/"manifest.json").read_text())
        self.assertEqual(meta["audit"], audit(self.pilot))
        self.assertEqual(digest((self.pilot/"tasks.jsonl").read_bytes()), meta["tasks_sha256"])
        self.assertEqual((meta["audit"]["easy"]["count"], meta["audit"]["hard"]["count"]), (40, 40))

    def test_plan_disjoint(self):
        used = set()
        for split, n in SPLITS.items():
            seeds = {job[0] for job in plan(split)}
            self.assertEqual(len(seeds), n)
            self.assertTrue(used.isdisjoint(seeds))
            used.update(seeds)

    def test_reproducible(self):
        for job, row in zip(plan(), self.rows, strict=True):
            scene = make_scene(job)
            for key in scene:
                self.assertEqual(row[key], scene[key])
        for job, row in zip(list(plan())[:2], self.rows):
            full, small = render(make_scene(job))
            self.assertEqual(digest(full.tobytes()), row["image_sha256"])
            self.assertEqual(digest(small.tobytes()), row["preview_sha256"])

    def test_nine_crops_from_original(self):
        with Image.open(self.pilot/self.row["image_ref"]) as full:
            for i in range(9):
                r, c = divmod(i, 3)
                obs = self.episode().step(zoom(r+1, c+1))
                self.assertEqual(set(obs), {"role", "content"})
                self.assertEqual(obs["role"], "tool")
                self.assertEqual(len(obs["content"]), 1)
                tile = obs["content"][0]
                self.assertEqual(set(tile), {"type", "image"})
                ref = full.crop((384*c, 384*r, 384*(c+1), 384*(r+1)))
                self.assertEqual(tile["image"].tobytes(), ref.tobytes())
        with Image.open(self.pilot/self.row["preview_ref"]) as small:
            with self.assertRaises(ValueError):
                crop(small, 1, 1)

    def test_private_fields(self):
        for row in self.rows:
            ep = Episode(self.pilot, row)
            self.assertEqual(len(ep.messages), 1)
            pic, question = ep.messages[0]["content"]
            self.assertEqual(pic["image"].size, (384, 384))
            self.assertFalse(getattr(pic["image"], "filename", ""))
            self.assertIn(row["question"], question["text"])
            for field in ("answer", "scene_id", "image_ref", "difficulty"):
                self.assertNotIn(row[field], question["text"])

    def test_rewards(self):
        for call, right, scores in [
                (False, True, (1, 1, 1)), (True, True, (1, .9, 1.1)),
                (False, False, (0, 0, 0)), (True, False, (0, -.1, 0))]:
            ep = self.episode()
            if call:
                ep.step(zoom(*self.row["target_cell"]))
            result = ep.step("  "+self.row["answer"]+"\n" if right else "999")
            self.assertEqual(tuple(result.reward(k) for k in "ABC"), scores)
            self.assertEqual(result.calls, int(call))
            with self.assertRaises(RuntimeError):
                ep.step("999")

    def test_invalid(self):
        for act in (None, "", "１２３", "123 456", self.row["answer"][1:], 123,
                    zoom(True, 1), zoom(0, 2), zoom(3, 4), zoom("1", 1), zoom(1.0, 1),
                    {"name": "ocr", "arguments": {}}, {"name": "zoom", "arguments": {}},
                    {**zoom(1, 1), "answer": "123"}, [zoom(1, 2), zoom(2, 2)]):
            invalid = self.episode().step(act)
            self.assertFalse(invalid.valid)
            self.assertEqual([invalid.reward(g) for g in "ABC"], [-.25]*3)
        ep = self.episode()
        ep.step(zoom(1, 1))
        self.assertEqual(ep.step(zoom(1, 1)).reason, "repeated_call")
        self.assertEqual(self.episode().step("123", truncated=True).reward(), -.25)

    def test_io_failure(self):
        ep = Episode(self.pilot, {**self.row, "image_sha256": "wrong"})
        with self.assertRaises(OSError):
            ep.step(zoom(1, 1))
        self.assertIsNone(ep.result)
        self.assertEqual(ep.calls, 0)

    def test_independent_rollouts(self):
        eps = [self.episode() for _ in range(4)]
        with ThreadPoolExecutor(4) as pool:
            obs = list(pool.map(lambda i: eps[i].step(zoom(1, i+1)), range(3)))
        self.assertEqual(len({digest(o["content"][0]["image"].tobytes()) for o in obs}), 3)
        self.assertEqual([len(e.messages) for e in eps], [3, 3, 3, 1])
        self.assertEqual([e.calls for e in eps], [1, 1, 1, 0])
        self.assertEqual(eps[-1].step(self.row["answer"]).reward(), 1)
