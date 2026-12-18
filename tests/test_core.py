import base64
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from core import Store, StableMatch, atomic_json, sha256_file, validate_name

# A real tiny PNG fixture for storage tests (not a face or training input).
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jQ2cAAAAASUVORK5CYII=")


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def enroll(self, name="Muhammad Ali"):
        return self.store.save_person(name, [PNG] * 10)

    def test_enrollment_persists(self):
        person = self.enroll()
        self.assertEqual(self.store.people()[0]["name"], "Muhammad Ali")
        self.assertEqual(len(self.store.samples(person["id"])), 10)
        self.assertEqual(Store(self.store.root).people()[0]["id"], person["id"])

    def test_duplicate_name_rejected(self):
        self.enroll()
        with self.assertRaises(ValueError):
            self.enroll("muhammad ali")

    def test_incomplete_samples_rejected(self):
        with self.assertRaises(ValueError):
            self.store.save_person("Test", [PNG] * 9)
        self.assertEqual(self.store.people(), [])

    def test_invalid_png_rejected(self):
        with self.assertRaises(ValueError):
            self.store.save_person("Test", [b"bad"] * 10)

    def test_unsafe_name_rejected(self):
        for value in ("", "=SUM(1,2)", "@hello", "A\nB", "a" * 81):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_name(value)

    def test_attendance_daily_dedup(self):
        person = self.enroll()
        first = datetime(2026, 12, 18, 10)
        second = datetime(2026, 12, 18, 16)
        tomorrow = datetime(2026, 12, 19, 10)
        self.assertTrue(self.store.mark_attendance(person, 42, first))
        self.assertFalse(self.store.mark_attendance(person, 38, second))
        self.assertTrue(self.store.mark_attendance(person, 36, tomorrow))
        rows = self.store.attendance_rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["match_distance"], "42.00")

    def test_attendance_requires_existing_person(self):
        with self.assertRaises(ValueError):
            self.store.mark_attendance({"id": "a" * 32, "name": "Unknown"}, 50)

    def test_different_people_same_day(self):
        a, b = self.enroll("Person A"), self.enroll("Person B")
        moment = datetime(2026, 12, 18, 10)
        self.assertTrue(self.store.mark_attendance(a, 30, moment))
        self.assertTrue(self.store.mark_attendance(b, 35, moment))
        self.assertEqual(len(self.store.attendance_rows()), 2)

    def test_model_staleness_and_integrity(self):
        self.enroll()
        model = self.store.model_dir / "model.yml"
        model.write_bytes(b"fixture")
        atomic_json(self.store.model_dir / "metadata.json", {
            "signature": self.store.signature(), "model_sha256": sha256_file(model)})
        self.assertTrue(self.store.model_status()[0])
        model.write_bytes(b"changed")
        self.assertFalse(self.store.model_status()[0])
        model.write_bytes(b"fixture")
        self.enroll("Person B")
        self.assertFalse(self.store.model_status()[0])

    def test_deletion_removes_images_and_model(self):
        person = self.enroll()
        self.store.mark_attendance(person, 25)
        (self.store.model_dir / "model.yml").write_bytes(b"model")
        (self.store.model_dir / "metadata.json").write_text("{}")
        self.store.delete_person(person["id"])
        self.assertEqual(self.store.people(), [])
        self.assertFalse((self.store.model_dir / "model.yml").exists())
        self.assertFalse((self.store.model_dir / "metadata.json").exists())
        self.assertEqual(len(self.store.attendance_rows()), 1)

    def test_invalid_id_rejected(self):
        with self.assertRaises(ValueError):
            self.store.delete_person("../")


class StabilityTests(unittest.TestCase):
    def test_consecutive_frames_and_reset(self):
        match = StableMatch(3)
        self.assertFalse(match.update("a"))
        self.assertFalse(match.update("a"))
        self.assertTrue(match.update("a"))
        self.assertFalse(match.update(None))
        self.assertFalse(match.update("a"))
        self.assertFalse(match.update("b"))
        self.assertFalse(match.update("b"))
        self.assertTrue(match.update("b"))


if __name__ == "__main__":
    unittest.main()
