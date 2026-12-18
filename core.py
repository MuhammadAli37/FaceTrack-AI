"""Local records and attendance storage. No computer-vision dependency."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

FIELDS = ("date", "time", "person_id", "name", "match_distance")
PERSON_ID = re.compile(r"[0-9a-f]{32}")


def validate_name(name: str) -> str:
    name = name.strip()
    if not 1 <= len(name) <= 80:
        raise ValueError("Enter a name between 1 and 80 characters.")
    if name[0] in "=+-@" or any(ord(c) < 32 for c in name):
        raise ValueError("Enter a name without formula prefixes or control characters.")
    return name


def atomic_json(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         delete=False, suffix=".tmp") as f:
            temporary = Path(f.name)
            json.dump(content, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.people_dir = self.root / "people"
        self.model_dir = self.root / "model"
        self.attendance_path = self.root / "attendance.csv"
        self.people_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def people(self) -> list[dict]:
        result = []
        for p in sorted(self.people_dir.iterdir()):
            if not p.is_dir() or not PERSON_ID.fullmatch(p.name):
                continue
            record = json.loads((p / "person.json").read_text(encoding="utf-8"))
            if record.get("id") != p.name:
                raise ValueError(f"Invalid person record: {p.name}")
            validate_name(record["name"])
            record["samples"] = len(list(p.glob("sample_*.png")))
            result.append(record)
        return sorted(result, key=lambda r: (r["name"].casefold(), r["id"]))

    def save_person(self, name: str, png_samples: list[bytes]) -> dict:
        name = validate_name(name)
        if len(png_samples) < 10:
            raise ValueError("At least 10 face samples are required.")
        if any(not b.startswith(b"\x89PNG\r\n\x1a\n") for b in png_samples):
            raise ValueError("Each face sample must be PNG data.")
        if any(r["name"].casefold() == name.casefold() for r in self.people()):
            raise ValueError("This name is already registered. Use a distinct name.")
        pid = uuid.uuid4().hex
        temp = self.people_dir / (".pending-" + pid)
        final = self.people_dir / pid
        temp.mkdir()
        record = {"id": pid, "name": name}
        try:
            for index, blob in enumerate(png_samples, 1):
                (temp / f"sample_{index:03d}.png").write_bytes(blob)
            atomic_json(temp / "person.json", record)
            temp.rename(final)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
        return record

    def samples(self, person_id: str) -> list[Path]:
        if not PERSON_ID.fullmatch(person_id):
            raise ValueError("Invalid person ID.")
        return sorted((self.people_dir / person_id).glob("sample_*.png"))

    def delete_person(self, person_id: str) -> None:
        if not PERSON_ID.fullmatch(person_id):
            raise ValueError("Invalid person ID.")
        p = self.people_dir / person_id
        if not p.is_dir():
            raise ValueError("Person not found.")
        # Invalidate the old biometric model before deleting enrollment samples.
        for filename in ("model.yml", "metadata.json"):
            (self.model_dir / filename).unlink(missing_ok=True)
        shutil.rmtree(p)

    def signature(self) -> str:
        digest = hashlib.sha256()
        for r in self.people():
            digest.update(json.dumps([r["id"], r["name"]], ensure_ascii=False).encode())
            for path in self.samples(r["id"]):
                digest.update(path.name.encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()

    def model_status(self) -> tuple[bool, str]:
        model = self.model_dir / "model.yml"
        metadata = self.model_dir / "metadata.json"
        if not model.exists() or not metadata.exists():
            return False, "Not trained"
        try:
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if info["signature"] != self.signature():
                return False, "Enrollment changed — retrain required"
            if info["model_sha256"] != sha256_file(model):
                return False, "Model integrity check failed — retrain required"
            return True, "Ready for recognition"
        except (OSError, ValueError, KeyError, TypeError):
            return False, "Invalid model — retrain required"

    def attendance_rows(self) -> list[dict]:
        if not self.attendance_path.exists():
            return []
        with self.attendance_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != list(FIELDS):
                raise ValueError("Attendance CSV header is invalid. Back up the file before proceeding.")
            return list(reader)

    def mark_attendance(self, person: dict, distance: float,
                        now: datetime | None = None) -> bool:
        now = now or datetime.now()
        date = now.date().isoformat()
        name = validate_name(person["name"])
        pid = person["id"]
        if not PERSON_ID.fullmatch(pid):
            raise ValueError("Invalid person ID.")
        if not any(r["id"] == pid and r["name"] == name for r in self.people()):
            raise ValueError("Attendance can only be recorded for a registered person.")
        if any(row["date"] == date and row["person_id"] == pid
               for row in self.attendance_rows()):
            return False
        new = not self.attendance_path.exists()
        # One running app instance is supported; CSV is not a concurrent database.
        with self.attendance_path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            writer.writerow({"date": date, "time": now.strftime("%H:%M:%S"),
                             "person_id": pid, "name": name,
                             "match_distance": f"{distance:.2f}"})
        return True


class StableMatch:
    """Require consecutive same-identity matches; reset on unknown or absent faces."""
    def __init__(self, required: int = 5):
        self.required = required
        self.reset()

    def reset(self) -> None:
        self.last = None
        self.count = 0

    def update(self, identity: str | None) -> bool:
        if identity is None:
            self.reset()
            return False
        if identity == self.last:
            self.count += 1
        else:
            self.last = identity
            self.count = 1
        return self.count >= self.required
