"""Face detection and local LBPH recognition."""
from __future__ import annotations

import json
import os
import cv2
import numpy as np

from core import Store, atomic_json, sha256_file

FACE_SIZE = (160, 160)


def make_detector():
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("OpenCV Haar cascade could not be loaded.")
    return detector


def create_recognizer():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError("Install opencv-contrib-python, not only opencv-python.")
    return cv2.face.LBPHFaceRecognizer_create()


def detect_faces(detector, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                        minSize=(90, 90))
    return gray, faces


def prepare_face(gray, rect):
    x, y, w, h = map(int, rect)
    face = gray[y:y+h, x:x+w]
    resized = cv2.resize(face, FACE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(resized)


def sample_quality(gray, rect):
    x, y, w, h = map(int, rect)
    roi = gray[y:y+h, x:x+w]
    if min(w, h) < 110:
        return False, "Move a little closer"
    if not 45 <= float(roi.mean()) <= 215:
        return False, "Improve the lighting"
    if cv2.Laplacian(roi, cv2.CV_64F).var() < 35:
        return False, "Hold still; the image is blurry"
    return True, "Slowly vary your angle and expression"


def png_bytes(face):
    ok, encoded = cv2.imencode(".png", face)
    if not ok:
        raise RuntimeError("Failed to encode sample")
    return encoded.tobytes()


def train_model(store: Store):
    people = store.people()
    if not people:
        raise ValueError("Register at least one person before training.")
    images, labels, identities = [], [], {}
    for index, person in enumerate(people):
        files = store.samples(person["id"])
        if len(files) < 10:
            raise ValueError(f"{person['name']} has fewer than 10 samples.")
        identities[str(index)] = {"id": person["id"], "name": person["name"]}
        for path in files:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8),
                                  cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (FACE_SIZE[1], FACE_SIZE[0]):
                raise ValueError(f"Invalid face sample: {path.name}")
            images.append(image)
            labels.append(index)
    recognizer = create_recognizer()
    recognizer.train(images, np.asarray(labels, dtype=np.int32))
    tmp = store.model_dir / "model_pending.yml"
    try:
        recognizer.write(str(tmp))
        checksum = sha256_file(tmp)
        info = {"signature": store.signature(), "model_sha256": checksum,
                "labels": identities, "face_size": list(FACE_SIZE)}
        os.replace(tmp, store.model_dir / "model.yml")
        atomic_json(store.model_dir / "metadata.json", info)
    finally:
        tmp.unlink(missing_ok=True)
    return len(people), len(images)


def load_model(store: Store):
    ready, message = store.model_status()
    if not ready:
        raise ValueError(message)
    recognizer = create_recognizer()
    recognizer.read(str(store.model_dir / "model.yml"))
    meta = json.loads((store.model_dir / "metadata.json").read_text(encoding="utf-8"))
    return recognizer, meta["labels"]
