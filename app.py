from __future__ import annotations

import os
import subprocess
import sys
import time
import tkinter as tk
from datetime import date
from pathlib import Path
from tkinter import messagebox, ttk

try:
    import cv2
    from PIL import Image, ImageTk
    from core import Store, StableMatch, validate_name
    from vision import (detect_faces, load_model, make_detector, png_bytes,
                        prepare_face, sample_quality, train_model)
except ImportError as exc:
    raise SystemExit(f"Missing dependency: {exc}\nRun setup.ps1 or pip install -r requirements.txt")

ROOT = Path(__file__).resolve().parent
SAMPLE_COUNT = 25
BG, PANEL, INK, MUTED, ACCENT = "#eef3f8", "#ffffff", "#14263c", "#52677d", "#087d83"


class App:
    def __init__(self, root):
        self.root = root
        self.store = Store(ROOT / "data")
        self.detector = make_detector()
        self.camera = None
        self.mode = None
        self.callback = None
        self.samples = []
        self.registration_name = ""
        self.last_capture = 0.0
        self.recognizer = None
        self.labels = {}
        self.stable = StableMatch(5)
        self.recorded = set()
        self.threshold = 60.0

        root.title("FaceTrack AI")
        root.geometry("1100x720")
        root.minsize(850, 620)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=BG, foreground=INK)
        style.configure("TButton", padding=(12, 8), background="#dce7ef", borderwidth=0)
        style.map("TButton", background=[("active", "#c8dbe8")])
        style.configure("Primary.TButton", background=ACCENT, foreground="white")
        style.map("Primary.TButton", background=[("active", "#075f64"), ("disabled", "#a7b8bd")])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, rowheight=26)
        style.configure("Treeview.Heading", background="#e2ebf2", font=("Segoe UI", 10, "bold"))
        style.configure("TEntry", fieldbackground="white", padding=7)
        style.configure("TProgressbar", background=ACCENT, troughcolor="#dce7ef")

        header = tk.Frame(root, bg=INK, padx=25, pady=15)
        header.pack(fill="x")
        tk.Label(header, text="FaceTrack AI", bg=INK, fg="white",
                 font=("Segoe UI", 23, "bold")).pack(side="left")
        tk.Label(header, text="LOCAL FACE RECOGNITION  /  ATTENDANCE",
                 bg=INK, fg="#b2c7d8", font=("Segoe UI", 9, "bold")).pack(side="right")

        body = tk.Frame(root, bg=BG, padx=20, pady=16)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=PANEL, padx=14, pady=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)
        self.mode_text = tk.StringVar(value="Camera off")
        tk.Label(left, textvariable=self.mode_text, bg=PANEL, fg=INK,
                 font=("Segoe UI", 16, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.preview = tk.Label(left, text="Camera preview\n\nRegister a face or start recognition to begin.",
                                bg="#14263c", fg="#c3d4e0", font=("Segoe UI", 12),
                                anchor="center")
        self.preview.grid(row=1, column=0, sticky="nsew")
        self.status = tk.StringVar(value="Register people to get started.")
        tk.Label(left, textvariable=self.status, bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 10), wraplength=470, justify="left").grid(
                    row=2, column=0, sticky="w", pady=8)
        self.progress = ttk.Progressbar(left, maximum=SAMPLE_COUNT)
        self.progress.grid(row=3, column=0, sticky="ew")
        controls = tk.Frame(left, bg=PANEL)
        controls.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.stop_btn = ttk.Button(controls, text="Stop camera", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Button(controls, text="Open attendance CSV", command=self.open_csv).pack(side="right")

        right = tk.Frame(body, bg=PANEL, padx=16, pady=14)
        right.grid(row=0, column=1, sticky="nsew")
        tk.Label(right, text="Enrollment & recognition", bg=PANEL, fg=INK,
                 font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tk.Label(right, text="Person's name", bg=PANEL, fg=MUTED).pack(anchor="w", pady=(12, 3))
        self.name = tk.StringVar()
        ttk.Entry(right, textvariable=self.name).pack(fill="x")
        self.consent = tk.BooleanVar(value=False)
        tk.Checkbutton(right, text="Person agrees to local face enrollment",
                       variable=self.consent, bg=PANEL, fg=INK,
                       activebackground=PANEL, wraplength=300, justify="left").pack(anchor="w", pady=6)
        self.register_btn = ttk.Button(right, text="Register face (25 samples)", style="Primary.TButton",
                                      command=self.start_registration)
        self.register_btn.pack(fill="x", pady=3)
        self.train_btn = ttk.Button(right, text="Train model", command=self.train)
        self.train_btn.pack(fill="x", pady=3)
        tk.Label(right, text="Match distance threshold (lower = stricter)", bg=PANEL,
                 fg=MUTED).pack(anchor="w", pady=(8, 3))
        self.threshold_var = tk.StringVar(value="60")
        ttk.Entry(right, textvariable=self.threshold_var, width=8).pack(anchor="w")
        self.recognize_btn = ttk.Button(right, text="Start recognition + attendance",
                                       command=self.start_recognition, style="Primary.TButton")
        self.recognize_btn.pack(fill="x", pady=(8, 5))
        self.model_text = tk.StringVar()
        tk.Label(right, textvariable=self.model_text, bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 10, "bold"), wraplength=320, justify="left").pack(anchor="w")
        ttk.Separator(right).pack(fill="x", pady=12)
        self.people_text = tk.StringVar()
        tk.Label(right, textvariable=self.people_text, bg=PANEL, fg=INK,
                 font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 5))
        self.table = ttk.Treeview(right, columns=("name", "samples"), show="headings",
                                  height=5, selectmode="browse")
        self.table.heading("name", text="Name")
        self.table.heading("samples", text="Samples")
        self.table.column("name", width=175)
        self.table.column("samples", width=75, anchor="center")
        self.table.pack(fill="both", expand=True)
        self.delete_btn = ttk.Button(right, text="Delete selected enrollment", command=self.delete)
        self.delete_btn.pack(fill="x", pady=(5, 5))
        self.summary = tk.StringVar()
        tk.Label(right, textvariable=self.summary, bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(3, 0))
        self.refresh()

    def refresh(self):
        for row in self.table.get_children():
            self.table.delete(row)
        people = self.store.people()
        for person in people:
            self.table.insert("", "end", iid=person["id"],
                              values=(person["name"], person["samples"]))
        self.people_text.set(f"Registered people ({len(people)})")
        ready, msg = self.store.model_status()
        self.model_text.set(f"Model: {msg}")
        today = date.today().isoformat()
        try:
            count = sum(row["date"] == today for row in self.store.attendance_rows())
            self.summary.set(f"Attendance today: {count}")
        except (ValueError, OSError) as exc:
            self.summary.set(f"CSV issue: {exc}")
        self.recognize_btn.configure(state="normal" if ready and not self.mode else "disabled")

    def set_busy(self, busy):
        for widget in (self.register_btn, self.train_btn, self.delete_btn):
            widget.configure(state="disabled" if busy else "normal")
        self.stop_btn.configure(state="normal" if busy else "disabled")
        self.recognize_btn.configure(state="disabled" if busy else "normal")
        if not busy:
            self.refresh()

    def open_camera(self):
        try:
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(0)
            if not camera.isOpened() and sys.platform == "win32":
                camera.release()
                camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                camera.release()
                raise RuntimeError("Camera unavailable. Check permissions or close other camera apps.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera = camera
        except Exception as exc:
            messagebox.showerror("Camera error", str(exc))
            return False
        return True

    def start_registration(self):
        try:
            name = validate_name(self.name.get())
            if not self.consent.get():
                raise ValueError("Confirm that the person agrees to face enrollment.")
            if any(x["name"].casefold() == name.casefold() for x in self.store.people()):
                raise ValueError("This name is already registered.")
        except ValueError as exc:
            messagebox.showwarning("Registration", str(exc))
            return
        if not self.open_camera():
            return
        self.mode = "register"
        self.registration_name = name
        self.samples.clear()
        self.last_capture = 0
        self.progress["value"] = 0
        self.set_busy(True)
        self.mode_text.set(f"Registering {name}")
        self.status.set("Only one consenting person should be visible.")
        self.tick()

    def train(self):
        try:
            self.status.set("Training LBPH model from saved images...")
            self.root.update_idletasks()
            number, samples = train_model(self.store)
            self.status.set(f"Training complete: {number} people, {samples} samples.")
            self.refresh()
        except Exception as exc:
            messagebox.showerror("Training error", str(exc))
            self.refresh()

    def start_recognition(self):
        try:
            threshold = float(self.threshold_var.get())
            if not 10 <= threshold <= 150:
                raise ValueError("Enter a threshold between 10 and 150.")
            self.threshold = threshold
            self.recognizer, self.labels = load_model(self.store)
        except Exception as exc:
            messagebox.showerror("Recognition unavailable", str(exc))
            return
        if not self.open_camera():
            return
        self.mode = "recognize"
        self.stable.reset()
        self.recorded.clear()
        self.progress["value"] = 0
        self.set_busy(True)
        self.mode_text.set("Live recognition")
        self.status.set("Only consenting participants should appear in the camera.")
        self.tick()

    def tick(self):
        self.callback = None
        if not self.mode or self.camera is None:
            return
        try:
            ok, frame = self.camera.read()
            if not ok:
                raise RuntimeError("No frame received from camera.")
            frame = cv2.flip(frame, 1)
            gray, faces = detect_faces(self.detector, frame)
            for x, y, w, h in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (145, 210, 80), 2)
            if len(faces) != 1:
                self.stable.reset()
                self.status.set("Show exactly one face in the camera." if len(faces) else "No face detected.")
            elif self.mode == "register":
                good, hint = sample_quality(gray, faces[0])
                if good and time.monotonic() - self.last_capture >= 0.40:
                    self.samples.append(png_bytes(prepare_face(gray, faces[0])))
                    self.last_capture = time.monotonic()
                    self.progress["value"] = len(self.samples)
                self.status.set(f"Samples: {len(self.samples)}/{SAMPLE_COUNT} — {hint}")
                if len(self.samples) >= SAMPLE_COUNT:
                    self.store.save_person(self.registration_name, self.samples)
                    self.stop()
                    self.name.set("")
                    self.consent.set(False)
                    self.status.set("Registration saved. Train the model before recognition.")
                    return
            else:
                label, distance = self.recognizer.predict(prepare_face(gray, faces[0]))
                person = self.labels.get(str(label)) if distance <= self.threshold else None
                stable = self.stable.update(person["id"] if person else None)
                name = person["name"] if person else "Unknown"
                x, y, w, h = faces[0]
                color = (126, 213, 79) if person else (70, 95, 230)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                # OpenCV's default font is ASCII; full Unicode remains visible in status.
                overlay = name.encode("ascii", "replace").decode("ascii")
                cv2.putText(frame, overlay[:30], (x, max(25, y-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                if person and stable:
                    key = (date.today().isoformat(), person["id"])
                    if key not in self.recorded:
                        added = self.store.mark_attendance(person, distance)
                        self.recorded.add(key)
                        self.refresh()
                        self.status.set(f"{name}: {'attendance saved' if added else 'already marked today'}. Distance {distance:.1f}.")
                    else:
                        self.status.set(f"{name}: attendance recorded today. Distance {distance:.1f}.")
                elif person:
                    self.status.set(f"Possible match: {name}. Hold still for confirmation. Distance {distance:.1f}.")
                else:
                    self.status.set(f"Unknown face. No attendance recorded. Distance {distance:.1f}.")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image.thumbnail((max(320, self.preview.winfo_width()-4),
                             max(220, self.preview.winfo_height()-4)))
            self.photo = ImageTk.PhotoImage(image)
            self.preview.configure(image=self.photo, text="")
            self.callback = self.root.after(25, self.tick)
        except Exception as exc:
            self.stop()
            messagebox.showerror("Camera processing error", str(exc))

    def stop(self):
        if self.callback is not None:
            self.root.after_cancel(self.callback)
            self.callback = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.mode = None
        self.samples.clear()
        self.stable.reset()
        self.recognizer = None
        self.labels = {}
        self.preview.configure(image="", text="Camera off\n\nSelect a camera action to begin.")
        self.photo = None
        self.mode_text.set("Camera off")
        self.status.set("Camera stopped. Unsaved enrollment samples discarded.")
        self.progress["value"] = 0
        self.set_busy(False)

    def delete(self):
        selection = self.table.selection()
        if not selection:
            messagebox.showinfo("Delete enrollment", "Select a registered person first.")
            return
        if messagebox.askyesno("Delete enrollment",
                               "Delete this person's face images and the trained model? "
                               "Past attendance rows will remain in the CSV."):
            try:
                self.store.delete_person(selection[0])
                self.refresh()
                self.status.set("Enrollment deleted. Retrain for remaining people.")
            except Exception as exc:
                messagebox.showerror("Delete error", str(exc))

    def open_csv(self):
        path = self.store.attendance_path
        if not path.exists():
            messagebox.showinfo("Attendance", "No attendance has been recorded yet.")
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError as exc:
            messagebox.showerror("Cannot open CSV", f"{path}\n{exc}")

    def close(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    try:
        App(root)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("FaceTrack AI", str(exc))
        root.destroy()
