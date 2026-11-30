"""Interactive GUI Wizard for Smart Macro Setup, Click Recording, and Launching."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import mss
import numpy as np
from PIL import Image, ImageTk

from bot.config import (
    DEFAULT_COMBAT_PRIORITY,
    MISSION_MODE_LABELS,
    TEMPLATE_CATALOG,
    BotConfig,
    GameRegion,
    TemplateCatalogItem,
    find_missing_heart_templates,
    find_missing_required_templates,
    load_config,
    save_config,
)
from bot.dpi import enable_dpi_awareness
from bot.progress import KNOWN_FRIEND_PRESETS, parse_friend_names_text
from bot.recorder import MouseMacroRecorder, RecordedEvent, RecordedMacro
from bot.runner import MssScreenBackend
from bot.vision import TemplateMatcher, load_template_from_array

BASE_DIR = Path(__file__).resolve().parent


def grab_virtual_desktop() -> tuple[np.ndarray, int, int, int, int]:
    """Capture the full Windows virtual desktop (supports multi-monitor)."""
    with mss.mss() as sct:
        virt = sct.monitors[0]
        shot = sct.grab(virt)
        bgr = np.ascontiguousarray(np.asarray(shot, dtype=np.uint8)[:, :, :3])
        return (
            bgr,
            int(virt["left"]),
            int(virt["top"]),
            int(virt["width"]),
            int(virt["height"]),
        )


class RegionSnipOverlay(tk.Toplevel):
    """Fullscreen screenshot overlay allowing click-and-drag rectangle selection."""

    def __init__(
        self,
        master: tk.Misc,
        screenshot_bgr: np.ndarray,
        virt_left: int,
        virt_top: int,
        virt_width: int,
        virt_height: int,
        prompt_text: str,
    ) -> None:
        super().__init__(master)
        self.result_box: tuple[int, int, int, int] | None = None
        self._start_x = 0
        self._start_y = 0
        self._rect_id: int | None = None

        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.geometry(f"{virt_width}x{virt_height}+{virt_left}+{virt_top}")

        rgb = cv2.cvtColor(screenshot_bgr, cv2.COLOR_BGR2RGB)
        dimmed = (rgb.astype(np.float32) * 0.72).astype(np.uint8)
        self._tk_img = ImageTk.PhotoImage(Image.fromarray(dimmed))

        self._canvas = tk.Canvas(
            self,
            width=virt_width,
            height=virt_height,
            highlightthickness=0,
            cursor="crosshair",
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_img)
        self._canvas.create_rectangle(
            16, 16, min(virt_width - 16, 780), 64,
            fill="#111827", outline="#38bdf8", width=2,
        )
        self._canvas.create_text(
            28, 40, anchor=tk.W,
            text=f"{prompt_text}   (Drag mouse untuk memilih | Tekan ESC untuk batal)",
            fill="#f8fafc",
            font=("Segoe UI", 11, "bold"),
        )

        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Escape>", self._on_cancel)
        self.focus_force()
        self.grab_set()

    def _on_press(self, event: tk.Event) -> None:
        self._start_x = int(event.x)
        self._start_y = int(event.y)
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
        self._rect_id = self._canvas.create_rectangle(
            self._start_x, self._start_y, self._start_x, self._start_y,
            outline="#22c55e", width=2,
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self._rect_id is not None:
            self._canvas.coords(self._rect_id, self._start_x, self._start_y, int(event.x), int(event.y))

    def _on_release(self, event: tk.Event) -> None:
        x1, x2 = sorted((self._start_x, int(event.x)))
        y1, y2 = sorted((self._start_y, int(event.y)))
        w = x2 - x1
        h = y2 - y1
        if w >= 8 and h >= 8:
            self.result_box = (x1, y1, w, h)
        self.destroy()

    def _on_cancel(self, _event: tk.Event) -> None:
        self.result_box = None
        self.destroy()


class RecordedClicksDialog(tk.Toplevel):
    """Lets the user inspect recorded clicks and map their auto-crops to Smart Macro templates."""

    def __init__(
        self,
        master: "MacroWizardApp",
        macro: RecordedMacro,
        recordings_dir: Path,
    ) -> None:
        super().__init__(master)
        self.app = master
        self.macro = macro
        self.recordings_dir = recordings_dir
        self._preview_img: ImageTk.PhotoImage | None = None

        self.title("Hasil Rekaman Klik — Pilih & Simpan ke Template")
        self.geometry("760x480")
        self.minsize(680, 420)

        clicks = macro.click_events
        ttk.Label(
            self,
            text=f"Terekam {len(clicks)} klik ({len(macro.events)} total gerakan). "
                 "Pilih satu klik di kiri lalu simpan gambarnya ke template target:",
            padding=10,
            wraplength=730,
        ).pack(anchor=tk.W)

        body = ttk.Frame(self, padding=(10, 0, 10, 10))
        body.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(body, font=("Segoe UI", 10), exportselection=False)
        for idx, ev in enumerate(clicks, start=1):
            self.listbox.insert(
                tk.END,
                f"#{idx:02d}  Klik ({ev.x}, {ev.y})  jeda={ev.delay:.2f}s  [{ev.crop_file or 'tanpa gambar'}]",
            )
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        right = ttk.Frame(body, padding=(14, 0, 0, 0), width=300)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        self.preview = ttk.Label(right, text="Pilih klik untuk preview", relief=tk.GROOVE, anchor=tk.CENTER)
        self.preview.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        ttk.Label(right, text="Jadikan Template:").pack(anchor=tk.W)
        self.target_var = tk.StringVar(value="btn_charge")
        choices = [f"{item.name} — {item.title}" for item in TEMPLATE_CATALOG]
        self.combo = ttk.Combobox(right, values=choices, state="readonly")
        default_idx = next((i for i, item in enumerate(TEMPLATE_CATALOG) if item.name == "btn_charge"), 0)
        self.combo.current(default_idx)
        self.combo.pack(fill=tk.X, pady=(4, 8))

        ttk.Button(right, text="Simpan Crop Klik ke Template Ini", command=self._assign_to_template).pack(fill=tk.X)

        if clicks:
            self.listbox.selection_set(0)
            self._on_select(None)

    def _selected_click(self) -> RecordedEvent | None:
        sel = self.listbox.curselection()
        if not sel:
            return None
        return self.macro.click_events[int(sel[0])]

    def _on_select(self, _event: tk.Event | None) -> None:
        ev = self._selected_click()
        if ev is None or not ev.crop_file:
            self._preview_img = None
            self.preview.configure(image="", text="Tanpa preview")
            return
        path = self.recordings_dir / ev.crop_file
        if not path.exists():
            self._preview_img = None
            self.preview.configure(image="", text="File tidak ditemukan")
            return
        img = Image.open(path)
        img = img.resize((min(240, img.width * 3), min(240, img.height * 3)), Image.Resampling.NEAREST)
        self._preview_img = ImageTk.PhotoImage(img)
        self.preview.configure(image=self._preview_img, text="")

    def _assign_to_template(self) -> None:
        ev = self._selected_click()
        if ev is None or not ev.crop_file:
            messagebox.showwarning("Belum Dipilih", "Pilih klik yang memiliki gambar preview terlebih dahulu.", parent=self)
            return
        src = self.recordings_dir / ev.crop_file
        if not src.exists():
            return
        idx = self.combo.current()
        if idx < 0:
            return
        item = TEMPLATE_CATALOG[idx]
        dst = self.app.templates_dir / (self.app.config_data.templates[item.name].filename if item.name in self.app.config_data.templates else f"{item.name}.png")
        shutil.copy2(src, dst)
        self.app.refresh_after_external_change(item.name)
        messagebox.showinfo("Tersimpan", f"Gambar klik disimpan sebagai template '{item.name}'.", parent=self)


class MacroWizardApp(tk.Tk):
    """Tkinter wizard for templates, mouse recording, settings, and launching."""

    def __init__(self, config_path: Path) -> None:
        super().__init__()
        self.config_path = config_path
        self.config_data: BotConfig = load_config(config_path)
        self.templates_dir = self.config_data.resolve_templates_dir(BASE_DIR)
        self.recordings_dir = self.config_data.resolve_recordings_dir(BASE_DIR)
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.matcher = TemplateMatcher()
        self._preview_photo: ImageTk.PhotoImage | None = None

        self.title("Ninja Saga Smart Macro & Recorder — Event Turkey Boss (Labu)")
        self.geometry("940x650")
        self.minsize(840, 580)

        self._build_ui()
        self._refresh_list()
        self._on_select(None)

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=10)
        top.pack(fill=tk.X)

        self.region_var = tk.StringVar()
        self._update_region_label()
        ttk.Label(top, text="1. Area Game Browser:", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        ttk.Label(top, textvariable=self.region_var, padding=(8, 0)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(top, text="Pilih Area Browser (Jeda 2s)", command=self._capture_game_region).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Reset Full Layar", command=self._reset_game_region).pack(side=tk.LEFT)

        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10)

        # Settings bar
        cfg_bar = ttk.LabelFrame(self, text="Pengaturan Spam Misi, Recruit Teman & Token", padding=8)
        cfg_bar.pack(fill=tk.X, padx=10, pady=(8, 4))

        cfg_row1 = ttk.Frame(cfg_bar)
        cfg_row1.pack(fill=tk.X)

        ttk.Label(cfg_row1, text="Target Putaran:").pack(side=tk.LEFT)
        self.unlimited_runs_var = tk.BooleanVar(value=self.config_data.max_runs is None)
        self.max_runs_var = tk.IntVar(
            value=self.config_data.max_runs if self.config_data.max_runs is not None else 30
        )
        self.max_runs_spin = ttk.Spinbox(cfg_row1, from_=1, to=999, width=5, textvariable=self.max_runs_var)
        self.max_runs_spin.pack(side=tk.LEFT, padx=(4, 4))
        ttk.Checkbutton(
            cfg_row1,
            text="Tanpa Batas",
            variable=self.unlimited_runs_var,
            command=self._sync_limit_states,
        ).pack(side=tk.LEFT, padx=(0, 12))

        self.allow_token_var = tk.BooleanVar(value=self.config_data.allow_token_refill)
        ttk.Checkbutton(
            cfg_row1,
            text="Beli Heart (30 Token) jika kosong",
            variable=self.allow_token_var,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(cfg_row1, text="Maks Refill:").pack(side=tk.LEFT)
        self.unlimited_refills_var = tk.BooleanVar(value=self.config_data.max_token_refills is None)
        self.max_refills_var = tk.IntVar(
            value=self.config_data.max_token_refills if self.config_data.max_token_refills is not None else 5
        )
        self.max_refills_spin = ttk.Spinbox(cfg_row1, from_=0, to=100, width=4, textvariable=self.max_refills_var)
        self.max_refills_spin.pack(side=tk.LEFT, padx=(4, 4))
        ttk.Checkbutton(
            cfg_row1,
            text="Tanpa Batas",
            variable=self.unlimited_refills_var,
            command=self._sync_limit_states,
        ).pack(side=tk.LEFT, padx=(0, 12))
        self._sync_limit_states()

        ttk.Button(cfg_row1, text="Simpan", command=self._save_settings).pack(side=tk.RIGHT)

        cfg_row2 = ttk.Frame(cfg_bar)
        cfg_row2.pack(fill=tk.X, pady=(6, 0))

        ttk.Label(cfg_row2, text="Misi:").pack(side=tk.LEFT)
        self.mission_mode_var = tk.StringVar(
            value=MISSION_MODE_LABELS.get(self.config_data.mission_mode, MISSION_MODE_LABELS["turkey_pumpkin"])
        )
        ttk.Combobox(
            cfg_row2,
            textvariable=self.mission_mode_var,
            values=[
                MISSION_MODE_LABELS["turkey_pumpkin"],
                MISSION_MODE_LABELS["assassins_plot"],
                MISSION_MODE_LABELS["blacksmith_trouble"],
            ],
            state="readonly",
            width=31,
        ).pack(side=tk.LEFT, padx=(4, 12))

        self.auto_recruit_var = tk.BooleanVar(value=self.config_data.auto_recruit_friends)
        ttk.Checkbutton(
            cfg_row2,
            text="Recruit:",
            variable=self.auto_recruit_var,
        ).pack(side=tk.LEFT, padx=(0, 4))

        self.recruit_mode_var = tk.StringVar(
            value="Smart (Lv <= Aku)" if self.config_data.recruit_mode == "smart" else "Manual"
        )
        ttk.Combobox(
            cfg_row2,
            textvariable=self.recruit_mode_var,
            values=["Smart (Lv <= Aku)", "Manual"],
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT, padx=(0, 4))

        cur_friends = ", ".join(self.config_data.recruit_friends)
        f_vals = list(KNOWN_FRIEND_PRESETS)
        if cur_friends and cur_friends not in f_vals:
            f_vals.insert(0, cur_friends)
        self.recruit_friends_var = tk.StringVar(value=cur_friends or "Wyz, emdiphi")
        ttk.Combobox(
            cfg_row2,
            textvariable=self.recruit_friends_var,
            values=f_vals,
            state="normal",
            width=18,
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(cfg_row2, text="Target Lv:").pack(side=tk.LEFT)
        lv_vals = ["Tanpa Target"] + [f"Lv {lv}" for lv in range(45, 86)]
        self.target_level_var = tk.StringVar(
            value=f"Lv {self.config_data.target_level}" if self.config_data.target_level is not None else "Tanpa Target"
        )
        ttk.Combobox(
            cfg_row2,
            textvariable=self.target_level_var,
            values=lv_vals,
            state="normal",
            width=12,
        ).pack(side=tk.LEFT, padx=(4, 10))

        ttk.Label(cfg_row2, text="Skill:").pack(side=tk.LEFT)
        if "jutsu_2" in self.config_data.combat_priority:
            prio_default = "Semua Jutsu -> Attack -> Charge"
        elif "attack" in self.config_data.combat_priority:
            prio_default = "Jutsu 1 -> Attack -> Charge"
        else:
            prio_default = "Jutsu 1 -> Charge"
        self.priority_var = tk.StringVar(value=prio_default)
        ttk.Combobox(
            cfg_row2,
            textvariable=self.priority_var,
            values=[
                "Semua Jutsu -> Attack -> Charge",
                "Jutsu 1 -> Attack -> Charge",
                "Jutsu 1 -> Charge",
            ],
            state="readonly",
            width=28,
        ).pack(side=tk.LEFT, padx=(4, 8))

        # Body: template list + inspector
        body = ttk.Frame(self, padding=10)
        body.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(
            left,
            text="2. Daftar Template Tombol & Layar (yang belum [OK] silakan di-Capture / Rekam):",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor=tk.W, pady=(0, 6))

        list_frame = ttk.Frame(left)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.listbox = tk.Listbox(list_frame, font=("Segoe UI", 10), exportselection=False)
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        right = ttk.Frame(body, padding=(14, 0, 0, 0), width=370)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        self.detail_title = ttk.Label(right, text="", font=("Segoe UI", 11, "bold"), wraplength=350)
        self.detail_title.pack(anchor=tk.W, pady=(0, 4))

        self.detail_badge = ttk.Label(right, text="", font=("Segoe UI", 9, "bold"))
        self.detail_badge.pack(anchor=tk.W, pady=(0, 6))

        self.detail_instruction = ttk.Label(right, text="", wraplength=350, justify=tk.LEFT)
        self.detail_instruction.pack(anchor=tk.W, pady=(0, 10))

        btn_row = ttk.Frame(right)
        btn_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(
            btn_row,
            text="Capture (Jeda 2s)",
            command=lambda: self._capture_selected_template(delay=2.0),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(
            btn_row,
            text="Capture Langsung",
            command=lambda: self._capture_selected_template(delay=0.25),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(right, text="Hapus Template Ini", command=self._delete_selected_template).pack(fill=tk.X, pady=(0, 8))

        self.preview_label = ttk.Label(right, text="Belum ada gambar", relief=tk.GROOVE, anchor=tk.CENTER)
        self.preview_label.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        # Action bar: Recorder + Replay + Smart Macro Runner
        actions = ttk.LabelFrame(self, text="3. Rekam Gerakan & Jalankan Automasi (Toggle ON/OFF: HUD / Alt+X / F8 | Stop: Ctrl+Alt+Q)", padding=8)
        actions.pack(fill=tk.X, padx=10, pady=(0, 6))

        row1 = ttk.Frame(actions)
        row1.pack(fill=tk.X)
        ttk.Button(row1, text="Rekam 1 Putaran (Stop: F9)", command=self._record_macro).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row1, text="Lihat Hasil Rekaman", command=self._open_last_recording).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row1, text="Replay Rekaman", command=lambda: self._launch_cli("--mode", "replay")).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Button(row1, text="Test Dry-Run (45s)", command=lambda: self._launch_cli("--dry-run", "--duration", "45", "--debug-frames")).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(row1, text="Jalankan (Mulai OFF)", command=lambda: self._launch_cli("--start-paused", "--debug-frames")).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(row1, text="Jalankan Smart Macro", command=lambda: self._launch_cli("--debug-frames")).pack(side=tk.RIGHT)

        row2 = ttk.Frame(actions)
        row2.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(
            row2,
            text="Jalankan di Monitor Kanan (Tanpa Ganggu Kursor)",
            command=lambda: self._launch_cli("--browser-bg", "--start-paused", "--debug-frames"),
        ).pack(side=tk.LEFT)
        ttk.Label(
            row2,
            text="Membuka browser khusus Ninja Saga di monitor kanan (CDP); kursormu tetap bebas dipakai di layar utama.",
        ).pack(side=tk.LEFT, padx=(10, 0))

        self.status_var = tk.StringVar(value="Siap! 8 Jutsu + Heart 30 Token + Charge + Level Up + Floating ON/OFF HUD lengkap.")
        ttk.Label(self, textvariable=self.status_var, padding=(10, 6), relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X)

    def _sync_limit_states(self) -> None:
        self.max_runs_spin.configure(state=tk.DISABLED if self.unlimited_runs_var.get() else "normal")
        self.max_refills_spin.configure(state=tk.DISABLED if self.unlimited_refills_var.get() else "normal")

    def _save_settings(self) -> None:
        self.config_data.max_runs = None if self.unlimited_runs_var.get() else max(1, int(self.max_runs_var.get()))
        self.config_data.allow_token_refill = bool(self.allow_token_var.get())
        self.config_data.auto_recruit_friends = bool(self.auto_recruit_var.get())
        self.config_data.recruit_mode = "smart" if self.recruit_mode_var.get().startswith("Smart") else "manual"
        parsed_friends = parse_friend_names_text(self.recruit_friends_var.get())
        self.config_data.recruit_friends = parsed_friends
        raw_lv = "".join(ch for ch in self.target_level_var.get() if ch.isdigit())
        self.config_data.target_level = int(raw_lv) if raw_lv else None
        selected_mission = self.mission_mode_var.get()
        if selected_mission == MISSION_MODE_LABELS["assassins_plot"]:
            self.config_data.mission_mode = "assassins_plot"
            self.config_data.mission_name = MISSION_MODE_LABELS["assassins_plot"]
        elif selected_mission == MISSION_MODE_LABELS["blacksmith_trouble"]:
            self.config_data.mission_mode = "blacksmith_trouble"
            self.config_data.mission_name = MISSION_MODE_LABELS["blacksmith_trouble"]
        else:
            self.config_data.mission_mode = "turkey_pumpkin"
            self.config_data.mission_name = MISSION_MODE_LABELS["turkey_pumpkin"]
        self.config_data.max_token_refills = (
            None if self.unlimited_refills_var.get() else max(0, int(self.max_refills_var.get()))
        )
        choice = self.priority_var.get()
        if choice == "Semua Jutsu -> Attack -> Charge":
            self.config_data.combat_priority = DEFAULT_COMBAT_PRIORITY
        elif choice == "Jutsu 1 -> Charge":
            self.config_data.combat_priority = ("jutsu_purple", "charge")
        else:
            self.config_data.combat_priority = ("jutsu_purple", "attack", "charge")
        save_config(self.config_data, self.config_path)
        self.status_var.set("Pengaturan disimpan ke config.json.")

    def _update_region_label(self) -> None:
        reg = self.config_data.game_region
        if reg is None:
            self.region_var.set("Full Monitor Utama (disarankan pilih kotak area browser game)")
        else:
            self.region_var.set(f"{reg.width}x{reg.height} di ({reg.left}, {reg.top})")

    def _template_path(self, item: TemplateCatalogItem) -> Path:
        spec = self.config_data.templates.get(item.name)
        filename = spec.filename if spec else f"{item.name}.png"
        return self.templates_dir / filename

    def _refresh_list(self, keep_index: int = 0) -> None:
        self.listbox.delete(0, tk.END)
        for item in TEMPLATE_CATALOG:
            exists = self._template_path(item).exists()
            if item.required:
                tag = "WAJIB"
            elif item.name in ("heart_filled", "btn_heart_plus", "popup_token_confirm", "btn_token_ok"):
                tag = "Step 3"
            else:
                tag = "Opsional"
            mark = "[OK]" if exists else "[  ]"
            self.listbox.insert(tk.END, f"{mark} ({tag}) {item.title}")
        if TEMPLATE_CATALOG:
            idx = max(0, min(keep_index, len(TEMPLATE_CATALOG) - 1))
            self.listbox.selection_set(idx)
            self.listbox.see(idx)

    def refresh_after_external_change(self, template_name: str) -> None:
        idx = next((i for i, item in enumerate(TEMPLATE_CATALOG) if item.name == template_name), 0)
        self._refresh_list(keep_index=idx)
        self._on_select(None)

    def _selected_item(self) -> tuple[int, TemplateCatalogItem] | None:
        sel = self.listbox.curselection()
        if not sel:
            return None
        idx = int(sel[0])
        return idx, TEMPLATE_CATALOG[idx]

    def _on_select(self, _event: tk.Event | None) -> None:
        picked = self._selected_item()
        if not picked:
            return
        _, item = picked
        path = self._template_path(item)
        self.detail_title.configure(text=item.title)
        self.detail_badge.configure(
            text=("Status: WAJIB — " if item.required else "Status: Step 3 / Opsional — ")
            + ("Sudah tersimpan" if path.exists() else "Belum diambil")
        )
        self.detail_instruction.configure(text=item.instruction)

        if path.exists():
            img = Image.open(path)
            img.thumbnail((320, 170))
            self._preview_photo = ImageTk.PhotoImage(img)
            self.preview_label.configure(image=self._preview_photo, text="")
        else:
            self._preview_photo = None
            self.preview_label.configure(image="", text="Belum ada gambar")

    def _capture_with_overlay(
        self,
        delay: float,
        prompt_text: str,
    ) -> tuple[np.ndarray, tuple[int, int, int, int], int, int] | None:
        self.withdraw()
        self.update()
        time.sleep(delay)
        desktop_bgr, vleft, vtop, vwidth, vheight = grab_virtual_desktop()
        overlay = RegionSnipOverlay(self, desktop_bgr, vleft, vtop, vwidth, vheight, prompt_text)
        self.wait_window(overlay)
        self.deiconify()
        self.lift()
        if overlay.result_box is None:
            return None
        return desktop_bgr, overlay.result_box, vleft, vtop

    def _capture_game_region(self) -> None:
        self.status_var.set("Menunggu 2 detik — tampilkan jendela browser Ninja Saga...")
        self.update()
        res = self._capture_with_overlay(2.0, "Tarik kotak mengelilingi area game Ninja Saga di browser")
        if res is None:
            self.status_var.set("Pemilihan area game dibatalkan.")
            return
        _, (rx, ry, rw, rh), vleft, vtop = res
        self.config_data.game_region = GameRegion(
            left=vleft + rx,
            top=vtop + ry,
            width=rw,
            height=rh,
        )
        save_config(self.config_data, self.config_path)
        self._update_region_label()
        self.status_var.set(f"Area game disimpan: {rw}x{rh} di ({vleft + rx}, {vtop + ry}).")

    def _reset_game_region(self) -> None:
        self.config_data.game_region = None
        save_config(self.config_data, self.config_path)
        self._update_region_label()
        self.status_var.set("Area game di-reset ke Full Monitor Utama.")

    def _capture_selected_template(self, *, delay: float) -> None:
        picked = self._selected_item()
        if not picked:
            return
        idx, item = picked
        self.status_var.set(f"Menunggu {delay:.1f}s — arahkan browser ke: {item.title}")
        self.update()
        res = self._capture_with_overlay(delay, f"Crop area: {item.title}")
        if res is None:
            self.status_var.set("Capture dibatalkan.")
            return

        desktop_bgr, (rx, ry, rw, rh), vleft, vtop = res
        crop = np.ascontiguousarray(desktop_bgr[ry : ry + rh, rx : rx + rw])
        path = self._template_path(item)
        cv2.imwrite(str(path), crop)

        spec = self.config_data.templates[item.name]
        loaded = load_template_from_array(spec, crop)
        test_match = self.matcher.inspect(desktop_bgr, loaded, offset_x=vleft, offset_y=vtop)

        self._refresh_list(keep_index=idx)
        self._on_select(None)
        if test_match.matched:
            self.status_var.set(
                f"Tersimpan {path.name} ({rw}x{rh}). Verifikasi match: OK (skor {test_match.score:.2f})."
            )
        else:
            self.status_var.set(
                f"Tersimpan {path.name}, catatan: {test_match.reason} (skor {test_match.score:.2f})."
            )

    def _delete_selected_template(self) -> None:
        picked = self._selected_item()
        if not picked:
            return
        idx, item = picked
        path = self._template_path(item)
        if path.exists():
            path.unlink()
            self._refresh_list(keep_index=idx)
            self._on_select(None)
            self.status_var.set(f"Template {path.name} dihapus.")

    def _record_macro(self) -> None:
        self._save_settings()
        messagebox.showinfo(
            "Siap Merekam (F9 untuk Stop)",
            "Setelah menekan OK, tunggu 2 detik lalu mainkan 1 putaran misi di browser.\n"
            "Setiap klikmu akan otomatis difoto & dipelajari.\n\n"
            "Jika sudah selesai, tekan tombol F9 (atau F8) di keyboard!",
            parent=self,
        )
        self.status_var.set("Merekam di background... Mainkan di browser, tekan F9 untuk selesai.")
        self.withdraw()
        self.update()

        def worker() -> None:
            time.sleep(2.0)
            screen = MssScreenBackend()
            recorder = MouseMacroRecorder(
                screen,
                self.recordings_dir,
                game_region=self.config_data.game_region,
            )
            try:
                macro = recorder.record(name="turkey_pumpkin_recorded")
            finally:
                screen.close()
            macro_path = self.recordings_dir / "last_macro.json"
            macro.save(macro_path)
            self.after(0, lambda: self._on_record_finished(macro))

        threading.Thread(target=worker, daemon=True).start()

    def _on_record_finished(self, macro: RecordedMacro) -> None:
        self.deiconify()
        self.lift()
        self.status_var.set(
            f"Rekaman selesai! {len(macro.click_events)} klik tersimpan ke recordings/last_macro.json."
        )
        if macro.click_events:
            RecordedClicksDialog(self, macro, self.recordings_dir)
        else:
            messagebox.showwarning(
                "Tidak Ada Klik Terekam",
                "Tidak ada klik di dalam Area Game Browser.\nPastikan Area Game sudah sesuai atau Reset Full Layar.",
                parent=self,
            )

    def _open_last_recording(self) -> None:
        macro_path = self.recordings_dir / "last_macro.json"
        if not macro_path.exists():
            messagebox.showinfo(
                "Belum Ada Rekaman",
                "Klik 'Rekam 1 Putaran (Stop: F9)' dulu sambil main 1 kali di browser.",
                parent=self,
            )
            return
        macro = RecordedMacro.load(macro_path)
        RecordedClicksDialog(self, macro, self.recordings_dir)

    def _launch_cli(self, *extra_args: str) -> None:
        self._save_settings()
        if "--mode" not in extra_args:
            missing = find_missing_required_templates(self.config_data, BASE_DIR)
            if missing:
                names = "\n".join(f"- {m.name}.png ({m.title})" for m in missing)
                messagebox.showwarning(
                    "Template Wajib Belum Lengkap",
                    f"Silakan capture dulu template wajib berikut:\n\n{names}",
                    parent=self,
                )
                return

            missing_heart = find_missing_heart_templates(self.config_data, BASE_DIR)
            if missing_heart and "--dry-run" not in extra_args:
                proceed = messagebox.askyesno(
                    "Template Step 3 Belum Lengkap",
                    "Template isi ulang Heart (30 Token) belum lengkap:\n"
                    + ", ".join(missing_heart)
                    + "\n\nBot tetap bisa bertarung selama Heart masih ada, "
                      "tapi belum bisa beli Heart otomatis saat kosong.\nLanjut jalankan?",
                    parent=self,
                )
                if not proceed:
                    return

        cmd = [sys.executable, str(BASE_DIR / "run_bot.py"), *extra_args]
        creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen(cmd, cwd=str(BASE_DIR), creationflags=creation_flags)
        self.status_var.set("Proses dijalankan di jendela terminal baru (tekan F8 kapan saja untuk berhenti).")


def run_check(config_path: Path) -> int:
    cfg = load_config(config_path)
    missing = find_missing_required_templates(cfg, BASE_DIR)
    missing_heart = find_missing_heart_templates(cfg, BASE_DIR)
    print(f"Konfigurasi : {config_path}")
    print(f"Misi        : {cfg.mission_name}")
    print(f"Area Game   : {cfg.game_region.to_dict() if cfg.game_region else 'Full monitor utama'}")
    if not missing:
        print("Wajib       : Semua template wajib sudah ada.")
    else:
        print("Wajib belum lengkap:")
        for item in missing:
            print(f"  - {item.name}: {item.title}")
    if missing_heart:
        print(f"Step 3 Heart: Belum lengkap -> {', '.join(missing_heart)}")
    else:
        print("Step 3 Heart: Lengkap.")
    return 0 if not missing else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wizard setup & recorder Ninja Saga Boss Macro")
    parser.add_argument("--config", type=Path, default=BASE_DIR / "config.json")
    parser.add_argument("--check", action="store_true", help="Cek kelengkapan template tanpa membuka GUI")
    args = parser.parse_args(argv)

    if args.check:
        return run_check(args.config)

    enable_dpi_awareness()
    app = MacroWizardApp(args.config)
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
