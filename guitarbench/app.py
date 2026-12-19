"""GuitarBench desktop application shell."""

from __future__ import annotations

import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import threading

from .tk_runtime import configure_tk_runtime

configure_tk_runtime()

import tkinter as tk
from tkinter import messagebox, ttk

from . import __app_name__, __version__
from .audio import AudioManager, DeviceInfo
from .bench_page import BenchPage
from .compare_page import ComparePage
from .dashboard import DashboardPage
from .guide import GuidePage
from .live_page import LivePage
from .models import GuitarConfig
from .reports_page import ReportsPage
from .session import ValidationSession
from .settings_page import SettingsPage
from .setup_page import SetupPage
from .storage import AppSettings, BaselineStore, ProfileStore, ReadoutModelStore, SettingsStore
from . import theme
from .theme import COLORS, apply_theme


NAV_ITEMS = [
    ("dashboard", "Overview", "01"),
    ("setup", "Guitar setup", "02"),
    ("bench", "Test bench", "03"),
    ("live", "Live monitor", "04"),
    ("compare", "Audio compare", "05"),
    ("reports", "Reports", "06"),
    ("guide", "Workbench guide", "07"),
    ("settings", "Settings", "08"),
]
NAV_META = {key: (label, number) for key, label, number in NAV_ITEMS}


def resource_path(relative: str) -> Path:
    """Locate bundled assets in source, installed, and PyInstaller layouts."""
    bundle = getattr(sys, "_MEIPASS", None)
    base = Path(bundle) if bundle else Path(__file__).resolve().parent.parent
    return base / relative


class NavItem(tk.Frame):
    def __init__(self, master, label: str, number: str, command):
        super().__init__(master, bg=COLORS["sidebar"], cursor="hand2")
        self.command = command
        self.active = False
        self.marker = tk.Frame(self, bg=COLORS["sidebar"], width=3, height=38)
        self.marker.pack(side="left", fill="y")
        self.number = tk.Label(self, text=number, bg=COLORS["sidebar"], fg=COLORS["faint"], font=(theme.FONT, 8, "bold"), width=4)
        self.number.pack(side="left", padx=(8, 0))
        self.label = tk.Label(self, text=label, bg=COLORS["sidebar"], fg=COLORS["muted"], font=(theme.FONT, 10), anchor="w")
        self.label.pack(side="left", fill="x", expand=True, pady=10, padx=(3, 0))
        self.configure(height=38)
        for widget in (self, self.number, self.label):
            widget.bind("<Button-1>", self._click)
            widget.bind("<Enter>", self._enter)
            widget.bind("<Leave>", self._leave)

    def _click(self, _event=None):
        self.command()

    def _enter(self, _event=None):
        if not self.active:
            for widget in (self, self.number, self.label):
                widget.configure(bg=COLORS["panel"])
            self.marker.configure(bg=COLORS["panel"])

    def _leave(self, _event=None):
        if not self.active:
            for widget in (self, self.number, self.label):
                widget.configure(bg=COLORS["sidebar"])
            self.marker.configure(bg=COLORS["sidebar"])

    def set_active(self, active: bool):
        self.active = active
        bg = COLORS["panel_alt"] if active else COLORS["sidebar"]
        for widget in (self, self.number, self.label):
            widget.configure(bg=bg)
        self.marker.configure(bg=COLORS["accent"] if active else bg)
        self.label.configure(fg=COLORS["text"] if active else COLORS["muted"], font=(theme.FONT, 10, "bold" if active else "normal"))
        self.number.configure(fg=COLORS["accent"] if active else COLORS["faint"])


class GuitarBenchApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"{__app_name__} - Guitar electronics validation")
        self.root.geometry("1280x880")
        self.root.minsize(1120, 740)
        self._icon_image: tk.PhotoImage | None = None
        self._logo_image: tk.PhotoImage | None = None
        self._set_window_icon()
        self.style = apply_theme(root)
        self.settings_store = SettingsStore()
        self.profile_store = ProfileStore()
        self.baseline_store = BaselineStore()
        self.readout_store = ReadoutModelStore()
        self.settings: AppSettings = self.settings_store.load()
        self.current_config = self._initial_config()
        self.session = ValidationSession(self.current_config)
        self.audio = AudioManager()
        self.devices: dict[str, DeviceInfo] = {}
        self._device_labels: dict[str, str] = {}
        self._device_queue: Queue = Queue()
        self._connect_queue: Queue = Queue()
        self._active_page = "dashboard"
        self._nav_items: dict[str, NavItem] = {}
        self._device_scanning = False
        self._connecting = False

        self._build_shell()
        self._build_pages()
        self.show_page("dashboard")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(80, lambda: self.refresh_devices(auto_connect=True))
        self._center_window()

    def _set_window_icon(self) -> None:
        """Apply the desktop icon without making assets a runtime dependency."""
        try:
            png = resource_path("assets/guitarbench.png")
            if png.exists():
                self._icon_image = tk.PhotoImage(file=str(png))
                self.root.iconphoto(True, self._icon_image)
            if os.name == "nt":
                ico = resource_path("assets/guitarbench.ico")
                if ico.exists():
                    self.root.iconbitmap(default=str(ico))
        except tk.TclError:
            # Some minimal window managers do not support application icons.
            pass

    def _initial_config(self) -> GuitarConfig:
        if self.settings.last_profile:
            try:
                return self.profile_store.get(self.settings.last_profile)
            except (KeyError, ValueError):
                pass
        try:
            profiles = self.profile_store.list_profiles()
        except ValueError:
            # Setup displays the storage error and preserves the damaged file.
            return GuitarConfig.default()
        if profiles:
            return profiles[0]
        return GuitarConfig.default()

    def _build_shell(self):
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        sidebar = tk.Frame(self.root, bg=COLORS["sidebar"], width=258)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.columnconfigure(0, weight=1)
        sidebar.rowconfigure(3, weight=1)

        brand = tk.Frame(sidebar, bg=COLORS["sidebar"], padx=20, pady=18)
        brand.grid(row=0, column=0, sticky="ew")
        logo_path = resource_path("assets/guitarbench-mark.png")
        if logo_path.exists():
            self._logo_image = tk.PhotoImage(file=str(logo_path))
            mark = tk.Label(brand, image=self._logo_image, bg=COLORS["sidebar"], bd=0)
        else:
            mark = tk.Label(brand, text="GB", bg=COLORS["sidebar"], fg=COLORS["accent"],
                            font=(theme.DISPLAY, 20, "bold"), width=3)
        mark.pack(side="left", padx=(0, 8))
        brand_text = tk.Frame(brand, bg=COLORS["sidebar"])
        brand_text.pack(side="left")
        tk.Label(brand_text, text="GUITARBENCH", bg=COLORS["sidebar"], fg=COLORS["text"],
                 font=(theme.DISPLAY, 15, "bold")).pack(anchor="w")
        tk.Label(brand_text, text="ANALOG WORKBENCH", bg=COLORS["sidebar"], fg=COLORS["accent"],
                 font=(theme.FONT, 7, "bold")).pack(anchor="w", pady=(1, 0))

        divider = tk.Frame(sidebar, bg=COLORS["border"], height=1)
        divider.grid(row=1, column=0, sticky="ew", padx=16)
        tk.Label(sidebar, text="SHOP FLOOR", bg=COLORS["sidebar"], fg=COLORS["faint"],
                 font=(theme.FONT, 7, "bold"), padx=22, pady=11).grid(row=2, column=0, sticky="w")
        nav = tk.Frame(sidebar, bg=COLORS["sidebar"])
        nav.grid(row=3, column=0, sticky="new")
        for key, label, number in NAV_ITEMS:
            item = NavItem(nav, label, number, lambda page=key: self.show_page(page))
            item.pack(fill="x", padx=(0, 10), pady=1)
            self._nav_items[key] = item

        bottom = tk.Frame(sidebar, bg=COLORS["sidebar"], padx=16, pady=14)
        bottom.grid(row=4, column=0, sticky="sew")
        tk.Frame(bottom, bg=COLORS["border"], height=1).pack(fill="x", pady=(0, 13))
        tk.Label(bottom, text="SIGNAL INPUT", bg=COLORS["sidebar"], fg=COLORS["accent"],
                 font=(theme.FONT, 7, "bold")).pack(anchor="w")
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(bottom, textvariable=self.device_var, state="readonly", width=26)
        self.device_combo.pack(fill="x", pady=(6, 6))
        self.device_combo.bind("<<ComboboxSelected>>", lambda _e: self._device_selection_changed())
        self.connect_button = ttk.Button(bottom, text="Connect input", command=self.connect_selected, style="Accent.TButton")
        self.connect_button.pack(fill="x")
        status_row = tk.Frame(bottom, bg=COLORS["sidebar"])
        status_row.pack(fill="x", pady=(9, 1))
        self.status_dot = tk.Label(status_row, text="●", bg=COLORS["sidebar"], fg=COLORS["faint"], font=(theme.FONT, 8))
        self.status_dot.pack(side="left")
        self.status_label = tk.Label(status_row, text="Finding inputs...", bg=COLORS["sidebar"], fg=COLORS["muted"],
                                     font=(theme.FONT, 8), anchor="w", justify="left", wraplength=195)
        self.status_label.pack(side="left", padx=(4, 0))
        ttk.Button(bottom, text="Rescan audio inputs", style="Link.TButton", command=self.refresh_devices).pack(anchor="w", pady=(5, 0))
        tk.Label(bottom, text=f"v{__version__}  ·  LOCAL PROCESSING", bg=COLORS["sidebar"], fg=COLORS["faint"],
                 font=(theme.MONO, 7)).pack(anchor="w", pady=(9, 0))

        self.content = tk.Frame(self.root, bg=COLORS["bg"])
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(1, weight=1)

        topbar = tk.Frame(self.content, bg=COLORS["bg"], height=52)
        topbar.grid(row=0, column=0, sticky="ew")
        topbar.grid_propagate(False)
        topbar.columnconfigure(1, weight=1)
        tk.Frame(topbar, bg=COLORS["accent"], width=4, height=16).grid(row=0, column=0, padx=(30, 10))
        self.breadcrumb = tk.Label(
            topbar, text="WORKBENCH  /  01  OVERVIEW", bg=COLORS["bg"], fg=COLORS["muted"],
            font=(theme.MONO, 8, "bold"), anchor="w",
        )
        self.breadcrumb.grid(row=0, column=1, sticky="w")
        self.top_status = tk.Label(
            topbar, text="●  INPUT READY", bg=COLORS["bg"], fg=COLORS["accent"],
            font=(theme.MONO, 8, "bold"), anchor="e",
        )
        self.top_status.grid(row=0, column=2, sticky="e", padx=(0, 30))
        tk.Frame(self.content, bg=COLORS["border"], height=1).grid(row=0, column=0, sticky="sew")

        self.page_host = tk.Frame(self.content, bg=COLORS["bg"])
        self.page_host.grid(row=1, column=0, sticky="nsew")
        self.page_host.columnconfigure(0, weight=1)
        self.page_host.rowconfigure(0, weight=1)

        self.toast = tk.Label(
            self.root,
            text="",
            bg=COLORS["blue_bg"],
            fg=COLORS["blue"],
            font=(theme.FONT, 9),
            padx=14,
            pady=8,
            highlightthickness=1,
            highlightbackground=COLORS["blue"],
        )

    def _build_pages(self):
        self.pages: dict[str, ttk.Frame] = {
            "dashboard": DashboardPage(self.page_host, self),
            "setup": SetupPage(self.page_host, self),
            "bench": BenchPage(self.page_host, self),
            "live": LivePage(self.page_host, self),
            "compare": ComparePage(self.page_host, self),
            "reports": ReportsPage(self.page_host, self),
            "guide": GuidePage(self.page_host),
            "settings": SettingsPage(self.page_host, self),
        }
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")

    def _center_window(self):
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = max(0, (self.root.winfo_screenwidth() - width) // 2)
        y = max(0, (self.root.winfo_screenheight() - height) // 3)
        self.root.geometry(f"+{x}+{y}")

    # ---------- navigation and shared state ----------

    def show_page(self, name: str):
        if name not in self.pages:
            return
        page = self.pages[name]
        previous = self.pages.get(self._active_page)
        if previous is not None and previous is not page and hasattr(previous, "on_hide"):
            try:
                previous.on_hide()
            except Exception:
                pass
        self._active_page = name
        meta = NAV_META.get(name)
        if meta:
            self.breadcrumb.configure(text=f"WORKBENCH  /  {meta[1]}  {meta[0].upper()}")
        for key, item in self._nav_items.items():
            item.set_active(key == name)
        page.tkraise()
        if name == "dashboard":
            self.pages["dashboard"].refresh()
        elif name == "bench":
            self.pages["bench"].refresh_plan()
        elif name == "reports":
            self.pages["reports"].refresh()
        elif name == "settings":
            self.pages["settings"].refresh()

    def set_config(self, config: GuitarConfig):
        config.validate()
        old = self.current_config.to_dict()
        if old == config.to_dict():
            self.current_config = config
            return
        bench = self.pages.get("bench") if hasattr(self, "pages") else None
        if bench and bench._worker_active() and not bench.stop_capture(wait=True):
            raise RuntimeError("The audio capture is still stopping. Wait a moment before changing the guitar setup.")
        if self.session.active:
            self.session.stop()
        self.current_config = config
        self.session = ValidationSession(config)
        self.settings.last_profile = config.name
        self.settings_store.save(self.settings)
        if "bench" in self.pages:
            self.pages["bench"].sync()
        if "dashboard" in self.pages:
            self.pages["dashboard"].refresh()
        if "reports" in self.pages:
            self.pages["reports"].refresh()

    def save_profile(self, config: GuitarConfig):
        config.validate()
        self.profile_store.save(config)
        self.set_config(config)
        self.current_config = config
        self.settings.last_profile = config.name
        self.settings_store.save(self.settings)
        if "setup" in self.pages:
            self.pages["setup"].refresh_saved()

    def save_baseline(self) -> dict:
        results = self.session.ordered_results()
        if not results:
            raise RuntimeError("Run at least one test before saving a baseline.")
        record = self.baseline_store.save(self.current_config.name, results)
        self.notify(f"Baseline saved for '{self.current_config.name}'.")
        return record

    def current_baseline(self) -> dict | None:
        return self.baseline_store.get(self.current_config.name)

    def current_readout_model(self):
        """Load the calibrated live-readout model for the active profile."""
        record = self.readout_store.get(self.current_config.name)
        if record is None:
            return None
        from .readout import ReadoutModel

        return ReadoutModel.from_dict(record)

    def build_readout_model(self):
        """Build and save a live-readout model from the current bench results."""
        from .readout import build_model

        results = self.session.ordered_results()
        if not results:
            raise RuntimeError("Run the test bench before building a live-readout model.")
        model = build_model(self.current_config, results, self.current_config.name)
        if model is None:
            raise RuntimeError(
                "No pickup references were found in this run. Run at least the pickup tests first."
            )
        self.readout_store.save(self.current_config.name, model)
        self.notify(f"Live readout model built for '{self.current_config.name}'.")
        live = self.pages.get("live") if hasattr(self, "pages") else None
        if live is not None and hasattr(live, "reload_model"):
            live.reload_model()
        return model

    def prepare_for_tests(self) -> GuitarConfig:
        setup = self.pages.get("setup")
        if setup is not None:
            config = setup.collect_config()
            if config.to_dict() != self.current_config.to_dict():
                self.set_config(config)
                self.pages["bench"].refresh_plan()
        if not self.current_config.pickups:
            raise RuntimeError("Add at least one pickup before running the test bench.")
        if self.audio.connected_device is None:
            preferred = self.settings.recent_device
            available = [device.id for device in self.devices.values()]
            if not available:
                raise RuntimeError("No audio input is available. Rescan audio inputs in the sidebar.")
            self.audio.connect(preferred if preferred in available else available[0], self.settings.sample_rate)
            device = self.audio.connected_device
            if device:
                self._update_device_ui(device)
        return self.current_config

    def start_bench_with_config(self, config: GuitarConfig):
        self.set_config(config)
        self.save_profile(config)
        self.show_page("bench")

    def refresh_dashboard(self):
        page = self.pages.get("dashboard") if hasattr(self, "pages") else None
        if page:
            page.refresh()

    def refresh_reports(self):
        page = self.pages.get("reports") if hasattr(self, "pages") else None
        if page:
            page.refresh()

    def refresh_bench(self):
        page = self.pages.get("bench") if hasattr(self, "pages") else None
        if page:
            page.refresh_plan()

    def on_session_finished(self):
        self.refresh_dashboard()
        self.refresh_reports()

    def device_display_name(self) -> str:
        device = self.audio.connected_device
        if device is None:
            return "No input recorded"
        return device.display_name

    # ---------- audio device lifecycle ----------

    def refresh_devices(self, auto_connect: bool = False):
        if self._device_scanning:
            return
        self._device_scanning = True
        self.status_label.configure(text="Scanning inputs...", fg=COLORS["muted"])
        self.status_dot.configure(fg=COLORS["blue"])
        self._set_top_status("●  SCANNING INPUTS", COLORS["blue"])

        def worker():
            try:
                devices = self.audio.list_devices()
                self._device_queue.put(("done", devices))
            except Exception as exc:
                self._device_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self._poll_device_scan(auto_connect)

    def _poll_device_scan(self, auto_connect: bool):
        try:
            kind, value = self._device_queue.get_nowait()
        except Empty:
            self.root.after(80, lambda: self._poll_device_scan(auto_connect))
            return
        self._device_scanning = False
        if kind == "error":
            self.status_label.configure(text=str(value), fg=COLORS["red"])
            self.status_dot.configure(fg=COLORS["red"])
            return
        self.devices = {device.id: device for device in value}
        labels = {}
        for device in value:
            if device.is_demo:
                label = device.name
            else:
                # Lead with the host API so duplicate hardware entries (the same
                # interface exposed by MME, DirectSound, WASAPI, ...) are
                # distinguishable even when the name is clipped.
                label = f"{device.short_host_api}: {device.name}"
                if device.is_default:
                    label += " - default"
            if len(label) > 38:
                label = label[:37].rstrip() + "..."
            if label in labels:
                label = f"{label[:28]} #{device.id.split(':')[-1]}"
            labels[label] = device.id
        self._device_labels = labels
        values = list(labels)
        self.device_combo.configure(values=values)
        connected_id = self.audio.connected_device.id if self.audio.connected_device else None
        target_id = connected_id or self.settings.recent_device
        target_label = next((label for label, device_id in labels.items() if device_id == target_id), None)
        if target_label is None and values:
            target_label = values[0]
        if target_label:
            self.device_var.set(target_label)
        if auto_connect:
            target = labels.get(target_label, "")
            if target:
                self._connect_async(target)
        else:
            self._refresh_connection_status()
        self.pages["settings"].refresh() if "settings" in getattr(self, "pages", {}) else None

    def _device_selection_changed(self):
        label = self.device_var.get()
        device_id = self._device_labels.get(label)
        connected = self.audio.connected_device
        if device_id and connected and device_id != connected.id:
            self.connect_button.configure(text="Connect selected input")
            self.status_label.configure(text=f"{label} selected - press Connect", fg=COLORS["muted"])
            self.status_dot.configure(fg=COLORS["yellow"])
        elif connected and device_id == connected.id:
            self.connect_button.configure(text="Reconnect input")

    def connect_selected(self):
        if self.session.active:
            messagebox.showinfo("Test in progress", "Stop or finish the current run before changing the audio input.")
            return
        bench = self.pages.get("bench")
        if bench and bench._worker_active():
            messagebox.showinfo("Capture stopping", "Wait for the audio capture to stop before changing the input.")
            return
        label = self.device_var.get()
        device_id = self._device_labels.get(label)
        if not device_id:
            messagebox.showinfo("Choose an input", "Select an audio input device first.")
            return
        self._connect_async(device_id)

    def _connect_async(self, device_id: str):
        if self._connecting:
            return
        self._connecting = True
        self.connect_button.configure(state="disabled", text="Connecting...")
        self.status_label.configure(text="Opening input...", fg=COLORS["muted"])
        self.status_dot.configure(fg=COLORS["blue"])
        self._set_top_status("●  OPENING INPUT", COLORS["blue"])

        def worker():
            try:
                device = self.audio.connect(device_id, self.settings.sample_rate)
                self._connect_queue.put(("done", device))
            except Exception as exc:
                self._connect_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self._poll_connection()

    def _poll_connection(self):
        try:
            kind, value = self._connect_queue.get_nowait()
        except Empty:
            self.root.after(80, self._poll_connection)
            return
        self._connecting = False
        self.connect_button.configure(state="normal", text="Reconnect input")
        if kind == "done":
            device = value
            self._update_device_ui(device)
            self.settings.recent_device = device.id
            self.settings_store.save(self.settings)
            if "settings" in getattr(self, "pages", {}):
                self.pages["settings"].refresh()
        else:
            self.status_label.configure(text=str(value), fg=COLORS["red"], wraplength=190)
            self.status_dot.configure(fg=COLORS["red"])
            self.connect_button.configure(state="normal", text="Retry connection")
            if self.audio.connected_device is None and not messagebox.askyesno(
                "Input could not open",
                f"{value}\n\nUse the Demo Guitar input for now?",
            ):
                return
            else:
                self._connect_async("demo:0")

    def _update_device_ui(self, device: DeviceInfo):
        self.device_var.set(next((label for label, device_id in self._device_labels.items() if device_id == device.id), device.display_name))
        self.connect_button.configure(text="Reconnect input", state="normal")
        if device.is_demo:
            self.status_label.configure(text="Demo input connected - simulated", fg=COLORS["yellow"])
            self.status_dot.configure(fg=COLORS["yellow"])
            self._set_top_status("●  DEMO INPUT  ·  SIMULATED", COLORS["yellow"])
        else:
            self.status_label.configure(text=f"Connected - {device.host_api}", fg=COLORS["green"])
            self.status_dot.configure(fg=COLORS["green"])
            name = device.name if len(device.name) <= 34 else device.name[:33].rstrip() + "..."
            self._set_top_status(f"●  {name.upper()}", COLORS["green"])
        self.refresh_dashboard()
        if "bench" in getattr(self, "pages", {}):
            # Update the connection hint without disrupting an active test.
            bench = self.pages["bench"]
            bench.connection_hint.configure(text="Demo input" if device.is_demo else "Hardware input")

    def _refresh_connection_status(self):
        device = self.audio.connected_device
        if device:
            self._update_device_ui(device)
        else:
            self.status_label.configure(text="No input connected", fg=COLORS["faint"])
            self.status_dot.configure(fg=COLORS["faint"])
            self.connect_button.configure(text="Connect input", state="normal")
            self._set_top_status("●  NO INPUT", COLORS["faint"])

    def _set_top_status(self, text: str, color: str):
        if hasattr(self, "top_status"):
            self.top_status.configure(text=text, fg=color)

    # ---------- settings and utilities ----------

    def apply_settings(self, sample_rate: int, duration: float, takes: int = 1):
        if self.session.active:
            messagebox.showinfo("Test in progress", "Stop or finish the current run before changing audio settings.")
            return
        bench = self.pages.get("bench")
        if bench and bench._worker_active():
            messagebox.showinfo("Capture stopping", "Wait for the audio capture to stop before changing audio settings.")
            return
        self.settings.sample_rate = int(sample_rate)
        self.settings.capture_duration = float(duration)
        try:
            self.settings.capture_takes = max(1, min(5, int(takes)))
        except (TypeError, ValueError):
            self.settings.capture_takes = 1
        self.settings_store.save(self.settings)
        connected = self.audio.connected_device
        if connected:
            try:
                self.audio.connect(connected.id, sample_rate)
                self._update_device_ui(self.audio.connected_device)
                self.notify("Audio settings applied and input reopened.")
            except Exception as exc:
                messagebox.showerror("Could not apply settings", str(exc))
        else:
            self.notify("Audio settings saved.")
        if "settings" in self.pages:
            self.pages["settings"].refresh()

    def open_data_folder(self):
        path = self.settings_store.directory
        path.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Could not open folder", f"{path}\n\n{exc}")

    def notify(self, text: str):
        self.toast.configure(text=text)
        self.toast.place(relx=1.0, x=-18, y=64, anchor="ne")
        self.root.after(4200, self._hide_toast)

    def _hide_toast(self):
        self.toast.place_forget()

    def close(self):
        if self.session.active:
            if not messagebox.askyesno("Quit GuitarBench?", "A validation run is active. Quit anyway?"):
                return
        live = self.pages.get("live")
        if live is not None and hasattr(live, "stop"):
            live.stop()
        bench = self.pages.get("bench")
        if bench and not bench.stop_capture(wait=True):
            messagebox.showerror("Capture stopping", "The audio worker has not stopped yet. Please wait a moment and try quitting again.")
            return
        self.audio.disconnect()
        self.root.destroy()


def main() -> int:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"GuitarBench needs a graphical desktop session to run: {exc}", file=sys.stderr)
        return 1
    app = GuitarBenchApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
