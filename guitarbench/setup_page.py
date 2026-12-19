"""Guitar layout and control configuration view."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import catalog
from .models import (
    COIL_SPLIT_MODES,
    VARICOIL_SCOPES,
    VARICOIL_ZERO_ENDS,
    GuitarConfig,
    PickupConfig,
    SelectorPosition,
)
from . import theme
from .theme import COLORS
from .widgets import Card, GuitarDiagram, PageHeader, ScrollFrame


class SetupPage(ttk.Frame):
    def __init__(self, master, controller):
        super().__init__(master, padding=(28, 24))
        self.controller = controller
        self._config = controller.current_config.validate()
        self._pickup_rows: list[dict] = []
        self._selector_rows: list[dict] = []
        self._kind_by_label = {catalog.pickup_display_label(kind): kind for kind in catalog.pickup_kinds()}
        self._split_by_label = {
            "None": "none",
            "Global switch": "global",
            "Per-pickup switches": "individual",
        }
        self._split_label_by_value = {value: key for key, value in self._split_by_label.items()}
        self._varicoil_scope_by_label = {
            "Shared knob (all targeted pickups)": "shared",
            "One knob per pickup": "per_pickup",
        }
        self._varicoil_scope_label_by_value = {value: key for key, value in self._varicoil_scope_by_label.items()}
        self._varicoil_zero_by_label = {
            "0 = full humbucker": "humbucker",
            "0 = split / single-like": "split",
        }
        self._varicoil_zero_label_by_value = {value: key for key, value in self._varicoil_zero_by_label.items()}
        self._body_by_label = {label: key for key, label in catalog.BODY_STYLES.items()}
        self._body_label_by_value = {key: label for key, label in catalog.BODY_STYLES.items()}

        PageHeader(
            self,
            "Guitar setup",
            "Describe the pickups and controls fitted to this instrument. Only enabled controls are tested.",
            kicker="Guitar setup  /  Instrument specification",
        ).pack(anchor="w", pady=(0, 16))
        self.scroll = ScrollFrame(self)
        self.scroll.pack(fill="both", expand=True)
        content = self.scroll.content

        identity = Card(content)
        identity.pack(fill="x", pady=(0, 12))
        identity.columnconfigure(0, weight=1)
        identity.columnconfigure(1, weight=0)
        left = ttk.Frame(identity, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 22))
        self.name_var = tk.StringVar(value=self._config.name)
        ttk.Label(left, text="Profile name", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Entry(left, textvariable=self.name_var).pack(fill="x", pady=(7, 14))
        saved_row = ttk.Frame(left, style="Panel.TFrame")
        saved_row.pack(fill="x", pady=(0, 13))
        self.saved_var = tk.StringVar()
        self.saved_combo = ttk.Combobox(saved_row, textvariable=self.saved_var, state="readonly", width=29)
        self.saved_combo.pack(side="left", fill="x", expand=True)
        ttk.Button(saved_row, text="Load", command=self.load_saved).pack(side="left", padx=(7, 0))
        ttk.Button(saved_row, text="Delete", style="Danger.TButton", command=self.delete_saved).pack(side="left", padx=(5, 0))

        layout_row = ttk.Frame(left, style="Panel.TFrame")
        layout_row.pack(fill="x")
        ttk.Label(layout_row, text="Pickups", style="Panel.TLabel").pack(side="left")
        self.count_var = tk.StringVar(value=str(len(self._config.pickups)))
        self.count_combo = ttk.Combobox(layout_row, textvariable=self.count_var, values=("1", "2", "3", "4"), state="readonly", width=4)
        self.count_combo.pack(side="left", padx=(7, 14))
        ttk.Label(layout_row, text="Selector positions", style="Panel.TLabel").pack(side="left")
        self.selector_var = tk.StringVar(value=str(self._config.selector_positions))
        self.selector_combo = ttk.Combobox(layout_row, textvariable=self.selector_var, values=("0", "1", "2", "3", "4", "5", "6"), state="readonly", width=4)
        self.selector_combo.pack(side="left", padx=(7, 8))
        ttk.Button(layout_row, text="Apply layout", command=self.apply_layout).pack(side="left")
        body_row = ttk.Frame(left, style="Panel.TFrame")
        body_row.pack(fill="x", pady=(9, 0))
        ttk.Label(body_row, text="Body style", style="Panel.TLabel").pack(side="left")
        self.body_var = tk.StringVar(value=self._body_label_by_value[self._config.body_style])
        self.body_combo = ttk.Combobox(
            body_row,
            textvariable=self.body_var,
            values=tuple(catalog.BODY_STYLES.values()),
            state="readonly",
            width=20,
        )
        self.body_combo.pack(side="left", padx=(7, 0))
        self.body_combo.bind("<<ComboboxSelected>>", self._body_style_changed)
        ttk.Label(left, text="Applying a new layout rebuilds the selector map. Pickup kinds and routing can then be edited below.", style="PanelMuted.TLabel", wraplength=520).pack(anchor="w", pady=(9, 0))

        diagram_card = ttk.Frame(identity, style="Panel.TFrame", width=355)
        diagram_card.grid(row=0, column=1, sticky="nsew")
        ttk.Label(diagram_card, text="LAYOUT PREVIEW", style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold")).pack(anchor="w")
        self.diagram = GuitarDiagram(diagram_card, height=175)
        self.diagram.pack(fill="both", expand=True, pady=(6, 0))

        pickup_card = Card(content)
        pickup_card.pack(fill="x", pady=(0, 12))
        header_row = ttk.Frame(pickup_card, style="Panel.TFrame")
        header_row.pack(fill="x", pady=(0, 5))
        ttk.Label(header_row, text="Pickups", style="PanelTitle.TLabel").pack(side="left")
        ttk.Label(header_row, text="DC resistance is optional reference data", style="PanelMuted.TLabel").pack(side="right")
        self.pickup_container = ttk.Frame(pickup_card, style="Panel.TFrame")
        self.pickup_container.pack(fill="x", pady=(7, 0))

        controls = Card(content)
        controls.pack(fill="x", pady=(0, 12))
        ttk.Label(controls, text="Controls fitted", style="PanelTitle.TLabel").pack(anchor="w", pady=(0, 9))
        columns = ttk.Frame(controls, style="Panel.TFrame")
        columns.pack(fill="x")
        volume_col = ttk.Frame(columns, style="Panel.TFrame")
        volume_col.grid(row=0, column=0, sticky="nw", padx=(0, 45))
        tone_col = ttk.Frame(columns, style="Panel.TFrame")
        tone_col.grid(row=0, column=1, sticky="nw", padx=(0, 45))
        switch_col = ttk.Frame(columns, style="Panel.TFrame")
        switch_col.grid(row=0, column=2, sticky="nw")
        self.master_volume_var = tk.BooleanVar()
        self.individual_volumes_var = tk.BooleanVar()
        self.master_tone_var = tk.BooleanVar()
        self.individual_tones_var = tk.BooleanVar()
        self.varicoil_switch_var = tk.BooleanVar()
        self.varicoil_knob_var = tk.BooleanVar()
        self.phase_var = tk.BooleanVar()
        self.series_var = tk.BooleanVar()
        for title, column, items in (
            (
                "VOLUME",
                volume_col,
                (("Master volume", self.master_volume_var), ("Volume per pickup", self.individual_volumes_var)),
            ),
            (
                "TONE",
                tone_col,
                (("Master tone", self.master_tone_var), ("Tone per pickup", self.individual_tones_var)),
            ),
        ):
            ttk.Label(column, text=title, style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold")).pack(anchor="w", pady=(0, 5))
            for label, variable in items:
                ttk.Checkbutton(column, text=label, variable=variable, style="TCheckbutton").pack(anchor="w", pady=1)
        ttk.Label(switch_col, text="SWITCHES & SPECIAL WIRING", style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold")).pack(anchor="w", pady=(0, 5))
        for label, variable in (
            ("VariCoil switch", self.varicoil_switch_var),
            ("VariCoil knob", self.varicoil_knob_var),
            ("Phase switch (2+ pickups)", self.phase_var),
            ("Series / parallel switch", self.series_var),
        ):
            ttk.Checkbutton(switch_col, text=label, variable=variable, style="TCheckbutton").pack(anchor="w", pady=1)
        split_row = ttk.Frame(controls, style="Panel.TFrame")
        split_row.pack(fill="x", pady=(12, 0))
        ttk.Label(split_row, text="Coil split", style="Panel.TLabel").pack(side="left")
        self.split_var = tk.StringVar(value=self._split_label_by_value.get(self._config.coil_split, "None"))
        ttk.Combobox(split_row, textvariable=self.split_var, state="readonly", values=tuple(self._split_by_label), width=23).pack(side="left", padx=(9, 0))
        ttk.Label(split_row, text="Only dual-coil pickups receive a split test.", style="PanelMuted.TLabel").pack(side="left", padx=(15, 0))

        varicoil_row = ttk.Frame(controls, style="Panel.TFrame")
        varicoil_row.pack(fill="x", pady=(9, 0))
        ttk.Label(varicoil_row, text="VariCoil scope", style="Panel.TLabel").pack(side="left")
        self.varicoil_scope_var = tk.StringVar(
            value=self._varicoil_scope_label_by_value.get(self._config.varicoil_scope, "Shared knob (all targeted pickups)")
        )
        ttk.Combobox(
            varicoil_row,
            textvariable=self.varicoil_scope_var,
            state="readonly",
            values=tuple(self._varicoil_scope_by_label),
            width=29,
        ).pack(side="left", padx=(9, 14))
        ttk.Label(varicoil_row, text="Zero end", style="Panel.TLabel").pack(side="left")
        self.varicoil_zero_var = tk.StringVar(
            value=self._varicoil_zero_label_by_value.get(self._config.varicoil_zero, "0 = full humbucker")
        )
        ttk.Combobox(
            varicoil_row,
            textvariable=self.varicoil_zero_var,
            state="readonly",
            values=tuple(self._varicoil_zero_by_label),
            width=21,
        ).pack(side="left", padx=(9, 14))
        ttk.Label(varicoil_row, text="Sweep points", style="Panel.TLabel").pack(side="left")
        self.varicoil_steps_var = tk.StringVar(value=str(self._config.varicoil_steps))
        ttk.Combobox(
            varicoil_row,
            textvariable=self.varicoil_steps_var,
            state="readonly",
            values=tuple(str(value) for value in range(3, 12)),
            width=4,
        ).pack(side="left", padx=(9, 0))
        ttk.Label(
            controls,
            text=(
                "The VariCoil sweep runs on every splittable pickup unless the profile lists explicit "
                "varicoil_targets. Six points catch mid-span dead spots; three is enough for a quick check."
            ),
            style="PanelMuted.TLabel",
            wraplength=720,
        ).pack(anchor="w", pady=(7, 0))

        selector_card = Card(content)
        selector_card.pack(fill="x", pady=(0, 12))
        selector_header = ttk.Frame(selector_card, style="Panel.TFrame")
        selector_header.pack(fill="x")
        ttk.Label(selector_header, text="Selector positions", style="PanelTitle.TLabel").pack(side="left")
        ttk.Button(selector_header, text="Rebuild from layout", command=self.rebuild_selector_map).pack(side="right")
        self.selector_note = ttk.Label(selector_card, text="Select which pickups are active at each throw. Labels are shown in the guided test.", style="PanelMuted.TLabel")
        self.selector_note.pack(anchor="w", pady=(4, 9))
        self.selector_container = ttk.Frame(selector_card, style="Panel.TFrame")
        self.selector_container.pack(fill="x")

        notes_card = Card(content)
        notes_card.pack(fill="x", pady=(0, 14))
        ttk.Label(notes_card, text="Bench notes", style="PanelTitle.TLabel").pack(anchor="w")
        self.notes_text = tk.Text(notes_card, height=3, bg=COLORS["paper"], fg=COLORS["ink"], insertbackground=COLORS["ink"], relief="flat", padx=10, pady=8, wrap="word", font=(theme.FONT, 10), highlightthickness=1, highlightbackground=COLORS["paper_line"], highlightcolor=COLORS["accent"])
        self.notes_text.pack(fill="x", pady=(7, 0))

        actions = ttk.Frame(content)
        actions.pack(fill="x", pady=(0, 24))
        ttk.Button(actions, text="Save profile", style="Accent.TButton", command=self.save_profile).pack(side="left")
        ttk.Button(actions, text="Import JSON...", command=self.import_profile).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="Export JSON...", command=self.export_profile).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="Continue to test bench  ->", command=self.continue_to_bench).pack(side="right")
        self.message_label = ttk.Label(content, text="", style="Muted.TLabel")
        self.message_label.pack(anchor="w", pady=(0, 22))

        self.set_config(self._config, update_controller=False)

    def _current_ids(self) -> list[str]:
        return [pickup.position for pickup in self._draft_pickups()]

    def _draft_pickups(self) -> list[PickupConfig]:
        ids = catalog.pickup_positions(len(self._pickup_rows))
        pickups = []
        for position, row in zip(ids, self._pickup_rows):
            kind = self._kind_by_label.get(row["kind_var"].get(), "humbucker")
            raw_dc = row["dc_var"].get().strip()
            raw_split = row["dc_split_var"].get().strip()
            try:
                resistance = float(raw_dc.replace(",", ".")) if raw_dc else None
            except ValueError:
                resistance = None
            try:
                split_resistance = float(raw_split.replace(",", ".")) if raw_split else None
            except ValueError:
                split_resistance = None
            pickups.append(
                PickupConfig(
                    id=position,
                    position=position,
                    kind=kind,
                    dc_resistance=resistance,
                    dc_resistance_split=split_resistance,
                )
            )
        return pickups

    def set_config(self, config: GuitarConfig, update_controller: bool = True):
        self._config = config.validate()
        self.name_var.set(self._config.name)
        self.body_var.set(self._body_label_by_value.get(self._config.body_style, "Les Paul"))
        self.count_var.set(str(len(self._config.pickups)))
        self.selector_var.set(str(self._config.selector_positions))
        self.master_volume_var.set(self._config.master_volume)
        self.individual_volumes_var.set(self._config.individual_volumes)
        self.master_tone_var.set(self._config.master_tone)
        self.individual_tones_var.set(self._config.individual_tones)
        self.split_var.set(self._split_label_by_value.get(self._config.coil_split, "None"))
        self.varicoil_switch_var.set(self._config.varicoil_switch)
        self.varicoil_knob_var.set(self._config.varicoil_knob)
        self.varicoil_scope_var.set(
            self._varicoil_scope_label_by_value.get(self._config.varicoil_scope, "Shared knob (all targeted pickups)")
        )
        self.varicoil_zero_var.set(
            self._varicoil_zero_label_by_value.get(self._config.varicoil_zero, "0 = full humbucker")
        )
        self.varicoil_steps_var.set(str(self._config.varicoil_steps))
        self.phase_var.set(self._config.phase_switch)
        self.series_var.set(self._config.series_parallel_switch)
        self._build_pickup_rows(self._config.pickups)
        self._build_selector_rows(self._config.selector_map, self._config.pickups)
        self.diagram.set_pickups(
            [pickup.kind for pickup in self._config.pickups],
            self._body_by_label.get(self.body_var.get(), "les_paul"),
        )
        self.notes_text.delete("1.0", "end")
        self.notes_text.insert("1.0", self._config.notes)
        self.refresh_saved()
        try:
            if self.name_var.get() in self.controller.profile_store.names():
                self.saved_var.set(self.name_var.get())
        except ValueError:
            pass
        if update_controller:
            self.controller.set_config(self._config)

    def _body_style_changed(self, _event=None):
        self.diagram.set_pickups(
            [pickup.kind for pickup in self._draft_pickups()],
            self._body_by_label.get(self.body_var.get(), "les_paul"),
        )

    def _build_pickup_rows(self, pickups: list[PickupConfig]):
        for row in self._pickup_rows:
            row["frame"].destroy()
        self._pickup_rows = []
        for index, pickup in enumerate(pickups):
            frame = ttk.Frame(self.pickup_container, style="Panel.TFrame")
            frame.pack(fill="x", pady=(0, 8))
            frame.columnconfigure(1, weight=1)
            ttk.Label(frame, text=f"{index + 1}\n{pickup.label}", style="Panel.TLabel", width=16, justify="left").grid(row=0, column=0, sticky="w", padx=(0, 12))
            kind_var = tk.StringVar(value=catalog.pickup_display_label(pickup.kind))
            kind_combo = ttk.Combobox(frame, textvariable=kind_var, values=list(self._kind_by_label), state="readonly", width=28)
            kind_combo.grid(row=0, column=1, sticky="w", padx=(0, 12))
            ttk.Label(frame, text="DC resistance (kohm)", style="PanelMuted.TLabel").grid(row=0, column=2, padx=(4, 5))
            dc_var = tk.StringVar(value=f"{pickup.dc_resistance:g}" if pickup.dc_resistance else "")
            ttk.Entry(frame, textvariable=dc_var, width=8).grid(row=0, column=3, sticky="w")
            ttk.Label(frame, text="split", style="PanelMuted.TLabel").grid(row=0, column=4, padx=(7, 4))
            dc_split_var = tk.StringVar(
                value=f"{pickup.dc_resistance_split:g}" if pickup.dc_resistance_split else ""
            )
            ttk.Entry(frame, textvariable=dc_split_var, width=8).grid(row=0, column=5, sticky="w")
            property_label = ttk.Label(frame, text="", style="PanelMuted.TLabel", width=19)
            property_label.grid(row=0, column=6, sticky="w", padx=(10, 0))
            self._pickup_rows.append(
                {
                    "frame": frame,
                    "kind_var": kind_var,
                    "dc_var": dc_var,
                    "dc_split_var": dc_split_var,
                    "property": property_label,
                }
            )

            def update_kind(_event=None, var=kind_var, label=property_label):
                kind = self._kind_by_label.get(var.get(), "other")
                props = catalog.pickup_properties(kind)
                coil = "Dual coil - splittable" if props.get("coil_splittable") else "Single element"
                label.configure(text=coil)
                self.diagram.set_pickups(
                    [self._kind_by_label.get(row["kind_var"].get(), "other") for row in self._pickup_rows],
                    self._body_by_label.get(self.body_var.get(), "les_paul"),
                )

            kind_combo.bind("<<ComboboxSelected>>", update_kind)
            update_kind()

    def _build_selector_rows(self, selector_map: list[SelectorPosition], pickups: list[PickupConfig]):
        for row in self._selector_rows:
            row["frame"].destroy()
        self._selector_rows = []
        count = int(self.selector_var.get() or 0)
        if count == 0:
            self.selector_note.configure(text="No selector configured. Pickups are expected to be permanently active; no selector routing test will run.")
            return
        self.selector_note.configure(text="Select which pickups are active at each throw. An empty row represents a silent/off position.")
        for index in range(count):
            item = selector_map[index] if index < len(selector_map) else SelectorPosition(f"Position {index + 1}", [])
            frame = ttk.Frame(self.selector_container, style="Panel.TFrame")
            frame.pack(fill="x", pady=(0, 7))
            ttk.Label(frame, text=f"{index + 1:02}", style="PanelMuted.TLabel", font=(theme.FONT, 9, "bold"), width=3).pack(side="left")
            label_var = tk.StringVar(value=item.label)
            ttk.Entry(frame, textvariable=label_var, width=25).pack(side="left", padx=(5, 14))
            checks: dict[str, tk.BooleanVar] = {}
            for pickup in pickups:
                var = tk.BooleanVar(value=pickup.id in item.active_pickups)
                checks[pickup.id] = var
                ttk.Checkbutton(frame, text=pickup.label, variable=var, style="TCheckbutton").pack(side="left", padx=(0, 10))
            self._selector_rows.append({"frame": frame, "label_var": label_var, "checks": checks})

    def collect_config(self, notify: bool = False) -> GuitarConfig:
        pickups = self._draft_pickups()
        selector_positions = int(self.selector_var.get() or 0)
        selectors: list[SelectorPosition] = []
        for index in range(selector_positions):
            if index < len(self._selector_rows):
                row = self._selector_rows[index]
                active = [pickup.id for pickup in pickups if row["checks"].get(pickup.id) and row["checks"][pickup.id].get()]
                selectors.append(SelectorPosition(row["label_var"].get().strip() or f"Position {index + 1}", active))
            else:
                generated = catalog.generate_selector_map(pickups, selector_positions)
                selectors.append(generated[index])
        config = GuitarConfig(
            name=self.name_var.get().strip() or "Untitled Guitar",
            body_style=self._body_by_label.get(self.body_var.get(), "les_paul"),
            pickups=pickups,
            selector_positions=selector_positions,
            selector_map=selectors,
            master_volume=self.master_volume_var.get(),
            individual_volumes=self.individual_volumes_var.get(),
            master_tone=self.master_tone_var.get(),
            individual_tones=self.individual_tones_var.get(),
            coil_split=self._split_by_label.get(self.split_var.get(), "none"),
            varicoil_switch=self.varicoil_switch_var.get(),
            varicoil_knob=self.varicoil_knob_var.get(),
            varicoil_scope=self._varicoil_scope_by_label.get(self.varicoil_scope_var.get(), "shared"),
            varicoil_targets=list(self._config.varicoil_targets),
            varicoil_zero=self._varicoil_zero_by_label.get(self.varicoil_zero_var.get(), "humbucker"),
            varicoil_steps=int(self.varicoil_steps_var.get() or 6),
            phase_switch=self.phase_var.get(),
            series_parallel_switch=self.series_var.get(),
            notes=self.notes_text.get("1.0", "end").strip(),
        ).validate()
        self._config = config
        self.diagram.set_pickups(
            [pickup.kind for pickup in config.pickups],
            self._body_by_label.get(self.body_var.get(), "les_paul"),
        )
        if notify:
            self.controller.set_config(config)
        return config

    def apply_layout(self):
        count = int(self.count_var.get() or len(self._pickup_rows))
        selected_positions = int(self.selector_var.get() or 0)
        current = self.collect_config()
        current.selector_positions = selected_positions
        current.replace_pickup_count(count)
        current.selector_map = catalog.generate_selector_map(current.pickups, selected_positions)
        self.set_config(current)
        self._show_message("Layout applied. Review the generated selector map below.", "ok")

    def rebuild_selector_map(self):
        current = self.collect_config()
        current.selector_positions = int(self.selector_var.get() or 0)
        current.selector_map = catalog.generate_selector_map(current.pickups, current.selector_positions)
        self.set_config(current)
        self._show_message("Selector map rebuilt with sensible defaults. Adjust any throw that differs.", "ok")

    def refresh_saved(self):
        try:
            names = self.controller.profile_store.names()
        except ValueError as exc:
            self.saved_combo.configure(values=())
            self._show_message(str(exc), "error")
            return
        self.saved_combo.configure(values=names)

    def load_saved(self):
        name = self.saved_var.get().strip()
        if not name:
            return
        try:
            config = self.controller.profile_store.get(name)
        except KeyError:
            self._show_message("That saved profile no longer exists.", "error")
            self.refresh_saved()
            return
        except ValueError as exc:
            messagebox.showerror("Could not load profile", str(exc))
            return
        self.set_config(config)
        self._show_message(f"Loaded '{config.name}'.", "ok")

    def delete_saved(self):
        name = self.saved_var.get().strip()
        if not name:
            return
        if not messagebox.askyesno("Delete profile", f"Delete the saved profile '{name}'? This cannot be undone."):
            return
        try:
            deleted = self.controller.profile_store.delete(name)
        except ValueError as exc:
            messagebox.showerror("Could not delete profile", str(exc))
            return
        if deleted:
            self.refresh_saved()
            self.saved_var.set("")
            self._show_message("Profile deleted.", "ok")

    def save_profile(self):
        config = self.collect_config()
        try:
            self.controller.save_profile(config)
        except Exception as exc:
            messagebox.showerror("Could not save profile", str(exc))
            return
        self.refresh_saved()
        self.saved_var.set(config.name)
        self._show_message(f"Saved '{config.name}' on this computer.", "ok")

    def import_profile(self):
        path = filedialog.askopenfilename(title="Import guitar profile", filetypes=[("GuitarBench profile", "*.json"), ("All files", "*")])
        if not path:
            return
        try:
            config = self.controller.profile_store.import_file(path)
        except Exception as exc:
            messagebox.showerror("Could not import profile", str(exc))
            return
        self.set_config(config)
        self._show_message(f"Imported '{config.name}'. Save it to keep it in your library.", "ok")

    def export_profile(self):
        config = self.collect_config()
        path = filedialog.asksaveasfilename(
            title="Export guitar profile",
            defaultextension=".json",
            initialfile=f"{config.name}.json",
            filetypes=[("GuitarBench profile", "*.json")],
        )
        if not path:
            return
        try:
            self.controller.profile_store.export_file(path, config)
        except Exception as exc:
            messagebox.showerror("Could not export profile", str(exc))
            return
        self._show_message(f"Exported to {path}", "ok")

    def continue_to_bench(self):
        config = self.collect_config()
        try:
            self.controller.save_profile(config)
            self.controller.start_bench_with_config(config)
        except Exception as exc:
            messagebox.showerror("Could not prepare test bench", str(exc))
            return
        self.refresh_saved()

    def _show_message(self, text: str, kind: str = "ok"):
        color = COLORS["green"] if kind == "ok" else COLORS["red"]
        self.message_label.configure(text=text, foreground=color)
        self.after(6000, lambda: self.message_label.configure(text=""))
