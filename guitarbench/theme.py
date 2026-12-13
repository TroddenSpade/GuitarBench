"""Visual theme for the GuitarBench desktop application.

The palette and materials are drawn from an analog guitar workbench: dark
lacquered cabinets, warm mahogany, aged brass hardware, cream fretboard inlays
and service-manual paper.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont, ttk


COLORS = {
    # Room and cabinet
    "bg": "#15110d",
    "bg_soft": "#1b1611",
    "sidebar": "#100d0a",
    "panel": "#211a14",
    "panel_alt": "#2a2119",
    "panel_hover": "#35291f",
    "border": "#3f3124",
    "border_soft": "#32261d",
    # Text
    "text": "#f3e9d6",
    "muted": "#b8a78e",
    "faint": "#7d6c58",
    # Brass and finishes
    "accent": "#d9a64d",
    "accent_hover": "#eec477",
    "accent_text": "#241a0b",
    "brass_dim": "#8d6934",
    "copper": "#b56f47",
    "wood": "#352216",
    "wood_dark": "#241710",
    "wood_mid": "#452c1b",
    "wood_light": "#5c3b24",
    "grille": "#19130e",
    # Service paper
    "paper": "#efe4cf",
    "paper_alt": "#e5d7bd",
    "paper_line": "#cbb894",
    "ink": "#2b2117",
    "ink_muted": "#6d5a43",
    # Status
    "green": "#94c08d",
    "green_bg": "#26331f",
    "yellow": "#e6bf70",
    "yellow_bg": "#3a2f1a",
    "red": "#da7d6e",
    "red_bg": "#3a221d",
    "blue": "#92b6bf",
    "blue_bg": "#203036",
    # Scope
    "scope": "#141a13",
    "scope_grid": "#2b3828",
    "scope_line": "#e6d29a",
    "scope_glow": "#4c5130",
}

FONT = "Segoe UI"
DISPLAY = "Georgia"
MONO = "Consolas"


def _choose_font(root: tk.Misc, candidates: tuple[str, ...], fallback: str) -> str:
    try:
        available = {name.casefold(): name for name in tkfont.families(root)}
    except tk.TclError:
        return fallback
    for candidate in candidates:
        if candidate.casefold() in available:
            return available[candidate.casefold()]
    return fallback


def choose_fonts(root: tk.Misc) -> None:
    """Select readable faces for this platform."""
    global FONT, DISPLAY, MONO
    FONT = _choose_font(
        root,
        (
            "Inter", "Segoe UI", "SF Pro Text", "Helvetica Neue", "Noto Sans",
            "DejaVu Sans", "Liberation Sans", "Cantarell", "Ubuntu", "Arial",
        ),
        "TkDefaultFont",
    )
    DISPLAY = _choose_font(
        root,
        (
            "Playfair Display", "Bodoni 72", "Didot", "Georgia", "Noto Serif",
            "Source Serif 4", "DejaVu Serif", "Liberation Serif", "Palatino Linotype",
            "Book Antiqua", "Iowan Old Style", "Times New Roman",
        ),
        "TkDefaultFont",
    )
    MONO = _choose_font(
        root,
        (
            "Cascadia Mono", "SF Mono", "Consolas", "Menlo", "JetBrains Mono",
            "Noto Sans Mono", "DejaVu Sans Mono", "Liberation Mono", "Courier New",
        ),
        "TkFixedFont",
    )


def apply_theme(root: tk.Misc) -> ttk.Style:
    """Configure a consistent ttk theme and return the style object."""
    choose_fonts(root)
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    c = COLORS
    root.configure(bg=c["bg"])
    style.configure(".", background=c["bg"], foreground=c["text"], font=(FONT, 10))
    style.configure("TFrame", background=c["bg"])
    style.configure("Sidebar.TFrame", background=c["sidebar"])
    style.configure("Panel.TFrame", background=c["panel"])
    style.configure("Card.TFrame", background=c["panel_alt"])
    style.configure("Wood.TFrame", background=c["wood"])
    style.configure("Paper.TFrame", background=c["paper"])
    style.configure("Rule.TFrame", background=c["border"])
    style.configure("BrassRule.TFrame", background=c["accent"])

    style.configure("TLabel", background=c["bg"], foreground=c["text"])
    style.configure("Panel.TLabel", background=c["panel"], foreground=c["text"])
    style.configure("Card.TLabel", background=c["panel_alt"], foreground=c["text"])
    style.configure("Wood.TLabel", background=c["wood"], foreground=c["text"])
    style.configure("Muted.TLabel", background=c["bg"], foreground=c["muted"])
    style.configure("PanelMuted.TLabel", background=c["panel"], foreground=c["muted"])
    style.configure("CardMuted.TLabel", background=c["panel_alt"], foreground=c["muted"])
    style.configure("WoodMuted.TLabel", background=c["wood"], foreground=c["muted"])
    style.configure("Title.TLabel", background=c["bg"], foreground=c["text"], font=(DISPLAY, 26, "bold"))
    style.configure("Display.TLabel", background=c["bg"], foreground=c["text"], font=(DISPLAY, 32, "bold"))
    style.configure("PageSubtitle.TLabel", background=c["bg"], foreground=c["muted"], font=(FONT, 10))
    style.configure("Eyebrow.TLabel", background=c["bg"], foreground=c["accent"], font=(FONT, 8, "bold"))
    style.configure("PanelEyebrow.TLabel", background=c["panel"], foreground=c["accent"], font=(FONT, 8, "bold"))
    style.configure("Section.TLabel", background=c["bg"], foreground=c["text"], font=(FONT, 13, "bold"))
    style.configure("PanelTitle.TLabel", background=c["panel"], foreground=c["text"], font=(DISPLAY, 14, "bold"))
    style.configure("CardTitle.TLabel", background=c["panel_alt"], foreground=c["text"], font=(DISPLAY, 13, "bold"))
    style.configure("Mono.TLabel", background=c["panel"], foreground=c["muted"], font=(MONO, 9))
    style.configure("Paper.TLabel", background=c["paper"], foreground=c["ink"], font=(FONT, 10))

    style.configure(
        "TButton",
        background=c["panel_alt"],
        foreground=c["text"],
        bordercolor=c["border"],
        lightcolor=c["panel_alt"],
        darkcolor=c["panel_alt"],
        padding=(14, 8),
        relief="flat",
        font=(FONT, 10),
    )
    style.map(
        "TButton",
        background=[("active", c["panel_hover"]), ("pressed", c["border"]), ("disabled", c["panel"])],
        foreground=[("disabled", c["faint"])],
        bordercolor=[("active", c["brass_dim"])],
    )
    style.configure(
        "Accent.TButton",
        background=c["accent"],
        foreground=c["accent_text"],
        bordercolor=c["accent"],
        lightcolor=c["accent"],
        darkcolor=c["accent"],
        font=(FONT, 10, "bold"),
        padding=(15, 9),
    )
    style.map(
        "Accent.TButton",
        background=[("active", c["accent_hover"]), ("pressed", c["accent"]), ("disabled", c["border_soft"])],
        foreground=[("disabled", c["faint"])],
    )
    style.configure("Danger.TButton", foreground=c["red"])
    style.map("Danger.TButton", foreground=[("active", c["red"]), ("disabled", c["faint"])])
    style.configure("Link.TButton", background=c["sidebar"], borderwidth=0, padding=(0, 2), foreground=c["accent"], font=(FONT, 8))
    style.map("Link.TButton", background=[("active", c["sidebar"])], foreground=[("active", c["accent_hover"])])
    style.configure("PanelLink.TButton", background=c["panel"], borderwidth=0, padding=(0, 2), foreground=c["accent"], font=(FONT, 8))
    style.map("PanelLink.TButton", background=[("active", c["panel"])], foreground=[("active", c["accent_hover"])])

    # Paper-coloured fields make the bench feel like a service sheet.
    style.configure(
        "TEntry",
        fieldbackground=c["paper"],
        foreground=c["ink"],
        insertcolor=c["ink"],
        bordercolor=c["border"],
        lightcolor=c["paper_line"],
        darkcolor=c["border"],
        padding=7,
    )
    style.map(
        "TEntry",
        fieldbackground=[("disabled", c["paper_alt"]), ("readonly", c["paper_alt"])],
        foreground=[("disabled", c["ink_muted"]), ("readonly", c["ink_muted"])],
        bordercolor=[("focus", c["accent"])],
    )
    style.configure(
        "TCombobox",
        fieldbackground=c["paper"],
        background=c["paper"],
        foreground=c["ink"],
        arrowcolor=c["ink_muted"],
        bordercolor=c["border"],
        lightcolor=c["paper_line"],
        darkcolor=c["border"],
        padding=6,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", c["paper"]), ("disabled", c["paper_alt"])],
        foreground=[("readonly", c["ink"]), ("disabled", c["ink_muted"])],
        arrowcolor=[("disabled", c["faint"])],
        bordercolor=[("focus", c["accent"])],
        selectbackground=[("readonly", c["paper"])],
        selectforeground=[("readonly", c["ink"])],
    )
    style.configure(
        "TSpinbox",
        fieldbackground=c["paper"],
        foreground=c["ink"],
        background=c["paper"],
        arrowcolor=c["ink_muted"],
        bordercolor=c["border"],
        lightcolor=c["paper_line"],
        darkcolor=c["border"],
        insertcolor=c["ink"],
        padding=6,
    )
    style.map("TSpinbox", bordercolor=[("focus", c["accent"])])

    style.configure(
        "TCheckbutton",
        background=c["panel"],
        foreground=c["text"],
        indicatorcolor=c["paper"],
        indicatorbackground=c["paper"],
        padding=(2, 4),
    )
    style.map(
        "TCheckbutton",
        background=[("active", c["panel"])],
        indicatorcolor=[("selected", c["accent"]), ("active", c["paper_alt"])],
        indicatorbackground=[("selected", c["accent"]), ("active", c["paper_alt"])],
        foreground=[("disabled", c["faint"])],
    )
    style.configure("Card.TCheckbutton", background=c["panel_alt"])
    style.map("Card.TCheckbutton", background=[("active", c["panel_alt"])])

    style.configure(
        "Horizontal.TProgressbar",
        background=c["accent"],
        troughcolor=c["panel_alt"],
        bordercolor=c["panel_alt"],
        lightcolor=c["accent"],
        darkcolor=c["accent"],
    )
    style.configure("TNotebook", background=c["bg"], borderwidth=0)
    style.configure("TNotebook.Tab", background=c["panel"], foreground=c["muted"], padding=(14, 8))
    style.map("TNotebook.Tab", background=[("selected", c["panel_alt"])], foreground=[("selected", c["text"])])

    style.configure(
        "Treeview",
        background=c["panel"],
        fieldbackground=c["panel"],
        foreground=c["text"],
        bordercolor=c["border"],
        borderwidth=0,
        rowheight=33,
        font=(FONT, 10),
    )
    style.configure(
        "Treeview.Heading",
        background=c["panel_alt"],
        foreground=c["accent"],
        borderwidth=0,
        padding=(9, 8),
        font=(FONT, 8, "bold"),
        relief="flat",
    )
    style.map("Treeview", background=[("selected", c["panel_hover"])], foreground=[("selected", c["text"])])
    style.map("Treeview.Heading", background=[("active", c["panel_hover"])])
    style.configure(
        "Vertical.TScrollbar",
        background=c["panel_alt"],
        troughcolor=c["bg"],
        bordercolor=c["bg"],
        arrowcolor=c["muted"],
        lightcolor=c["panel_alt"],
        darkcolor=c["panel_alt"],
    )
    style.map("Vertical.TScrollbar", background=[("active", c["brass_dim"])])
    style.configure("TSeparator", background=c["border"])

    root.option_add("*TCombobox*Listbox.background", c["paper"])
    root.option_add("*TCombobox*Listbox.foreground", c["ink"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["accent"])
    root.option_add("*TCombobox*Listbox.selectForeground", c["accent_text"])
    root.option_add("*TCombobox*Listbox.font", (FONT, 10))
    return style


def status_colors(status: str) -> tuple[str, str]:
    """Return foreground/background colors for a validation status."""
    status = status.lower()
    if status == "pass":
        return COLORS["green"], COLORS["green_bg"]
    if status == "fail":
        return COLORS["red"], COLORS["red_bg"]
    if status in {"warn", "warning", "skipped"}:
        return COLORS["yellow"], COLORS["yellow_bg"]
    if status == "running":
        return COLORS["blue"], COLORS["blue_bg"]
    return COLORS["muted"], COLORS["panel_alt"]
