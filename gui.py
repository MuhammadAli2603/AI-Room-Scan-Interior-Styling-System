#!/usr/bin/env python3
"""
AI Room Interior Styler — Modern GUI

4-step wizard with a persistent header step-indicator:
  1. Select Photos   2. Choose Style   3. Generating   4. Results

Run from the project root:
    python gui.py
"""

import logging
import os
import queue
import shutil
import sys
import tempfile
import threading
import types
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from dotenv import load_dotenv
from PIL import Image, ImageTk

# ── Project imports ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.config.settings import Config
from src.main import _save_intermediate, build_pipeline
from src.utils.logger import setup_logger

# ── Window ────────────────────────────────────────────────────────────────────
WIN_W, WIN_H = 960, 700
HDR_H        = 64          # persistent header height
SEP_H        = 1           # separator line height
BODY_H       = WIN_H - HDR_H - SEP_H

# ── Colour system ─────────────────────────────────────────────────────────────
BG       = "#0c0c14"   # window / page background
SURFACE  = "#111120"   # header & elevated panels
CARD     = "#18182a"   # card background
CARD_H   = "#1e1e34"   # card hover / selected
BORDER   = "#28284a"   # subtle dividers
ACCENT   = "#7c5cfc"   # primary purple
ACCENT_H = "#9b7dff"   # purple on hover
SUCCESS  = "#0fd9a0"   # teal / completed
WARN     = "#f59e0b"   # amber
FG       = "#efefff"   # primary text
FG2      = "#8080a8"   # secondary text
FG3      = "#40405a"   # disabled / hint

# ── Typography ────────────────────────────────────────────────────────────────
FF   = "Segoe UI"
F_H1 = (FF, 21, "bold")
F_H2 = (FF, 14, "bold")
F_H3 = (FF, 11, "bold")
F_BD = (FF, 10)
F_BB = (FF, 10, "bold")
F_SM = (FF, 8)
F_SB = (FF, 8, "bold")

# ── Data ──────────────────────────────────────────────────────────────────────
WIZARD_STEPS = ["Photos", "Style", "Generate", "Results"]

PIPELINE_STEPS = [
    "Input Processing", "Depth Estimation",
    "Object Detection", "Segmentation",
    "Scene Understanding", "Prompt Generation",
    "Image Generation", "Video Generation",
]

# (key, display-name, tagline, swatch-colours)
STYLES = [
    ("modern",  "Modern",
     "Clean lines · neutral palette",
     ["#d4d4d4", "#8c8c8c", "#383838", "#141414"]),
    ("minimal", "Minimal",
     "Japandi · warm whites · zen",
     ["#f0e8d8", "#c8ad90", "#806050", "#301a0a"]),
    ("luxury",  "Luxury",
     "Marble · gold accents · velvet",
     ["#c8a030", "#e8cc70", "#1c0e00", "#080400"]),
]


# ── Utility ───────────────────────────────────────────────────────────────────

def _bind_tree(widget: tk.Widget, event: str, fn) -> None:
    """Bind event to widget and every descendant (for clickable composite cards)."""
    widget.bind(event, fn)
    for child in widget.winfo_children():
        _bind_tree(child, event, fn)


class _LogQueueHandler(logging.Handler):
    def __init__(self, q: queue.Queue) -> None:
        super().__init__()
        self.q = q

    def emit(self, record: logging.LogRecord) -> None:
        self.q.put(record.getMessage())


class _HoverBtn(tk.Button):
    """Flat button with background-swap hover effect."""

    def __init__(self, parent, text: str, cmd, primary=False,
                 disabled_init=False, **kw):
        self._bg_n = ACCENT if primary else CARD
        self._bg_h = ACCENT_H if primary else CARD_H
        super().__init__(
            parent, text=text, command=cmd,
            bg=self._bg_n, fg=FG,
            activebackground=self._bg_h, activeforeground=FG,
            relief="flat", bd=0, font=F_BB,
            padx=24, pady=10, cursor="hand2",
            state="disabled" if disabled_init else "normal",
            **kw,
        )
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_enter(self, _):
        if str(self["state"]) != "disabled":
            self.config(bg=self._bg_h)

    def _on_leave(self, _):
        self.config(bg=self._bg_n)

    def enable(self):
        self.config(state="normal", cursor="hand2", bg=self._bg_n)

    def disable(self):
        self.config(state="disabled", cursor="arrow")


# ── Application ───────────────────────────────────────────────────────────────

class App(tk.Tk):
    """
    4-page wizard.  Persistent header holds the step-progress indicator.
    The body area is cleared and rebuilt for each page.
    """

    def __init__(self) -> None:
        super().__init__()
        self.title("AI Room Interior Styler")
        self.geometry(f"{WIN_W}x{WIN_H}")
        self.resizable(False, False)
        self.configure(bg=BG)

        # ── State ────────────────────────────────────────────────────────
        self.images:       list[str] = []
        self.result_paths: list[str] = []
        self.session_dir:  str = ""
        self.mode   = tk.StringVar(value="generic")
        self.style  = tk.StringVar(value="modern")
        self.prompt = tk.StringVar()
        self._log_q: queue.Queue = queue.Queue()
        self._refs:  list = []          # ImageTk GC guard

        # ── ttk theming ───────────────────────────────────────────────────
        s = ttk.Style(self)
        s.theme_use("default")
        # Register our custom layout by copying the directional base layout.
        # tkinter resolves "Slim.TProgressbar" on a horizontal bar as
        # "Horizontal.Slim.TProgressbar", so that's the name to register.
        s.layout("Horizontal.Slim.TProgressbar",
                 s.layout("Horizontal.TProgressbar"))
        s.configure("Slim.TProgressbar",
                    background=ACCENT, troughcolor=BORDER,
                    borderwidth=0, thickness=3)
        s.configure("Horizontal.TScrollbar",
                    background=CARD_H, troughcolor=BG,
                    arrowcolor=FG2, borderwidth=0, relief="flat")

        # ── Persistent header ────────────────────────────────────────────
        self._hdr = tk.Frame(self, bg=SURFACE, height=HDR_H)
        self._hdr.pack(fill="x")
        self._hdr.pack_propagate(False)
        self._build_header()

        # 1 px separator
        tk.Frame(self, bg=BORDER, height=SEP_H).pack(fill="x")

        # Body (swapped per page)
        self._body = tk.Frame(self, bg=BG, height=BODY_H)
        self._body.pack(fill="both", expand=True)
        self._body.pack_propagate(False)

        self._goto_select()

    # ── Header & step indicator ───────────────────────────────────────────────

    def _build_header(self) -> None:
        # Logo
        tk.Label(self._hdr, text="◈  AI Room Styler",
                 font=(FF, 12, "bold"), bg=SURFACE, fg=FG
                 ).place(relx=0.0, rely=0.5, anchor="w", x=26)

        # Step dots canvas
        self._step_cvs = tk.Canvas(self._hdr, bg=SURFACE,
                                   width=360, height=HDR_H,
                                   highlightthickness=0)
        self._step_cvs.place(relx=1.0, rely=0.5, anchor="e", x=-26)

    def _set_step(self, active: int) -> None:
        c   = self._step_cvs
        w   = 360
        c.delete("all")
        n   = len(WIZARD_STEPS)
        r   = 11
        cy  = HDR_H // 2 - 8
        xs  = [int(w * (i + 0.5) / n) for i in range(n)]

        # Connector lines
        for i in range(n - 1):
            done = (i + 2) <= active
            c.create_line(xs[i] + r + 2, cy, xs[i + 1] - r - 2, cy,
                          fill=SUCCESS if done else BORDER, width=2)

        # Dots + labels
        for i, lbl in enumerate(WIZARD_STEPS):
            x, step = xs[i], i + 1
            if step < active:       # completed
                c.create_oval(x-r, cy-r, x+r, cy+r, fill=SUCCESS, outline="")
                c.create_text(x, cy, text="✓", fill=BG, font=(FF, 7, "bold"))
                c.create_text(x, cy + r + 10, text=lbl,
                              fill=SUCCESS, font=F_SB)
            elif step == active:    # current
                c.create_oval(x-r-2, cy-r-2, x+r+2, cy+r+2,
                              fill=CARD, outline=ACCENT, width=2)
                c.create_oval(x-r, cy-r, x+r, cy+r,
                              fill=ACCENT, outline="")
                c.create_text(x, cy, text=str(step),
                              fill="white", font=(FF, 8, "bold"))
                c.create_text(x, cy + r + 12, text=lbl,
                              fill=ACCENT, font=F_SB)
            else:                   # future
                c.create_oval(x-r, cy-r, x+r, cy+r,
                              fill=SURFACE, outline=BORDER, width=2)
                c.create_text(x, cy, text=str(step), fill=FG3, font=F_SM)
                c.create_text(x, cy + r + 10, text=lbl, fill=FG3, font=F_SM)

    # ── Body management ───────────────────────────────────────────────────────

    def _clear_body(self) -> None:
        for w in self._body.winfo_children():
            w.destroy()

    # =========================================================================
    # PAGE 1 — Photo Selection
    # =========================================================================

    def _goto_select(self) -> None:
        self.images.clear()
        self.result_paths.clear()
        self._refs.clear()
        self._clear_body()
        self._set_step(1)

        b = self._body

        # ── Page title ────────────────────────────────────────────────────
        tk.Label(b, text="Select Your Room Photos",
                 font=F_H1, bg=BG, fg=FG).pack(pady=(38, 4))
        tk.Label(b, text="Pick 1–6 photos of any room — bedroom, living room, kitchen, and more.",
                 font=F_BD, bg=BG, fg=FG2).pack()

        # ── Upload card ────────────────────────────────────────────────────
        upload_card = tk.Frame(b, bg=CARD,
                               highlightbackground=BORDER,
                               highlightthickness=1,
                               cursor="hand2")
        upload_card.pack(padx=90, pady=22, fill="x", ipady=4)

        inner = tk.Frame(upload_card, bg=CARD)
        inner.pack(pady=24)

        # Arrow icon
        arrow_lbl = tk.Label(inner, text="↑", font=(FF, 30, "bold"),
                             bg=CARD, fg=ACCENT)
        arrow_lbl.pack()

        tk.Label(inner, text="Click to browse photos",
                 font=F_H3, bg=CARD, fg=FG).pack(pady=(4, 2))
        tk.Label(inner, text="JPEG or PNG  ·  1–6 images  ·  up to 10 MB each",
                 font=F_SM, bg=CARD, fg=FG3).pack()

        # Hover glow on upload card
        def _card_enter(_):
            upload_card.config(highlightbackground=ACCENT)
            arrow_lbl.config(fg=ACCENT_H)

        def _card_leave(_):
            upload_card.config(highlightbackground=BORDER)
            arrow_lbl.config(fg=ACCENT)

        _bind_tree(upload_card, "<Button-1>", lambda e: self._browse())
        upload_card.bind("<Enter>", _card_enter)
        upload_card.bind("<Leave>", _card_leave)
        for child in upload_card.winfo_children():
            child.bind("<Enter>", _card_enter)
            child.bind("<Leave>", _card_leave)
            for gc in child.winfo_children():
                gc.bind("<Enter>", _card_enter)
                gc.bind("<Leave>", _card_leave)

        # ── Thumbnail strip ────────────────────────────────────────────────
        self._strip = tk.Frame(b, bg=BG)
        self._strip.pack(pady=4)

        self._count_var = tk.StringVar(value="No images selected")
        self._count_lbl = tk.Label(b, textvariable=self._count_var,
                                   font=F_BD, bg=BG, fg=FG3)
        self._count_lbl.pack()

        # ── Next button ────────────────────────────────────────────────────
        tk.Frame(b, bg=BG, height=10).pack()
        self._btn_next = _HoverBtn(b, "Next: Choose Style  →",
                                   self._goto_style, primary=True,
                                   disabled_init=True)
        self._btn_next.pack()

    def _browse(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select room images (1–6)",
            filetypes=[("Images", "*.jpg *.jpeg *.png"),
                       ("JPEG", "*.jpg *.jpeg"), ("PNG", "*.png")],
        )
        if not paths:
            return
        if len(paths) > 6:
            messagebox.showwarning("Too many images",
                                   "Only the first 6 images will be used.")
            paths = paths[:6]
        self.images = list(paths)
        self._refresh_strip()

    def _refresh_strip(self) -> None:
        for w in self._strip.winfo_children():
            w.destroy()
        new_refs: list = []

        for path in self.images:
            try:
                img = Image.open(path).convert("RGB")
                img.thumbnail((100, 76), Image.LANCZOS)

                # Accent-coloured border via paste
                framed = Image.new("RGB",
                                   (img.width + 4, img.height + 4), ACCENT)
                framed.paste(img, (2, 2))
                ph = ImageTk.PhotoImage(framed)
                new_refs.append(ph)

                col = tk.Frame(self._strip, bg=BG)
                col.pack(side="left", padx=5)
                tk.Label(col, image=ph, bg=BG).pack()
                tk.Label(col, text=Path(path).stem[:13],
                         font=F_SM, bg=BG, fg=FG3).pack()
            except Exception:
                pass

        self._refs = new_refs
        n = len(self.images)

        if n:
            self._count_var.set(f"✓  {n} photo{'s' if n > 1 else ''} selected")
            self._count_lbl.config(fg=SUCCESS)
            self._btn_next.enable()
        else:
            self._count_var.set("No images selected")
            self._count_lbl.config(fg=FG3)
            self._btn_next.disable()

    # =========================================================================
    # PAGE 2 — Style Selection
    # =========================================================================

    def _goto_style(self) -> None:
        self._clear_body()
        self._set_step(2)

        b = self._body

        tk.Label(b, text="Choose Your Style",
                 font=F_H1, bg=BG, fg=FG).pack(pady=(32, 4))
        tk.Label(b, text="Pick a transformation mode for your room.",
                 font=F_BD, bg=BG, fg=FG2).pack(pady=(0, 16))

        # ── Mode selector row ──────────────────────────────────────────────
        mode_row = tk.Frame(b, bg=BG)
        mode_row.pack(padx=48, fill="x")

        modes = [
            ("generic", "🎨", "Pre-Defined Style",
             "Choose from 3 curated looks"),
            ("prompt",  "✍", "Custom Prompt",
             "Describe your dream room"),
            ("auto",    "✦", "Auto Detect",
             "AI picks the best style"),
        ]

        self._mcards: dict[str, tk.Frame] = {}
        for val, icon, title, desc in modes:
            card = self._mode_card(mode_row, val, icon, title, desc)
            card.pack(side="left", fill="both", expand=True, padx=5)
            self._mcards[val] = card

        self._highlight_mcards()

        # ── Dynamic sub-panel ──────────────────────────────────────────────
        self._sub = tk.Frame(b, bg=BG)
        self._sub.pack(padx=48, pady=(14, 0), fill="x")
        self._refresh_sub()

        # ── Navigation ────────────────────────────────────────────────────
        nav = tk.Frame(b, bg=BG)
        nav.pack(pady=18)
        _HoverBtn(nav, "← Back", self._goto_select).pack(side="left", padx=6)
        _HoverBtn(nav, "Generate  →", self._validate_go,
                  primary=True).pack(side="left", padx=6)

    # ── Mode card ─────────────────────────────────────────────────────────────

    def _mode_card(self, parent, val, icon, title, desc) -> tk.Frame:
        card = tk.Frame(parent, bg=CARD, cursor="hand2",
                        highlightthickness=2, highlightbackground=BORDER)

        tk.Label(card, text=icon, font=(FF, 22), bg=CARD, fg=ACCENT
                 ).pack(pady=(18, 4))
        tk.Label(card, text=title, font=F_H3, bg=CARD, fg=FG).pack()
        tk.Label(card, text=desc, font=F_SM, bg=CARD, fg=FG2,
                 wraplength=140, justify="center").pack(pady=(2, 18))

        def _select(_=None):
            self.mode.set(val)
            self._highlight_mcards()
            self._refresh_sub()

        _bind_tree(card, "<Button-1>", _select)
        card.bind("<Enter>", lambda e: card.config(
            highlightbackground=ACCENT_H)
            if self.mode.get() != val else None)
        card.bind("<Leave>", lambda e: self._highlight_mcards())

        return card

    def _highlight_mcards(self) -> None:
        for val, card in self._mcards.items():
            active = (val == self.mode.get())
            bg = CARD_H if active else CARD
            border = ACCENT if active else BORDER
            card.config(highlightbackground=border, bg=bg)
            for w in card.winfo_children():
                w.config(bg=bg)

    # ── Sub-panel ─────────────────────────────────────────────────────────────

    def _refresh_sub(self, *_) -> None:
        for w in self._sub.winfo_children():
            w.destroy()

        mode = self.mode.get()

        if mode == "generic":
            self._build_style_selector()
        elif mode == "prompt":
            self._build_prompt_entry()
        else:
            self._build_auto_info()

    def _build_style_selector(self) -> None:
        s = self._sub
        tk.Label(s, text="Select a style", font=F_BB, bg=BG, fg=FG
                 ).pack(anchor="w", pady=(0, 8))

        row = tk.Frame(s, bg=BG)
        row.pack(fill="x")
        self._scards: dict[str, tk.Frame] = {}

        for val, name, tagline, swatches in STYLES:
            card = self._style_card(row, val, name, tagline, swatches)
            card.pack(side="left", fill="both", expand=True, padx=5)
            self._scards[val] = card

        self._highlight_scards()

    def _style_card(self, parent, val, name, tagline, swatches) -> tk.Frame:
        card = tk.Frame(parent, bg=CARD, cursor="hand2",
                        highlightthickness=2, highlightbackground=BORDER)

        # Colour swatches
        sw_row = tk.Frame(card, bg=CARD)
        sw_row.pack(padx=10, pady=(12, 6), anchor="w")
        for col in swatches:
            tk.Frame(sw_row, bg=col, width=22, height=16
                     ).pack(side="left", padx=2)

        tk.Label(card, text=name, font=F_H3, bg=CARD, fg=FG
                 ).pack(anchor="w", padx=10)
        tk.Label(card, text=tagline, font=F_SM, bg=CARD, fg=FG2,
                 wraplength=160, justify="left"
                 ).pack(anchor="w", padx=10, pady=(2, 14))

        def _select(_=None):
            self.style.set(val)
            self._highlight_scards()

        _bind_tree(card, "<Button-1>", _select)
        card.bind("<Enter>", lambda e: card.config(
            highlightbackground=ACCENT_H)
            if self.style.get() != val else None)
        card.bind("<Leave>", lambda e: self._highlight_scards())

        return card

    def _highlight_scards(self) -> None:
        if not hasattr(self, "_scards"):
            return
        for val, card in self._scards.items():
            active = (val == self.style.get())
            bg = CARD_H if active else CARD
            border = ACCENT if active else BORDER
            card.config(highlightbackground=border, bg=bg)
            for w in card.winfo_children():
                w.config(bg=bg)
                for gc in w.winfo_children():
                    gc.config(bg=bg)

    def _build_prompt_entry(self) -> None:
        s = self._sub
        tk.Label(s, text="Describe your dream room", font=F_BB,
                 bg=BG, fg=FG).pack(anchor="w")

        # Entry with focus-glow border
        wrap = tk.Frame(s, bg=BORDER, padx=1, pady=1)
        wrap.pack(fill="x", pady=(8, 4))
        inner_wrap = tk.Frame(wrap, bg=CARD)
        inner_wrap.pack(fill="x")
        entry = tk.Entry(inner_wrap, textvariable=self.prompt,
                         font=F_BD, bg=CARD, fg=FG,
                         insertbackground=ACCENT, relief="flat", bd=10)
        entry.pack(fill="x")
        entry.focus()
        entry.bind("<FocusIn>",  lambda e: wrap.config(bg=ACCENT))
        entry.bind("<FocusOut>", lambda e: wrap.config(bg=BORDER))

        tk.Label(
            s,
            text='e.g.  "Scandinavian bedroom with oak furniture, white linen, warm Edison lighting"',
            font=F_SM, bg=BG, fg=FG3,
        ).pack(anchor="w")

    def _build_auto_info(self) -> None:
        info = tk.Frame(self._sub, bg=CARD_H,
                        highlightbackground=BORDER, highlightthickness=1)
        info.pack(fill="x")
        tk.Label(info, text="✦  Auto mode",
                 font=F_BB, bg=CARD_H, fg=ACCENT).pack(anchor="w", padx=16, pady=(12, 2))
        tk.Label(
            info,
            text="The AI analyses your photos — lighting, depth, and detected furniture — "
                 "then automatically crafts the most fitting interior design prompt.",
            font=F_BD, bg=CARD_H, fg=FG2, wraplength=740, justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 12))

    def _validate_go(self) -> None:
        if self.mode.get() == "prompt":
            if len(self.prompt.get().strip()) < 10:
                messagebox.showwarning(
                    "Prompt too short",
                    "Please enter at least 10 characters.\n\n"
                    'Example: "Modern living room with grey sofa and floor-to-ceiling windows"',
                )
                return
        self._goto_progress()

    # =========================================================================
    # PAGE 3 — Pipeline Progress
    # =========================================================================

    def _goto_progress(self) -> None:
        self._clear_body()
        self._set_step(3)
        self._build_page_progress()
        threading.Thread(target=self._run_pipeline, daemon=True).start()
        self._poll()

    def _build_page_progress(self) -> None:
        b = self._body

        # Centre everything vertically
        spacer_top = tk.Frame(b, bg=BG)
        spacer_top.pack(expand=True)

        wrapper = tk.Frame(b, bg=BG)
        wrapper.pack()

        tk.Label(wrapper, text="Crafting your styled room…",
                 font=F_H1, bg=BG, fg=FG).pack()
        tk.Label(wrapper, text="The AI pipeline is running. This takes about 20–30 seconds.",
                 font=F_BD, bg=BG, fg=FG2).pack(pady=(4, 20))

        # Thin accent progress bar
        self._bar = ttk.Progressbar(wrapper, mode="indeterminate",
                                    length=520, style="Slim.TProgressbar")
        self._bar.pack()
        self._bar.start(8)

        # ── Step timeline (two columns) ───────────────────────────────────
        timeline = tk.Frame(wrapper, bg=BG)
        timeline.pack(pady=(22, 0))

        col_l = tk.Frame(timeline, bg=BG)
        col_r = tk.Frame(timeline, bg=BG)
        col_l.pack(side="left", padx=28, anchor="n")
        col_r.pack(side="left", padx=28, anchor="n")

        self._step_ui: dict[str, tuple] = {}
        for i, name in enumerate(PIPELINE_STEPS):
            parent = col_l if i < 4 else col_r
            row = tk.Frame(parent, bg=BG)
            row.pack(fill="x", pady=4)

            # Dot canvas
            dot_cv = tk.Canvas(row, bg=BG, width=16, height=16,
                               highlightthickness=0)
            dot_cv.create_oval(2, 2, 14, 14,
                               outline=BORDER, width=2, tags="dot")
            dot_cv.pack(side="left", padx=(0, 8))

            name_lbl = tk.Label(row, text=name, font=F_BD, bg=BG, fg=FG3,
                                anchor="w", width=21)
            name_lbl.pack(side="left")
            self._step_ui[name] = (dot_cv, name_lbl)

        # Status line
        self._status_var = tk.StringVar(value="Initialising…")
        tk.Label(wrapper, textvariable=self._status_var,
                 font=F_SM, bg=BG, fg=FG3).pack(pady=(16, 0))

        tk.Frame(b, bg=BG).pack(expand=True)   # spacer bottom

    def _paint_step(self, name: str, state: str) -> None:
        if name not in self._step_ui:
            return
        dot_cv, lbl = self._step_ui[name]
        dot_cv.delete("dot")
        if state == "active":
            dot_cv.create_oval(2, 2, 14, 14, fill=ACCENT, outline="", tags="dot")
            lbl.config(fg=FG, font=F_BB)
        elif state == "done":
            dot_cv.create_oval(2, 2, 14, 14, fill=SUCCESS, outline="", tags="dot")
            dot_cv.create_text(8, 8, text="✓", fill=BG,
                               font=(FF, 6, "bold"), tags="dot")
            lbl.config(fg=FG2, font=F_BD)

    def _run_pipeline(self) -> None:
        tmp_dir = ""
        try:
            load_dotenv()
            tmp_dir = tempfile.mkdtemp(prefix="room_styler_")

            imgs = list(self.images)
            while len(imgs) < 3:
                imgs.append(imgs[0])     # pad to minimum
            imgs = imgs[:6]

            for i, src in enumerate(imgs):
                suffix = Path(src).suffix.lower()
                shutil.copy2(src, os.path.join(tmp_dir, f"img_{i+1:02d}{suffix}"))

            args = types.SimpleNamespace(
                input=tmp_dir, output="./outputs",
                mode=self.mode.get(), style=self.style.get(),
                prompt=self.prompt.get().strip(),
                guidance_scale=7.5, steps=50,
                save_intermediate=True, log_level="INFO",
            )
            config = Config.from_args(args)

            logger = setup_logger(name="gui_pipeline", level="INFO",
                                  output_dir="./outputs")
            logger.addHandler(_LogQueueHandler(self._log_q))

            orch = build_pipeline(config, logger)
            ctx  = orch.execute(input_path=tmp_dir,
                                style_mode=args.mode,
                                style=args.style,
                                custom_prompt=args.prompt)

            _save_intermediate(ctx, config, logger)

            session_dir = ctx.get("session_dir") or config.session_dir
            self.session_dir = session_dir
            gen_dir = os.path.join(session_dir, "generated")
            self.result_paths = sorted(
                os.path.join(gen_dir, fn)
                for fn in os.listdir(gen_dir)
                if fn.lower().endswith(".png")
            )
            self._log_q.put("__DONE__")

        except Exception as exc:
            self._log_q.put(f"__ERROR__{exc}")
        finally:
            if tmp_dir and os.path.exists(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def _poll(self) -> None:
        try:
            while True:
                msg = self._log_q.get_nowait()

                if msg == "__DONE__":
                    self._bar.stop()
                    self._goto_results()
                    return

                if msg.startswith("__ERROR__"):
                    self._bar.stop()
                    err = msg[len("__ERROR__"):]
                    messagebox.showerror(
                        "Pipeline Error",
                        f"Something went wrong:\n\n{err}\n\n"
                        "Check your HF_TOKEN in .env and your internet connection.",
                    )
                    self._goto_style()
                    return

                self._status_var.set(msg[:100])
                for name in PIPELINE_STEPS:
                    if "STARTING" in msg and name in msg:
                        self._paint_step(name, "active")
                    elif "COMPLETED" in msg and name in msg:
                        self._paint_step(name, "done")

        except queue.Empty:
            pass

        self.after(120, self._poll)

    # =========================================================================
    # PAGE 4 — Results
    # =========================================================================

    def _goto_results(self) -> None:
        self._clear_body()
        self._set_step(4)
        self._build_page_results()

    def _build_page_results(self) -> None:
        b = self._body
        self._refs.clear()

        # ── Header row ────────────────────────────────────────────────────
        hdr = tk.Frame(b, bg=BG)
        hdr.pack(fill="x", padx=28, pady=(22, 0))

        tk.Label(hdr, text="✦  Your Styled Room",
                 font=F_H1, bg=BG, fg=FG).pack(side="left")

        # Info pill (right side)
        n      = len(self.result_paths)
        mode   = self.mode.get()
        s_lbl  = (self.style.get().capitalize()
                  if mode == "generic" else mode.capitalize())
        pill   = tk.Frame(hdr, bg=CARD_H,
                          highlightbackground=BORDER, highlightthickness=1)
        pill.pack(side="right", padx=2)
        tk.Label(pill, text=f"  {n} image{'s' if n != 1 else ''}  ·  {s_lbl}  ",
                 font=F_SM, bg=CARD_H, fg=FG2).pack(padx=4, pady=4)

        # ── Scrollable image gallery ───────────────────────────────────────
        gallery_wrap = tk.Frame(b, bg=BG)
        gallery_wrap.pack(fill="both", expand=True, padx=20, pady=(14, 0))

        canvas = tk.Canvas(gallery_wrap, bg=BG, highlightthickness=0)
        hbar   = ttk.Scrollbar(gallery_wrap, orient="horizontal",
                               command=canvas.xview)
        canvas.configure(xscrollcommand=hbar.set)
        hbar.pack(side="bottom", fill="x")
        canvas.pack(side="top", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=BG)
        canvas.create_window((0, 0), window=inner, anchor="nw")

        max_cols  = min(max(n, 1), 4)
        thumb_w   = min(240, (WIN_W - 80) // max_cols - 24)
        thumb_h   = thumb_w

        for path in self.result_paths:
            try:
                img = Image.open(path).convert("RGB")
                img.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
                ph = ImageTk.PhotoImage(img)
                self._refs.append(ph)

                # Card
                card = tk.Frame(inner, bg=CARD,
                                highlightbackground=BORDER,
                                highlightthickness=1)
                card.pack(side="left", padx=8, pady=8)

                # Image with hover-glow
                img_lbl = tk.Label(card, image=ph, bg=CARD, cursor="hand2")
                img_lbl.pack(padx=6, pady=6)
                img_lbl.bind("<Button-1>",
                             lambda e, p=path: self._open_file(p))
                img_lbl.bind("<Enter>",
                             lambda e, c=card: c.config(highlightbackground=ACCENT))
                img_lbl.bind("<Leave>",
                             lambda e, c=card: c.config(highlightbackground=BORDER))

                # Footer row
                foot = tk.Frame(card, bg=CARD)
                foot.pack(fill="x", padx=6, pady=(0, 6))
                tk.Label(foot, text=Path(path).stem[-20:],
                         font=F_SM, bg=CARD, fg=FG3,
                         anchor="w").pack(side="left")
                open_lbl = tk.Label(foot, text="open ↗",
                                    font=F_SB, bg=CARD, fg=ACCENT,
                                    cursor="hand2")
                open_lbl.pack(side="right")
                open_lbl.bind("<Button-1>",
                              lambda e, p=path: self._open_file(p))

            except Exception:
                pass

        inner.update_idletasks()
        canvas.configure(scrollregion=canvas.bbox("all"))

        # ── Action buttons ────────────────────────────────────────────────
        act = tk.Frame(b, bg=BG)
        act.pack(pady=14)

        folder_path = self.session_dir
        _HoverBtn(act, "📂  Open Output Folder",
                  lambda: self._open_file(folder_path)
                  ).pack(side="left", padx=6)
        _HoverBtn(act, "◈  New Session", self._goto_select,
                  primary=True).pack(side="left", padx=6)

    @staticmethod
    def _open_file(path: str) -> None:
        os.startfile(path)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    app = App()
    app.update_idletasks()
    sw, sh = app.winfo_screenwidth(), app.winfo_screenheight()
    x = (sw - WIN_W) // 2
    y = max(0, (sh - WIN_H) // 2 - 20)
    app.geometry(f"{WIN_W}x{WIN_H}+{x}+{y}")
    app.mainloop()


if __name__ == "__main__":
    main()
