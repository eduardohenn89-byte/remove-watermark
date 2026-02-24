"""
settings_panel.py — Painel lateral de configurações.

Controla:
  - Modo de detecção (lápis / automático)
  - Tamanho do pincel
  - Backend de inpainting (OpenCV / ProPainter)
  - Raio de inpainting (OpenCV)
  - Dilatação da máscara
"""
import tkinter as tk
from tkinter import font as tkfont
import customtkinter as ctk
from app.core.inpainter import ProPainterInpainter


class SettingsPanel(ctk.CTkFrame):
    """
    Barra lateral de configurações no estilo CustomTkinter (dark mode).
    """

    def __init__(self, parent, callbacks: dict, **kwargs):
        """
        Args:
            callbacks: dict com funções a serem chamadas pelos controles:
              - on_mode_change(mode: str)      -> "pencil" | "auto"
              - on_brush_size_change(size: int)
              - on_backend_change(backend: str) -> "opencv" | "propainter"
              - on_radius_change(radius: int)
              - on_dilation_change(dilation: int)
              - on_auto_detect()
              - on_clear_mask()
        """
        super().__init__(parent, fg_color="#12122a", corner_radius=0, **kwargs)
        self._cb = callbacks
        self._mode_var = tk.StringVar(value="pencil")
        self._backend_var = tk.StringVar(value="opencv")
        self._build_ui()

    # ──────────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        pad = {"padx": 14, "pady": 6}

        # Título
        ctk.CTkLabel(
            self,
            text="⚙  Configurações",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            text_color="#c9d1d9",
        ).pack(**pad, anchor="w")

        self._divider()

        # ── Modo de marcação ──────────────────────────────────────────────────
        ctk.CTkLabel(self, text="Modo de marcação", text_color="#8b949e",
                     font=ctk.CTkFont(size=11)).pack(**pad, anchor="w")

        mode_frame = ctk.CTkFrame(self, fg_color="transparent")
        mode_frame.pack(padx=14, pady=2, fill="x")

        self._btn_pencil = ctk.CTkRadioButton(
            mode_frame,
            text="🖊  Lápis / Pincel",
            variable=self._mode_var,
            value="pencil",
            command=self._on_mode_change,
            font=ctk.CTkFont(size=12),
        )
        self._btn_pencil.pack(anchor="w", pady=2)

        self._btn_auto = ctk.CTkRadioButton(
            mode_frame,
            text="🔍  Automático",
            variable=self._mode_var,
            value="auto",
            command=self._on_mode_change,
            font=ctk.CTkFont(size=12),
        )
        self._btn_auto.pack(anchor="w", pady=2)

        # Botão Detectar (apenas no modo auto)
        self._detect_btn = ctk.CTkButton(
            self,
            text="Detectar Automaticamente",
            command=self._cb.get("on_auto_detect", lambda: None),
            fg_color="#3d5a80",
            hover_color="#2c4a70",
            height=32,
            font=ctk.CTkFont(size=12),
            state="disabled",
        )
        self._detect_btn.pack(padx=14, pady=(4, 2), fill="x")

        self._divider()

        # ── Pincel ────────────────────────────────────────────────────────────
        self._brush_label = ctk.CTkLabel(
            self, text="Tamanho do pincel: 15", text_color="#8b949e",
            font=ctk.CTkFont(size=11)
        )
        self._brush_label.pack(**pad, anchor="w")

        self._brush_slider = ctk.CTkSlider(
            self,
            from_=3, to=60,
            number_of_steps=57,
            command=self._on_brush_change,
        )
        self._brush_slider.set(15)
        self._brush_slider.pack(padx=14, pady=2, fill="x")

        self._divider()

        # ── Limpar máscara ────────────────────────────────────────────────────
        ctk.CTkButton(
            self,
            text="🗑  Limpar Máscara",
            command=self._cb.get("on_clear_mask", lambda: None),
            fg_color="#5c1a1a",
            hover_color="#7a1a1a",
            height=30,
            font=ctk.CTkFont(size=12),
        ).pack(padx=14, pady=4, fill="x")

        self._divider()

        # ── Backend de inpainting ─────────────────────────────────────────────
        ctk.CTkLabel(self, text="Motor de remoção", text_color="#8b949e",
                     font=ctk.CTkFont(size=11)).pack(**pad, anchor="w")

        back_frame = ctk.CTkFrame(self, fg_color="transparent")
        back_frame.pack(padx=14, pady=2, fill="x")

        ctk.CTkRadioButton(
            back_frame,
            text="OpenCV (rápido, sem GPU)",
            variable=self._backend_var,
            value="opencv",
            command=self._on_backend_change,
            font=ctk.CTkFont(size=12),
        ).pack(anchor="w", pady=2)

        # Verifica se ProPainter está instalado
        _pp = ProPainterInpainter()
        _pp_available = _pp.is_available()
        _pp_state = "normal" if _pp_available else "disabled"
        _pp_text = (
            "ProPainter (GPU, melhor qualidade)"
            if _pp_available
            else "ProPainter (não instalado)"
        )

        ctk.CTkRadioButton(
            back_frame,
            text=_pp_text,
            variable=self._backend_var,
            value="propainter",
            command=self._on_backend_change,
            font=ctk.CTkFont(size=12),
            state=_pp_state,
        ).pack(anchor="w", pady=2)

        if not _pp_available:
            ctk.CTkLabel(
                back_frame,
                text="  → Clone ProPainter em /propainter/",
                text_color="#555577",
                font=ctk.CTkFont(size=10),
            ).pack(anchor="w")

        self._divider()

        # ── Raio de inpainting (OpenCV) ───────────────────────────────────────
        self._radius_label = ctk.CTkLabel(
            self, text="Raio de inpainting: 7", text_color="#8b949e",
            font=ctk.CTkFont(size=11)
        )
        self._radius_label.pack(**pad, anchor="w")

        self._radius_slider = ctk.CTkSlider(
            self,
            from_=3, to=30,
            number_of_steps=27,
            command=self._on_radius_change,
        )
        self._radius_slider.set(7)
        self._radius_slider.pack(padx=14, pady=2, fill="x")

        # ── Dilatação da máscara ──────────────────────────────────────────────
        self._dilate_label = ctk.CTkLabel(
            self, text="Expansão da máscara: 5 px", text_color="#8b949e",
            font=ctk.CTkFont(size=11)
        )
        self._dilate_label.pack(**pad, anchor="w")

        self._dilate_slider = ctk.CTkSlider(
            self,
            from_=0, to=30,
            number_of_steps=30,
            command=self._on_dilation_change,
        )
        self._dilate_slider.set(5)
        self._dilate_slider.pack(padx=14, pady=2, fill="x")

    def _divider(self):
        ctk.CTkFrame(self, fg_color="#2a2a4a", height=1).pack(
            fill="x", padx=10, pady=8
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Callbacks internos
    # ──────────────────────────────────────────────────────────────────────────

    def _on_mode_change(self):
        mode = self._mode_var.get()
        pencil_mode = mode == "pencil"
        self._brush_slider.configure(state="normal" if pencil_mode else "disabled")
        self._detect_btn.configure(state="disabled" if pencil_mode else "normal")
        cb = self._cb.get("on_mode_change")
        if cb:
            cb(mode)

    def _on_brush_change(self, v):
        size = int(v)
        self._brush_label.configure(text=f"Tamanho do pincel: {size}")
        cb = self._cb.get("on_brush_size_change")
        if cb:
            cb(size)

    def _on_backend_change(self):
        cb = self._cb.get("on_backend_change")
        if cb:
            cb(self._backend_var.get())

    def _on_radius_change(self, v):
        radius = int(v)
        self._radius_label.configure(text=f"Raio de inpainting: {radius}")
        cb = self._cb.get("on_radius_change")
        if cb:
            cb(radius)

    def _on_dilation_change(self, v):
        dil = int(v)
        self._dilate_label.configure(text=f"Expansão da máscara: {dil} px")
        cb = self._cb.get("on_dilation_change")
        if cb:
            cb(dil)

    # ──────────────────────────────────────────────────────────────────────────
    # API pública
    # ──────────────────────────────────────────────────────────────────────────

    def get_backend(self) -> str:
        return self._backend_var.get()

    def get_inpaint_radius(self) -> int:
        return int(self._radius_slider.get())

    def get_dilation(self) -> int:
        return int(self._dilate_slider.get())
