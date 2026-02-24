"""
canvas_panel.py — Canvas interativo de preview, player de vídeo e marcação de máscara.

Modos de marcação:
  - "pencil" : o usuário pinta sobre o vídeo com o mouse.
  - "auto"   : exibe a máscara gerada automaticamente.

Player de vídeo:
  - Botões Play/Pause, frame anterior/próximo.
  - Slider de scrubbing (navegar no vídeo).
  - Exibe frame atual / total.

Toggle Original ↔ Processado:
  - Disponível após o processamento, permite comparar lado a lado.
"""
import tkinter as tk
import numpy as np
import cv2
from PIL import Image, ImageTk

from app.utils.mask_utils import (
    create_empty_mask,
    draw_brush_stroke,
    overlay_mask_on_frame,
    scale_mask_to_video,
)
from app.utils.video_utils import resize_frame_for_display, frame_to_pil

MAX_W = 760
MAX_H = 420


class CanvasPanel(tk.Frame):
    """Frame central com preview, player e ferramentas de marcação."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg="#1a1a2e", **kwargs)

        # ── Dados de vídeo ────────────────────────────────────────────────
        self._video_path: str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._total_frames: int = 0
        self._current_frame_idx: int = 0
        self._fps: float = 30.0

        # Frame atual (BGR) no tamanho original do vídeo
        self._frame_bgr: np.ndarray | None = None
        # Frame redimensionado para display
        self._display_frame: np.ndarray | None = None
        self._display_scale: float = 1.0

        # ── Máscara (coordenadas de display) ─────────────────────────────
        self._mask_display: np.ndarray | None = None
        self._mode: str = "pencil"
        self._brush_size: int = 15
        self._drawing: bool = False

        # ── Player ───────────────────────────────────────────────────────
        self._playing: bool = False
        self._play_job: str | None = None

        # ── Toggle original/processado ────────────────────────────────────
        self._show_processed: bool = False
        self._original_frames: list = []
        self._processed_frames: list = []

        self._photo_image: ImageTk.PhotoImage | None = None

        self._build_ui()

    # ──────────────────────────────────────────────────────────────────────────
    # Build
    # ──────────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        import customtkinter as ctk

        # ── Hint / status line ────────────────────────────────────────────
        self._hint_var = tk.StringVar(value="Abra um vídeo para começar")
        tk.Label(
            self, textvariable=self._hint_var,
            bg="#1a1a2e", fg="#a0aec0",
            font=("Segoe UI", 10),
        ).pack(pady=(6, 2))

        # ── Canvas de vídeo ───────────────────────────────────────────────
        self._canvas = tk.Canvas(
            self, bg="#0d0d1f", width=MAX_W, height=MAX_H,
            cursor="crosshair", highlightthickness=1,
            highlightbackground="#4a4a8a",
        )
        self._canvas.pack(padx=12, pady=(0, 4))

        self._canvas.create_text(
            MAX_W // 2, MAX_H // 2,
            text="Arraste um vídeo ou clique em 'Selecionar Vídeo'",
            fill="#4a4a6a", font=("Segoe UI", 13), tags="placeholder",
        )

        # Bind mouse (pincel)
        self._canvas.bind("<ButtonPress-1>",   self._on_press)
        self._canvas.bind("<B1-Motion>",        self._on_drag)
        self._canvas.bind("<ButtonRelease-1>",  self._on_release)

        # ── Controles do player ───────────────────────────────────────────
        ctrl_frame = ctk.CTkFrame(self, fg_color="#0d0d1f", corner_radius=8)
        ctrl_frame.pack(fill="x", padx=12, pady=(0, 4))

        # Botões de navegação
        nav = ctk.CTkFrame(ctrl_frame, fg_color="transparent")
        nav.pack(side="top", fill="x", padx=8, pady=4)

        btn_cfg = dict(width=36, height=28, font=ctk.CTkFont(size=13))

        ctk.CTkButton(nav, text="⏮", command=self._go_first, **btn_cfg).pack(side="left", padx=2)
        ctk.CTkButton(nav, text="◀", command=self._prev_frame, **btn_cfg).pack(side="left", padx=2)

        self._play_btn = ctk.CTkButton(
            nav, text="▶", command=self._toggle_play,
            width=48, height=28, font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#1a7a4a", hover_color="#145e38",
        )
        self._play_btn.pack(side="left", padx=4)

        ctk.CTkButton(nav, text="▶", command=self._next_frame, **btn_cfg).pack(side="left", padx=2)
        ctk.CTkButton(nav, text="⏭", command=self._go_last, **btn_cfg).pack(side="left", padx=2)

        # Label de frame
        self._frame_label = ctk.CTkLabel(
            nav, text="-- / --",
            font=ctk.CTkFont(size=11), text_color="#8b949e", width=90,
        )
        self._frame_label.pack(side="left", padx=10)

        # Toggle original / processado
        self._toggle_btn = ctk.CTkButton(
            nav,
            text="👁 Ver: Original",
            command=self._toggle_view,
            state="disabled",
            width=160, height=28,
            fg_color="#2c4a70", hover_color="#1e3a5a",
            font=ctk.CTkFont(size=11),
        )
        self._toggle_btn.pack(side="right", padx=8)

        # Scrubbing slider
        self._slider_var = tk.IntVar(value=0)
        self._scrub = tk.Scale(
            ctrl_frame, variable=self._slider_var,
            from_=0, to=100, orient="horizontal",
            bg="#0d0d1f", fg="#555577",
            troughcolor="#1e1e3f", activebackground="#7b8cde",
            highlightthickness=0, bd=0, sliderlength=14, showvalue=False,
            command=self._on_scrub,
        )
        self._scrub.pack(fill="x", padx=8, pady=(0, 4))

    # ──────────────────────────────────────────────────────────────────────────
    # API pública
    # ──────────────────────────────────────────────────────────────────────────

    def load_video(self, video_path: str, fps: float, total_frames: int):
        """Carrega o vídeo no player."""
        self._stop_play()
        if self._cap is not None:
            self._cap.release()

        self._video_path = video_path
        self._fps = fps
        self._total_frames = max(total_frames, 1)
        self._cap = cv2.VideoCapture(video_path)
        self._current_frame_idx = 0
        self._show_processed = False
        self._processed_frames = []

        self._scrub.config(to=self._total_frames - 1)
        self._slider_var.set(0)
        self._toggle_btn.configure(state="disabled", text="👁 Ver: Original")

        self._seek(0)
        self.set_mode("pencil")

    def load_frame(self, frame_bgr: np.ndarray):
        """Exibe um frame avulso (ex: após processamento)."""
        self._frame_bgr = frame_bgr
        self._display_frame, self._display_scale = resize_frame_for_display(
            frame_bgr, MAX_W, MAX_H
        )
        dh, dw = self._display_frame.shape[:2]
        if self._mask_display is None or self._mask_display.shape != (dh, dw):
            self._mask_display = create_empty_mask(dw, dh)
        self._canvas.config(width=dw, height=dh)
        self._refresh_canvas()

    def set_processed_frames(self, original: list, processed: list):
        """Disponibiliza o toggle original ↔ processado."""
        self._original_frames = original
        self._processed_frames = processed
        self._show_processed = False
        self._toggle_btn.configure(state="normal", text="👁 Ver: Original")

    def set_mode(self, mode: str):
        self._mode = mode
        if mode == "pencil":
            self._canvas.config(cursor="crosshair")
            self._hint_var.set("🖊  Pinte sobre a marca d'água  |  Use o player para navegar nos frames")
        else:
            self._canvas.config(cursor="arrow")
            self._hint_var.set("🔍  Clique em 'Detectar Automaticamente' no painel lateral")

    def set_brush_size(self, size: int):
        self._brush_size = int(size)

    def set_auto_mask(self, mask_video_space: np.ndarray):
        if self._display_frame is None:
            return
        dh, dw = self._display_frame.shape[:2]
        self._mask_display = cv2.resize(
            mask_video_space, (dw, dh), interpolation=cv2.INTER_NEAREST
        )
        self._refresh_canvas()

    def clear_mask(self):
        if self._mask_display is not None:
            self._mask_display[:] = 0
            self._refresh_canvas()

    def get_mask_for_video(self) -> np.ndarray | None:
        if self._frame_bgr is None or self._mask_display is None:
            return None
        h, w = self._frame_bgr.shape[:2]
        return scale_mask_to_video(self._mask_display, w, h)

    def has_mask(self) -> bool:
        return self._mask_display is not None and np.any(self._mask_display)

    # ──────────────────────────────────────────────────────────────────────────
    # Player
    # ──────────────────────────────────────────────────────────────────────────

    def _seek(self, idx: int):
        """Vai para o frame `idx` e exibe."""
        if self._cap is None:
            return
        idx = max(0, min(idx, self._total_frames - 1))
        self._current_frame_idx = idx
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = self._cap.read()
        if ret:
            self._update_display_frame(frame)
        self._slider_var.set(idx)
        self._frame_label.configure(text=f"{idx + 1} / {self._total_frames}")

    def _update_display_frame(self, frame_bgr: np.ndarray):
        self._frame_bgr = frame_bgr
        self._display_frame, self._display_scale = resize_frame_for_display(
            frame_bgr, MAX_W, MAX_H
        )
        dh, dw = self._display_frame.shape[:2]
        if self._mask_display is None or self._mask_display.shape != (dh, dw):
            self._mask_display = create_empty_mask(dw, dh)
        self._canvas.config(width=dw, height=dh)
        self._refresh_canvas()

    def _toggle_play(self):
        if self._playing:
            self._stop_play()
        else:
            self._start_play()

    def _start_play(self):
        self._playing = True
        self._play_btn.configure(text="⏸")
        self._schedule_next_frame()

    def _stop_play(self):
        self._playing = False
        self._play_btn.configure(text="▶")
        if self._play_job:
            try:
                self.after_cancel(self._play_job)
            except Exception:
                pass
            self._play_job = None

    def _schedule_next_frame(self):
        if not self._playing:
            return
        delay = max(int(1000 / self._fps), 16)
        self._play_job = self.after(delay, self._advance_frame)

    def _advance_frame(self):
        if not self._playing or self._cap is None:
            return
        if self._current_frame_idx >= self._total_frames - 1:
            self._stop_play()
            return

        # Se estiver no modo processado, alterna entre frames processados/originais
        if self._show_processed and self._processed_frames:
            self._current_frame_idx += 1
            idx = self._current_frame_idx
            frames = self._processed_frames if self._show_processed else self._original_frames
            if idx < len(frames):
                self._update_display_frame(frames[idx])
            self._slider_var.set(idx)
            self._frame_label.configure(text=f"{idx + 1} / {self._total_frames}")
        else:
            ret, frame = self._cap.read()
            if ret:
                self._current_frame_idx += 1
                self._update_display_frame(frame)
                self._slider_var.set(self._current_frame_idx)
                self._frame_label.configure(
                    text=f"{self._current_frame_idx + 1} / {self._total_frames}"
                )
            else:
                self._stop_play()
                return

        self._schedule_next_frame()

    def _on_scrub(self, val):
        """Chamado pelo slider."""
        try:
            idx = int(float(val))
        except ValueError:
            return
        self._stop_play()

        if self._show_processed and self._processed_frames and idx < len(self._processed_frames):
            self._current_frame_idx = idx
            self._update_display_frame(self._processed_frames[idx])
            self._frame_label.configure(text=f"{idx + 1} / {self._total_frames}")
        else:
            self._seek(idx)

    def _go_first(self):
        self._stop_play()
        if self._show_processed and self._processed_frames:
            self._current_frame_idx = 0
            self._update_display_frame(self._processed_frames[0])
            self._slider_var.set(0)
            self._frame_label.configure(text=f"1 / {self._total_frames}")
        else:
            self._seek(0)

    def _go_last(self):
        self._stop_play()
        last = self._total_frames - 1
        if self._show_processed and self._processed_frames:
            self._current_frame_idx = last
            self._update_display_frame(self._processed_frames[min(last, len(self._processed_frames) - 1)])
            self._slider_var.set(last)
            self._frame_label.configure(text=f"{last + 1} / {self._total_frames}")
        else:
            self._seek(last)

    def _prev_frame(self):
        self._stop_play()
        target = max(0, self._current_frame_idx - 1)
        if self._show_processed and self._processed_frames:
            self._current_frame_idx = target
            self._update_display_frame(self._processed_frames[target])
            self._slider_var.set(target)
            self._frame_label.configure(text=f"{target + 1} / {self._total_frames}")
        else:
            self._seek(target)

    def _next_frame(self):
        self._stop_play()
        target = min(self._total_frames - 1, self._current_frame_idx + 1)
        if self._show_processed and self._processed_frames:
            self._current_frame_idx = target
            if target < len(self._processed_frames):
                self._update_display_frame(self._processed_frames[target])
            self._slider_var.set(target)
            self._frame_label.configure(text=f"{target + 1} / {self._total_frames}")
        else:
            self._seek(target)

    # ──────────────────────────────────────────────────────────────────────────
    # Toggle original / processado
    # ──────────────────────────────────────────────────────────────────────────

    def _toggle_view(self):
        self._show_processed = not self._show_processed
        self._stop_play()
        idx = self._current_frame_idx

        if self._show_processed and self._processed_frames:
            self._toggle_btn.configure(text="👁 Ver: Processado ✔", fg_color="#1a5a2a")
            safe_idx = min(idx, len(self._processed_frames) - 1)
            self._update_display_frame(self._processed_frames[safe_idx])
            self._hint_var.set("🎬  Exibindo vídeo PROCESSADO — clique para ver original")
        else:
            self._show_processed = False
            self._toggle_btn.configure(text="👁 Ver: Original", fg_color="#2c4a70")
            self._seek(idx)
            self._hint_var.set("🎬  Exibindo vídeo ORIGINAL — clique para ver processado")

    # ──────────────────────────────────────────────────────────────────────────
    # Mouse (pincel)
    # ──────────────────────────────────────────────────────────────────────────

    def _on_press(self, event):
        if self._mode != "pencil" or self._mask_display is None:
            return
        self._drawing = True
        self._paint(event.x, event.y)

    def _on_drag(self, event):
        if self._drawing and self._mode == "pencil" and self._mask_display is not None:
            self._paint(event.x, event.y)

    def _on_release(self, event):
        self._drawing = False

    def _paint(self, x: int, y: int):
        draw_brush_stroke(self._mask_display, x, y, self._brush_size)
        self._refresh_canvas()

    # ──────────────────────────────────────────────────────────────────────────
    # Render
    # ──────────────────────────────────────────────────────────────────────────

    def _refresh_canvas(self):
        if self._display_frame is None:
            return
        frame = self._display_frame.copy()
        if self._mask_display is not None and np.any(self._mask_display):
            frame = overlay_mask_on_frame(frame, self._mask_display, alpha=0.40)
        pil_img = frame_to_pil(frame)
        self._photo_image = ImageTk.PhotoImage(pil_img)
        self._canvas.delete("all")
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo_image)

    def cleanup(self):
        """Libera o VideoCapture ao fechar o app."""
        self._stop_play()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
