"""
main_window.py — Janela principal do app Remove Watermark.

Layout:
  ┌─────────────────────────────────────────────────┐
  │  Header (logo + título)                          │
  ├──────────────┬──────────────────────────────────│
  │ SettingsPanel│ CanvasPanel (preview + pincel)   │
  │  (sidebar)   │                                  │
  │              │                                  │
  ├──────────────┴──────────────────────────────────│
  │  Footer (barra de progresso + botões de ação)   │
  └─────────────────────────────────────────────────┘
"""
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import customtkinter as ctk
import numpy as np
import cv2

from app.gui.canvas_panel import CanvasPanel
from app.gui.settings_panel import SettingsPanel
from app.core.detector import WatermarkDetector
from app.core.pipeline import WatermarkRemovalPipeline
from app.core.exporter import VideoExporter
from app.utils.video_utils import get_video_info, extract_preview_frame
from app.utils.mask_utils import dilate_mask


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class MainWindow(ctk.CTk):
    """Janela principal do aplicativo."""

    def __init__(self):
        super().__init__()

        self.title("Remove Watermark — AI Video Cleaner")
        self.geometry("1200x720")
        self.minsize(900, 600)
        self.configure(fg_color="#0d0d1f")

        # Estado interno
        self._video_path: str | None = None
        self._video_info: dict = {}
        self._detector: WatermarkDetector | None = None
        self._original_frames: list = []
        self._processed_frames: list = []
        self._pipeline: WatermarkRemovalPipeline | None = None
        self._processing = False

        # Configurações (espelham o SettingsPanel)
        self._backend: str = "opencv"
        self._inpaint_radius: int = 4
        self._dilation: int = 5

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ──────────────────────────────────────────────────────────────────────────
    # Build UI
    # ──────────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Header ────────────────────────────────────────────────────────────
        header = ctk.CTkFrame(self, fg_color="#0a0a1a", height=56, corner_radius=0)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        ctk.CTkLabel(
            header,
            text="✦ Remove Watermark",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color="#7b8cde",
        ).pack(side="left", padx=22, pady=10)

        ctk.CTkLabel(
            header,
            text="AI Video Watermark Remover",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#555577",
        ).pack(side="left", padx=4, pady=10)

        # Botão abrir vídeo (header)
        ctk.CTkButton(
            header,
            text="📂  Selecionar Vídeo",
            command=self._open_video,
            width=160,
            height=34,
            fg_color="#3b4cca",
            hover_color="#2a3baa",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="right", padx=18, pady=10)

        # ── Corpo principal ───────────────────────────────────────────────────
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True)

        # Sidebar de configurações
        self._settings = SettingsPanel(
            body,
            callbacks={
                "on_mode_change": self._on_mode_change,
                "on_brush_size_change": self._on_brush_change,
                "on_backend_change": self._on_backend_change,
                "on_radius_change": self._on_radius_change,
                "on_dilation_change": self._on_dilation_change,
                "on_auto_detect": self._run_auto_detect,
                "on_clear_mask": self._clear_mask,
            },
            width=240,
        )
        self._settings.pack(side="left", fill="y")

        # Separador vertical
        ctk.CTkFrame(body, fg_color="#1e1e3f", width=1).pack(side="left", fill="y")

        # Área de conteúdo (canvas + footer)
        content = ctk.CTkFrame(body, fg_color="transparent")
        content.pack(side="left", fill="both", expand=True)

        # Canvas de preview
        self._canvas_panel = CanvasPanel(content)
        self._canvas_panel.pack(fill="both", expand=True, padx=10, pady=10)

        # ── Footer ────────────────────────────────────────────────────────────
        footer = ctk.CTkFrame(self, fg_color="#0a0a1a", height=72, corner_radius=0)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)

        # Barra de progresso
        prog_frame = ctk.CTkFrame(footer, fg_color="transparent")
        prog_frame.pack(fill="x", padx=18, pady=(8, 0))

        self._progress_bar = ctk.CTkProgressBar(prog_frame, height=6)
        self._progress_bar.set(0)
        self._progress_bar.pack(fill="x", side="left", expand=True, padx=(0, 12))

        self._progress_label = ctk.CTkLabel(
            prog_frame,
            text="Pronto",
            font=ctk.CTkFont(size=11),
            text_color="#8b949e",
            width=200,
            anchor="w",
        )
        self._progress_label.pack(side="left")

        # Botões de ação
        btn_frame = ctk.CTkFrame(footer, fg_color="transparent")
        btn_frame.pack(pady=6)

        self._process_btn = ctk.CTkButton(
            btn_frame,
            text="▶  Remover Marca D'água",
            command=self._start_processing,
            state="disabled",
            width=200,
            height=36,
            fg_color="#1a7a4a",
            hover_color="#145e38",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self._process_btn.pack(side="left", padx=8)

        self._cancel_btn = ctk.CTkButton(
            btn_frame,
            text="⏹  Cancelar",
            command=self._cancel_processing,
            state="disabled",
            width=110,
            height=36,
            fg_color="#5c1a1a",
            hover_color="#7a1a1a",
            font=ctk.CTkFont(size=12),
        )
        self._cancel_btn.pack(side="left", padx=4)

        self._export_btn = ctk.CTkButton(
            btn_frame,
            text="💾  Exportar MP4",
            command=self._export_video,
            state="disabled",
            width=150,
            height=36,
            fg_color="#2c5f8a",
            hover_color="#1f4a6e",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self._export_btn.pack(side="left", padx=8)

    # ──────────────────────────────────────────────────────────────────────────
    # Callbacks de configuração
    # ──────────────────────────────────────────────────────────────────────────

    def _on_mode_change(self, mode: str):
        self._canvas_panel.set_mode(mode)

    def _on_brush_change(self, size: int):
        self._canvas_panel.set_brush_size(size)

    def _on_backend_change(self, backend: str):
        self._backend = backend

    def _on_radius_change(self, radius: int):
        self._inpaint_radius = radius

    def _on_dilation_change(self, dilation: int):
        self._dilation = dilation

    def _clear_mask(self):
        self._canvas_panel.clear_mask()

    # ──────────────────────────────────────────────────────────────────────────
    # Abrir vídeo
    # ──────────────────────────────────────────────────────────────────────────

    def _open_video(self):
        path = filedialog.askopenfilename(
            title="Selecionar vídeo",
            filetypes=[
                ("Vídeos", "*.mp4 *.mov *.avi *.mkv *.webm *.flv"),
                ("Todos os arquivos", "*.*"),
            ],
        )
        if not path:
            return

        try:
            self._video_info = get_video_info(path)
            frame = extract_preview_frame(path, frame_index=0)
        except Exception as e:
            messagebox.showerror("Erro ao abrir vídeo", str(e))
            return

        self._video_path = path
        self._original_frames = []
        self._processed_frames = []
        self._detector = WatermarkDetector(
            self._video_info["width"], self._video_info["height"]
        )

        # Usa o novo player de vídeo completo
        self._canvas_panel.load_video(
            video_path=path,
            fps=self._video_info["fps"],
            total_frames=self._video_info["total_frames"],
        )
        self._canvas_panel.set_mode("pencil")

        # Atualiza título
        name = Path(path).name
        duration = self._video_info.get("duration", 0)
        fps = self._video_info.get("fps", 0)
        frames = self._video_info.get("total_frames", 0)
        self.title(
            f"Remove Watermark — {name}  "
            f"({self._video_info['width']}×{self._video_info['height']}, "
            f"{fps:.1f} fps, {duration:.1f}s, {frames} frames)"
        )

        self._process_btn.configure(state="normal")
        self._export_btn.configure(state="disabled")
        self._set_status("Vídeo carregado. Pinte ou detecte a marca d'água.")
        self._set_progress(0)

    # ──────────────────────────────────────────────────────────────────────────
    # Detecção automática
    # ──────────────────────────────────────────────────────────────────────────

    def _run_auto_detect(self):
        if self._video_path is None or self._detector is None:
            messagebox.showwarning("Nenhum vídeo", "Abra um vídeo primeiro.")
            return

        try:
            frame = extract_preview_frame(self._video_path, frame_index=0)
            mask = self._detector.auto_detect(frame, dilation_px=self._dilation)
            self._canvas_panel.set_auto_mask(mask)
            self._set_status("✔ Detecção automática concluída. Ajuste se necessário.")
        except Exception as e:
            messagebox.showerror("Erro na detecção", str(e))

    # ──────────────────────────────────────────────────────────────────────────
    # Processamento (em thread separada)
    # ──────────────────────────────────────────────────────────────────────────

    def _start_processing(self):
        if self._video_path is None:
            messagebox.showwarning("Nenhum vídeo", "Abra um vídeo primeiro.")
            return

        mask = self._canvas_panel.get_mask_for_video()
        if mask is None or not np.any(mask):
            messagebox.showwarning(
                "Máscara vazia",
                "Pinte sobre a marca d'água ou use a detecção automática antes de processar.",
            )
            return

        # Dilata a máscara conforme configuração
        if self._dilation > 0:
            mask = dilate_mask(mask, self._dilation)

        self._processing = True
        self._process_btn.configure(state="disabled")
        self._cancel_btn.configure(state="normal")
        self._export_btn.configure(state="disabled")
        self._set_progress(0)
        self._set_status("Processando…")

        # Valida disponibilidade do ProPainter antes de iniciar
        if self._backend == "propainter":
            from app.core.inpainter import ProPainterInpainter
            if not ProPainterInpainter().is_available():
                messagebox.showerror(
                    "ProPainter não instalado",
                    "O ProPainter não foi encontrado.\n\n"
                    "Selecione o motor OpenCV no painel lateral,\n"
                    "ou clone o ProPainter em:\n"
                    "git clone https://github.com/sczhou/ProPainter propainter",
                )
                self._process_btn.configure(state="normal")
                self._cancel_btn.configure(state="disabled")
                self._processing = False
                return

        self._pipeline = WatermarkRemovalPipeline(
            video_path=self._video_path,
            mask=mask,
            backend=self._backend,
            inpaint_radius=self._inpaint_radius,
        )

        thread = threading.Thread(target=self._process_thread, daemon=True)
        thread.start()

    def _process_thread(self):
        def on_progress(cur, total):
            if total > 0:
                self.after(0, self._set_progress, cur / total)
                label = f"Frame {cur}/{total}"
                if cur <= total // 2:
                    label = f"Lendo frames… {cur}/{total//2}"
                else:
                    done = cur - total // 2
                    label = f"Removendo… frame {done}/{total//2}"
                self.after(0, self._set_status, label)

        try:
            self._pipeline.run(progress_callback=on_progress)
            self._processed_frames = self._pipeline.processed_frames
            self._original_frames = self._pipeline.original_frames
            self.after(0, self._on_processing_done, True, None)
        except Exception as e:
            self.after(0, self._on_processing_done, False, str(e))

    def _on_processing_done(self, success: bool, error: str | None):
        self._processing = False
        self._cancel_btn.configure(state="disabled")
        self._process_btn.configure(state="normal")

        if success and self._processed_frames:
            self._set_progress(1.0)
            self._set_status(f"✔ Conclouído! {len(self._processed_frames)} frames processados.")
            self._export_btn.configure(state="normal")

            # Ativa o toggle original ↔ processado e exibe o resultado
            self._canvas_panel.set_processed_frames(
                original=self._original_frames,
                processed=self._processed_frames,
            )
            self._canvas_panel.load_frame(self._processed_frames[0])
        elif not success:
            self._set_progress(0)
            self._set_status(f"✘ Erro: {error}")
            messagebox.showerror("Erro de processamento", error)
        else:
            self._set_progress(0)
            self._set_status("Cancelado.")

    def _cancel_processing(self):
        if self._pipeline:
            self._pipeline.cancel()
        self._cancel_btn.configure(state="disabled")
        self._set_status("Cancelando…")

    # ──────────────────────────────────────────────────────────────────────────
    # Exportação
    # ──────────────────────────────────────────────────────────────────────────

    def _export_video(self):
        if not self._processed_frames:
            messagebox.showwarning("Sem resultado", "Processe o vídeo antes de exportar.")
            return

        src = Path(self._video_path)
        default_name = src.stem + "_sem_marca.mp4"
        out_path = filedialog.asksaveasfilename(
            title="Salvar vídeo",
            defaultextension=".mp4",
            initialfile=default_name,
            filetypes=[("Vídeo MP4", "*.mp4")],
        )
        if not out_path:
            return

        self._set_status("Exportando vídeo…")
        self._export_btn.configure(state="disabled")

        def _export_thread():
            try:
                VideoExporter.export(
                    processed_frames=self._processed_frames,
                    video_info=self._video_info,
                    original_video_path=self._video_path,
                    output_path=out_path,
                    progress_callback=lambda msg: self.after(0, self._set_status, msg),
                )
                self.after(0, self._on_export_done, True, out_path, None)
            except Exception as e:
                self.after(0, self._on_export_done, False, None, str(e))

        threading.Thread(target=_export_thread, daemon=True).start()

    def _on_export_done(self, success: bool, out_path: str | None, error: str | None):
        self._export_btn.configure(state="normal")
        if success:
            self._set_status(f"✔ Exportado: {out_path}")
            messagebox.showinfo("Exportação concluída", f"Vídeo salvo em:\n{out_path}")
        else:
            self._set_status(f"✘ Erro de exportação: {error}")
            messagebox.showerror("Erro de exportação", error)

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers de UI
    # ──────────────────────────────────────────────────────────────────────────

    def _set_progress(self, value: float):
        self._progress_bar.set(min(max(value, 0.0), 1.0))

    def _set_status(self, text: str):
        self._progress_label.configure(text=text)

    def _on_close(self):
        """Libera recursos antes de fechar."""
        try:
            self._canvas_panel.cleanup()
        except Exception:
            pass
        self.destroy()
