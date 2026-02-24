"""
pipeline.py — Orquestra detecção + inpainting frame a frame.

Responsável por:
  1. Ler todos os frames do vídeo.
  2. Aplicar inpainting em cada frame usando a máscara fornecida.
  3. Reportar progresso via callback.
  4. Retornar a lista de frames processados + metadados do vídeo.
"""
import cv2
import numpy as np
from pathlib import Path

from app.core.inpainter import OpenCVInpainter, ProPainterInpainter
from app.utils.video_utils import get_video_info


class WatermarkRemovalPipeline:
    """
    Pipeline principal de remoção de marca d'água.

    Usage:
        pipeline = WatermarkRemovalPipeline(video_path, mask, backend="opencv", radius=7)
        pipeline.run(progress_callback=my_fn)
        frames = pipeline.processed_frames
        info   = pipeline.video_info
    """

    BACKENDS = ("opencv", "propainter")

    def __init__(
        self,
        video_path: str,
        mask: np.ndarray,
        backend: str = "opencv",
        inpaint_radius: int = 7,
        propainter_dir: str = None,
    ):
        if backend not in self.BACKENDS:
            raise ValueError(f"Backend inválido: {backend}. Opções: {self.BACKENDS}")

        self.video_path = video_path
        self.mask = mask
        self.backend = backend
        self.inpaint_radius = inpaint_radius
        self.propainter_dir = propainter_dir

        self.processed_frames: list = []
        self.original_frames: list = []   # frames originais (para toggle)
        self.video_info: dict = {}
        self._cancelled = False

    def cancel(self):
        """Sinaliza cancelamento do processamento."""
        self._cancelled = True

    def run(self, progress_callback=None):
        """
        Executa o pipeline completo.

        Args:
            progress_callback: callable(current_frame: int, total_frames: int)
        """
        self._cancelled = False
        self.video_info = get_video_info(self.video_path)
        total = self.video_info["total_frames"]

        # ── Leitura de todos os frames ──────────────────────────────────────
        frames = self._read_all_frames(total, progress_callback)
        self.original_frames = list(frames)  # cópia para o toggle
        if self._cancelled:
            return

        # ── Inpainting ──────────────────────────────────────────────────────
        if self.backend == "opencv":
            inpainter = OpenCVInpainter(radius=self.inpaint_radius)

            def _inpaint_progress(cur, tot):
                if progress_callback:
                    # Fase 2 ocupa a segunda metade do progresso
                    progress_callback(total + cur, total * 2)

            self.processed_frames = inpainter.inpaint_batch(
                frames, self.mask, progress_callback=_inpaint_progress
            )
        else:
            inpainter = ProPainterInpainter(propainter_dir=self.propainter_dir)

            def _pp_progress(cur, tot):
                if progress_callback:
                    progress_callback(total + cur, total * 2)

            self.processed_frames = inpainter.inpaint_batch(
                frames,
                self.mask,
                fps=self.video_info["fps"],
                progress_callback=_pp_progress,
            )

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _read_all_frames(self, total: int, progress_callback) -> list:
        """Lê todos os frames do vídeo e atualiza progresso (primeira metade)."""
        cap = cv2.VideoCapture(self.video_path)
        frames = []
        i = 0
        while True:
            if self._cancelled:
                cap.release()
                return frames
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            i += 1
            if progress_callback:
                # Fase 1: leitura ocupa a primeira metade do progresso total
                progress_callback(i, total * 2)
        cap.release()
        return frames
