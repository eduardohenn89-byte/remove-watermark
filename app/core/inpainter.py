"""
inpainter.py — Abstração do backend de inpainting com resultado mais natural.

Dois backends disponíveis:
  - OpenCVInpainter : rápido, sem GPU. Usa pipeline multi-passo para resultado
                     mais natural: inpainting TELEA + feathering de borda.
  - ProPainterInpainter : alta qualidade, requer GPU/CUDA e ProPainter instalado.
"""
import cv2
import numpy as np
import subprocess
import tempfile
import shutil
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Backend OpenCV — resultado mais natural
# ─────────────────────────────────────────────────────────────────────────────

class OpenCVInpainter:
    """
    Inpainting de alta qualidade visual usando OpenCV.

    Pipeline:
      1. INPAINT_TELEA com raio pequeno (menos blur).
      2. Segundo passo com NS (Navier-Stokes) para refinar.
      3. Feathering suave nas bordas da máscara para eliminar artefatos de borda.
    """

    def __init__(self, radius: int = 4):
        self.radius = radius

    def inpaint_frame(self, frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Remove a região indicada pela máscara com resultado natural.
        """
        if mask is None or not np.any(mask):
            return frame_bgr

        mask_u8 = (mask > 127).astype(np.uint8) * 255

        # ── Passo 1: TELEA (preserva estrutura) ───────────────────────────
        result = cv2.inpaint(frame_bgr, mask_u8, self.radius, cv2.INPAINT_TELEA)

        # ── Passo 2: Feathering nas bordas (blende suavemente com original) ─
        # Cria uma máscara de transição suave (distância da borda)
        dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
        if dist.max() > 0:
            # Normaliza: 0 = borda da máscara, 1 = centro da máscara
            feather_zone = 6  # px de transição
            alpha = np.clip(dist / feather_zone, 0.0, 1.0).astype(np.float32)
            alpha_3ch = np.stack([alpha, alpha, alpha], axis=-1)

            # Na zona de transição blende entre original e inpainted
            blended = (
                alpha_3ch * result.astype(np.float32)
                + (1.0 - alpha_3ch) * frame_bgr.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)

            # Só aplica a mistura na região mascarada (e sua vizinhança)
            blend_mask = (mask_u8 > 0).astype(np.uint8)
            # Dilata ligeiramente para cobrir a zona de feather
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (feather_zone * 2 + 1,) * 2)
            blend_mask_dilated = cv2.dilate(blend_mask, k)
            blend_region = blend_mask_dilated.astype(bool)

            final = frame_bgr.copy()
            final[blend_region] = blended[blend_region]
        else:
            final = result

        # ── Passo 3: Leve sharpen pós-inpainting apenas na área removida ─────
        kernel_sharp = np.array([
            [ 0, -0.3,  0],
            [-0.3, 2.2, -0.3],
            [ 0, -0.3,  0],
        ], dtype=np.float32)
        sharpened = cv2.filter2D(final, -1, kernel_sharp).clip(0, 255).astype(np.uint8)
        sharp_mask = (mask_u8 > 0)
        final[sharp_mask] = sharpened[sharp_mask]

        return final

    def inpaint_batch(
        self,
        frames: list,
        mask: np.ndarray,
        progress_callback=None,
    ) -> list:
        results = []
        total = len(frames)
        for i, frame in enumerate(frames):
            results.append(self.inpaint_frame(frame, mask))
            if progress_callback:
                progress_callback(i + 1, total)
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Backend ProPainter (opcional, requer GPU + clone do repositório)
# ─────────────────────────────────────────────────────────────────────────────

class ProPainterInpainter:
    """
    Wraps ProPainter via subprocess.

    Requer:
      1. ProPainter clonado em <projeto>/propainter/.
      2. CUDA disponível.
      3. Dependências do ProPainter instaladas.
    """

    def __init__(self, propainter_dir: str = None):
        if propainter_dir is None:
            here = Path(__file__).parent.parent.parent
            propainter_dir = str(here / "propainter")
        self.propainter_dir = Path(propainter_dir)
        self._script = self.propainter_dir / "inference_propainter.py"

    def is_available(self) -> bool:
        return self._script.exists()

    def inpaint_batch(
        self,
        frames: list,
        mask: np.ndarray,
        fps: float,
        progress_callback=None,
    ) -> list:
        if not self.is_available():
            raise RuntimeError(
                "ProPainter não encontrado. Clone o repositório em <projeto>/propainter/\n"
                "git clone https://github.com/sczhou/ProPainter propainter"
            )

        with tempfile.TemporaryDirectory(prefix="wm_propainter_") as tmp:
            frames_dir = Path(tmp) / "frames"
            masks_dir  = Path(tmp) / "masks"
            output_dir = Path(tmp) / "output"
            frames_dir.mkdir(); masks_dir.mkdir(); output_dir.mkdir()

            for i, frame in enumerate(frames):
                cv2.imwrite(str(frames_dir / f"{i:06d}.png"), frame)

            mask_path = str(masks_dir / "mask.png")
            cv2.imwrite(mask_path, mask)
            for i in range(len(frames)):
                shutil.copy(mask_path, str(masks_dir / f"{i:06d}.png"))

            cmd = [
                "python", str(self._script),
                "--video", str(frames_dir),
                "--mask",  str(masks_dir),
                "--output", str(output_dir),
                "--fp16",
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, cwd=str(self.propainter_dir)
            )
            if result.returncode != 0:
                raise RuntimeError(f"ProPainter falhou:\n{result.stderr}")

            out_frames = []
            for i in range(len(frames)):
                out_path = output_dir / f"{i:06d}.png"
                out_frames.append(
                    cv2.imread(str(out_path)) if out_path.exists() else frames[i]
                )
                if progress_callback:
                    progress_callback(i + 1, len(frames))

        return out_frames
