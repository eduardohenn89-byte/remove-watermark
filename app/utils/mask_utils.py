"""
mask_utils.py — operações morfológicas sobre máscaras binárias.
"""
import cv2
import numpy as np


def dilate_mask(mask: np.ndarray, pixels: int = 5) -> np.ndarray:
    """Dilata a máscara para cobrir bordas da marca d'água."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pixels * 2 + 1, pixels * 2 + 1))
    return cv2.dilate(mask, kernel, iterations=1)


def erode_mask(mask: np.ndarray, pixels: int = 2) -> np.ndarray:
    """Erode a máscara (útil para refinar bordas)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pixels * 2 + 1, pixels * 2 + 1))
    return cv2.erode(mask, kernel, iterations=1)


def smooth_mask_edges(mask: np.ndarray, blur_radius: int = 3) -> np.ndarray:
    """Suaviza as bordas da máscara com blur gaussiano e re-binariza."""
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (blur_radius * 2 + 1, blur_radius * 2 + 1), 0)
    _, result = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
    return result.astype(np.uint8)


def create_empty_mask(width: int, height: int) -> np.ndarray:
    """Cria máscara vazia (tudo preto = sem marcação)."""
    return np.zeros((height, width), dtype=np.uint8)


def draw_brush_stroke(mask: np.ndarray, x: int, y: int, radius: int) -> np.ndarray:
    """Pinta um círculo na máscara (simula pincel/lápis)."""
    cv2.circle(mask, (x, y), radius, 255, -1)
    return mask


def scale_mask_to_video(mask_display: np.ndarray, video_w: int, video_h: int) -> np.ndarray:
    """Escala a máscara do espaço de display para o espaço do vídeo original."""
    return cv2.resize(mask_display, (video_w, video_h), interpolation=cv2.INTER_NEAREST)


def overlay_mask_on_frame(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Retorna frame com overlay vermelho semitransparente nas regiões mascaradas."""
    overlay = frame_bgr.copy()
    red_layer = np.zeros_like(frame_bgr)
    red_layer[:, :, 2] = 255  # canal vermelho
    mask_bool = mask > 127
    overlay[mask_bool] = (
        (1 - alpha) * frame_bgr[mask_bool] + alpha * red_layer[mask_bool]
    ).astype(np.uint8)
    return overlay
