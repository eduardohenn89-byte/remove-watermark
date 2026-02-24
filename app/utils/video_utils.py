"""
video_utils.py — helpers para leitura de vídeos com OpenCV.
"""
import cv2
import numpy as np
from PIL import Image


def get_video_info(video_path: str) -> dict:
    """Retorna metadados básicos do vídeo."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Não foi possível abrir o vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    cap.release()

    return {
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "duration": duration,
    }


def extract_preview_frame(video_path: str, frame_index: int = 0) -> np.ndarray:
    """Extrai um frame específico do vídeo como array BGR."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Não foi possível abrir o vídeo: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError(f"Não foi possível ler o frame {frame_index}.")
    return frame  # BGR


def frame_to_pil(frame_bgr: np.ndarray) -> Image.Image:
    """Converte frame OpenCV (BGR) para imagem PIL (RGB)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def pil_to_frame(image: Image.Image) -> np.ndarray:
    """Converte imagem PIL para frame OpenCV (BGR)."""
    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def resize_frame_for_display(frame_bgr: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Redimensiona frame mantendo proporção para caber na área de display."""
    h, w = frame_bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA), scale
    return frame_bgr.copy(), 1.0
