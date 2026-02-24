"""
detector.py — Geração de máscaras para remoção de marca d'água.

Dois modos disponíveis:
  1. Manual (pincel): a máscara é construída pela GUI frame a frame via draw_brush_stroke().
  2. Automático: heurística analisa o primeiro frame e detecta regiões com
     características típicas de marcas d'água (alta luminância, semitransparência).
"""
import cv2
import numpy as np

from app.utils.mask_utils import dilate_mask, smooth_mask_edges


class WatermarkDetector:
    def __init__(self, video_width: int, video_height: int):
        self.video_width = video_width
        self.video_height = video_height
        # Máscara acumulada em coordenadas do vídeo original
        self._mask = np.zeros((video_height, video_width), dtype=np.uint8)

    # ------------------------------------------------------------------
    # Modo manual (pincel)
    # ------------------------------------------------------------------

    def set_manual_mask(self, mask: np.ndarray):
        """Define a máscara manualmente (já no espaço do vídeo)."""
        assert mask.shape == (self.video_height, self.video_width), \
            "A máscara deve ter o mesmo tamanho do vídeo."
        self._mask = mask.copy()

    def get_mask(self) -> np.ndarray:
        """Retorna a máscara atual (espaço do vídeo)."""
        return self._mask.copy()

    def clear_mask(self):
        """Limpa a máscara."""
        self._mask = np.zeros((self.video_height, self.video_width), dtype=np.uint8)

    # ------------------------------------------------------------------
    # Modo automático
    # ------------------------------------------------------------------

    def auto_detect(self, frame_bgr: np.ndarray, dilation_px: int = 8) -> np.ndarray:
        """
        Detecta automaticamente regiões com alta probabilidade de serem marcas d'água
        em um frame BGR.

        Estratégia combinada:
        1. Regiões muito claras (quase brancas) em imagens escuras → texto/logo de marca d'água.
        2. Regiões com saturação muito baixa + luminosidade alta → overlays brancos.
        3. Conectividade: remove blobs muito grandes (provavelmente conteúdo real).

        A máscara resultante é armazenada internamente.
        """
        h, w = frame_bgr.shape[:2]

        # --- Canal de luminosidade (HSV Value) ---
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)

        # --- Detecção de overlays brancos/cinza claros semitransparentes ---
        # Alta luminância + baixa saturação = típico de marca de IA
        bright_mask = (val > 200).astype(np.uint8) * 255
        low_sat_mask = (sat < 50).astype(np.uint8) * 255
        white_overlay = cv2.bitwise_and(bright_mask, low_sat_mask)

        # --- Detecção de bordas nítidas em regiões muito claras (texto) ---
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        # Expande bordas para incluir a área interna do texto
        edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        thick_edges = cv2.dilate(edges, edge_kernel, iterations=2)
        text_region = cv2.bitwise_and(bright_mask, thick_edges)

        # --- Combina ambas as detecções ---
        combined = cv2.bitwise_or(white_overlay, text_region)

        # --- Remove blobs muito grandes (> 20% da área do frame = conteúdo real) ---
        max_blob_area = h * w * 0.20
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
        filtered = np.zeros_like(combined)
        for label_id in range(1, num_labels):
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area < max_blob_area:
                filtered[labels == label_id] = 255

        # --- Dilata para cobrir bordas e suaviza ---
        result = dilate_mask(filtered, dilation_px)
        result = smooth_mask_edges(result, blur_radius=3)

        self._mask = result
        return result
