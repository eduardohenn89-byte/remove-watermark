"""
exporter.py — Monta frames processados de volta em arquivo MP4 com áudio.

Usa moviepy para:
  1. Criar um clipe de vídeo a partir dos frames processados.
  2. Extrair áudio do vídeo original.
  3. Combinar e exportar em MP4 (H.264 + AAC).
"""
import os
import tempfile
import numpy as np
import cv2
from pathlib import Path


class VideoExporter:
    """
    Exporta frames processados para um arquivo MP4 preservando o áudio original.
    """

    @staticmethod
    def export(
        processed_frames: list,
        video_info: dict,
        original_video_path: str,
        output_path: str,
        progress_callback=None,
    ):
        """
        Args:
            processed_frames    : lista de np.ndarray BGR.
            video_info          : dict com 'fps', 'width', 'height'.
            original_video_path : caminho do vídeo original (para extrair áudio).
            output_path         : caminho de saída (.mp4).
            progress_callback   : callable(step: str) para feedback na GUI.
        """
        if not processed_frames:
            raise ValueError("Nenhum frame processado para exportar.")

        fps = video_info.get("fps", 30.0)
        width = video_info.get("width", processed_frames[0].shape[1])
        height = video_info.get("height", processed_frames[0].shape[0])

        output_path = str(output_path)
        if not output_path.lower().endswith(".mp4"):
            output_path += ".mp4"

        # ── Monta vídeo com frames processados ────────────────────────────
        if progress_callback:
            progress_callback("Montando vídeo com frames processados…")

        tmp_video = output_path.replace(".mp4", "_tmp_noaudio.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_video, fourcc, fps, (width, height))
        for frame in processed_frames:
            # Garante dimensões corretas
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
        writer.release()

        # ── Combina com áudio via ffmpeg ──────────────────────────────────
        if progress_callback:
            progress_callback("Adicionando áudio original…")

        VideoExporter._mux_audio(
            video_no_audio=tmp_video,
            original_video=original_video_path,
            output=output_path,
        )

        # Limpa arquivo temporário
        try:
            os.remove(tmp_video)
        except OSError:
            pass

        if progress_callback:
            progress_callback(f"Exportado com sucesso: {output_path}")

        return output_path

    @staticmethod
    def _mux_audio(video_no_audio: str, original_video: str, output: str):
        """
        Combina o vídeo sem áudio com o áudio do vídeo original usando ffmpeg.
        """
        import subprocess
        import shutil

        ffmpeg_path = shutil.which("ffmpeg")
        if ffmpeg_path is None:
            # Tenta encontrar ffmpeg empacotado pelo imageio-ffmpeg
            try:
                import imageio_ffmpeg
                ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                pass

        if ffmpeg_path is None:
            # Sem áudio: apenas renomeia o arquivo temporário
            import shutil as _shutil
            _shutil.copy(video_no_audio, output)
            return

        cmd = [
            ffmpeg_path,
            "-y",                          # sobrescreve sem perguntar
            "-i", video_no_audio,          # vídeo processado (sem áudio)
            "-i", original_video,          # vídeo original (áudio)
            "-c:v", "copy",                # mantém stream de vídeo
            "-c:a", "aac",                 # codifica áudio em AAC
            "-shortest",                   # corta no menor clipe
            "-map", "0:v:0",               # vídeo vem do primeiro input
            "-map", "1:a:0?",              # áudio vem do segundo (opcional)
            output,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            # Sem áudio: fallback para só vídeo
            import shutil as _shutil
            _shutil.copy(video_no_audio, output)
