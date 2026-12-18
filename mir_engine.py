"""
Motor de Análise Musical (MIR — Music Information Retrieval) do Rastro Sonoro.

Extrai:
- Cromagrama (Chroma CENS / STFT) para identificação de melodia e harmonia
- Tonalidade e escala (Krumhansl-Schmuckler)
- BPM (andamento rítmico)
- Perfil de sonoridade (razão harmônico/percussivo, centroide espectral, dinâmica)
- Classificação automática de versão (Acústico, Estúdio, Ao Vivo, Percussivo/Eletrônico)
- Comparação invariante a transposição de tom (12 semitons) para detecção de covers
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import soundfile as sf  # type: ignore

    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

try:
    import av as pyav  # type: ignore

    HAS_PYAV = True
except ImportError:
    HAS_PYAV = False

# Librosa/Numba pode ser ativado explicitamente com TORE_ENABLE_LIBROSA=1;
# por padrão usamos o motor rápido NumPy + SciPy + SoundFile.
HAS_LIBROSA = False
if os.environ.get("TORE_ENABLE_LIBROSA") == "1":
    try:
        import librosa  # type: ignore

        HAS_LIBROSA = True
    except ImportError:
        HAS_LIBROSA = False

from scipy import signal as sp_signal

# Perfis tonais de Krumhansl-Schmuckler (C, C#, D, D#, E, F, F#, G, G#, A, A#, B)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float32,
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float32,
)


@dataclass
class AudioDNA:
    duration_sec: float
    sample_rate: int
    bpm: float
    key_root: str
    key_scale: str
    key_label: str
    key_confidence: float
    harmonic_ratio: float
    spectral_centroid_hz: float
    dynamic_range_db: float
    version_style: str
    chroma_summary: List[float]
    chroma_frames: List[List[float]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_audio_bytes(data: bytes, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    """Carrega áudio a partir de bytes (SoundFile para WAV/FLAC/OGG, librosa opcional ou WAV nativo)."""
    if HAS_LIBROSA:
        try:
            y, sr = librosa.load(io.BytesIO(data), sr=target_sr, mono=True)
            if y.size > 0:
                return y.astype(np.float32), int(sr)
        except Exception:
            pass

    if HAS_SOUNDFILE:
        try:
            arr, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            arr = arr.mean(axis=1)
            if sr != target_sr and arr.size > 0:
                num_samples = int(round(len(arr) * target_sr / sr))
                arr = sp_signal.resample(arr, num_samples).astype(np.float32)
                sr = target_sr
            if arr.size > 0:
                return arr.astype(np.float32), int(sr)
        except Exception:
            pass

    # Decodificador rápido via ffmpeg (ideal para M4A/AAC/MP3/OGG no Linux/Render)
    if shutil.which("ffmpeg"):
        tmp_in = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tf:
                tf.write(data)
                tmp_in = tf.name
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    tmp_in,
                    "-ac",
                    "1",
                    "-ar",
                    str(target_sr),
                    "-f",
                    "wav",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout:
                with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
                    raw_pcm = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                if arr.size > 0:
                    return arr, int(target_sr)
        except Exception:
            pass
        finally:
            if tmp_in and os.path.exists(tmp_in):
                try:
                    os.remove(tmp_in)
                except OSError:
                    pass

    # Decodificador universal via PyAV/FFmpeg embutido (MP3, M4A, WEBM, MP4, AAC, OPUS, etc.)
    if HAS_PYAV:
        try:
            container = pyav.open(io.BytesIO(data))
            resampler = pyav.AudioResampler(format="fltp", layout="mono", rate=target_sr)
            chunks = []
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().flatten())
            container.close()
            if chunks:
                arr = np.concatenate(chunks).astype(np.float32)
                if arr.size > 0:
                    return arr, int(target_sr)
        except Exception:
            pass

    # Fallback nativo para WAV PCM sem depender de ffmpeg
    with wave.open(io.BytesIO(data), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Largura de amostra WAV não suportada: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr and arr.size > 0:
        num_samples = int(round(len(arr) * target_sr / sr))
        arr = sp_signal.resample(arr, num_samples).astype(np.float32)
        sr = target_sr

    return arr.astype(np.float32), int(sr)


def _compute_chroma_fallback(y: np.ndarray, sr: int, n_fft: int = 4096, hop_length: int = 1024) -> np.ndarray:
    """Calcula cromagrama (12 x T) usando apenas NumPy/SciPy quando librosa não está disponível."""
    freqs, _, Zxx = sp_signal.stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length)
    mag = np.abs(Zxx) ** 2

    # Mapeia frequências musicais (65 Hz a 2100 Hz) para as 12 classes de altura
    chroma = np.zeros((12, mag.shape[1]), dtype=np.float32)
    valid = (freqs >= 65.0) & (freqs <= 2100.0)
    valid_freqs = freqs[valid]
    valid_mag = mag[valid]

    midi_notes = 69.0 + 12.0 * np.log2(valid_freqs / 440.0)
    pitch_classes = np.mod(np.round(midi_notes).astype(int), 12)

    for idx, pc in enumerate(pitch_classes):
        chroma[pc] += valid_mag[idx]

    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    return chroma / norms


def extract_chroma(y: np.ndarray, sr: int) -> np.ndarray:
    """Extrai matriz cromática normalizada (12 x T) compactada para comparação de covers."""
    if HAS_LIBROSA:
        chroma = librosa.feature.chroma_cens(y=y, sr=sr, hop_length=1024)
    else:
        chroma = _compute_chroma_fallback(y, sr, hop_length=1024)

    # Reduz resolução temporal para no máximo ~40 frames para armazenamento rápido em SQLite
    target_frames = min(40, max(8, chroma.shape[1]))
    if chroma.shape[1] > target_frames:
        indices = np.array_split(np.arange(chroma.shape[1]), target_frames)
        chroma = np.column_stack([chroma[:, idx].mean(axis=1) for idx in indices])

    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    return (chroma / norms).astype(np.float32)


def detect_key(chroma: np.ndarray) -> Tuple[str, str, float]:
    """Detecta tonalidade e escala (Maior/Menor) pelo perfil médio de chroma."""
    mean_chroma = chroma.mean(axis=1)
    if np.allclose(mean_chroma, 0):
        return "C", "Maior", 0.0

    best_corr = -1.0
    best_root = "C"
    best_scale = "Maior"

    for shift in range(12):
        rolled = np.roll(mean_chroma, -shift)
        for profile, scale_name in ((MAJOR_PROFILE, "Maior"), (MINOR_PROFILE, "Menor")):
            corr = float(np.corrcoef(rolled, profile)[0, 1])
            if corr > best_corr:
                best_corr = corr
                best_root = NOTE_NAMES[shift]
                best_scale = scale_name

    confidence = max(0.0, min(1.0, (best_corr + 1.0) / 2.0))
    return best_root, best_scale, round(confidence, 3)


def estimate_bpm(y: np.ndarray, sr: int) -> float:
    """Estima o andamento (BPM) do áudio."""
    if HAS_LIBROSA:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        val = float(np.atleast_1d(tempo)[0])
        if val > 0:
            return round(val, 1)

    # Fallback por autocorrelação de envelope de energia
    frame_len = int(sr * 0.02)
    hop = max(1, frame_len // 2)
    if len(y) < frame_len * 4:
        return 120.0

    env = np.array(
        [np.sqrt(np.mean(y[i : i + frame_len] ** 2)) for i in range(0, len(y) - frame_len, hop)],
        dtype=np.float32,
    )
    onset = np.maximum(0.0, np.diff(env, prepend=env[0]))
    onset -= onset.mean()
    if np.allclose(onset, 0):
        return 120.0

    corr = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]
    fps = sr / hop
    min_lag = max(1, int(fps * 60.0 / 200.0))
    max_lag = min(len(corr) - 1, int(fps * 60.0 / 50.0))
    if max_lag <= min_lag:
        return 120.0

    best_lag = min_lag + int(np.argmax(corr[min_lag : max_lag + 1]))
    bpm = 60.0 * fps / best_lag
    return round(float(bpm), 1)


def analyze_sonority(y: np.ndarray, sr: int) -> Tuple[float, float, float, str]:
    """
    Analisa sonoridade (razão harmônica/percussiva, brilho espectral e dinâmica)
    e classifica o estilo da gravação.
    """
    if HAS_LIBROSA:
        y_harm, y_perc = librosa.effects.hpss(y)
        e_harm = float(np.sum(y_harm ** 2))
        e_perc = float(np.sum(y_perc ** 2))
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    else:
        freqs, _, Zxx = sp_signal.stft(y, fs=sr, nperseg=2048, noverlap=1024)
        mag = np.abs(Zxx)
        # Suavização temporal destaca componente harmônica; mediana em frequência destaca percussiva
        harm_mag = sp_signal.medfilt(mag, kernel_size=(1, 9))
        perc_mag = sp_signal.medfilt(mag, kernel_size=(9, 1))
        e_harm = float(np.sum(harm_mag ** 2))
        e_perc = float(np.sum(perc_mag ** 2))
        mag_sum = np.sum(mag, axis=0) + 1e-8
        centroid = float(np.mean(np.sum(freqs[:, None] * mag, axis=0) / mag_sum))

    harmonic_ratio = e_harm / (e_harm + e_perc + 1e-8)

    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    peak = float(np.max(np.abs(y)) + 1e-12)
    dynamic_range_db = round(20.0 * float(np.log10(peak / rms)), 2)

    if harmonic_ratio >= 0.72 and centroid < 2200:
        version_style = "Acústico / Voz e Instrumento"
    elif harmonic_ratio < 0.45:
        version_style = "Eletrônico / Percussivo"
    elif dynamic_range_db > 14.0:
        version_style = "Ao Vivo / Gravação Orgânica"
    else:
        version_style = "Estúdio / Banda Completa"

    return (
        round(harmonic_ratio, 3),
        round(centroid, 1),
        dynamic_range_db,
        version_style,
    )


def extract_audio_dna(data: bytes) -> AudioDNA:
    """Pipeline completo: extrai DNA musical de bytes de áudio."""
    y, sr = load_audio_bytes(data, target_sr=22050)
    if y.size == 0:
        raise ValueError("Áudio vazio ou ilegível.")

    # Normaliza amplitude
    max_abs = float(np.max(np.abs(y)))
    if max_abs > 0:
        y = y / max_abs

    duration_sec = round(float(len(y)) / sr, 2)
    chroma = extract_chroma(y, sr)
    key_root, key_scale, key_conf = detect_key(chroma)
    bpm = estimate_bpm(y, sr)
    harm_ratio, centroid, dyn_db, style = analyze_sonority(y, sr)

    return AudioDNA(
        duration_sec=duration_sec,
        sample_rate=sr,
        bpm=bpm,
        key_root=key_root,
        key_scale=key_scale,
        key_label=f"{key_root} {key_scale}",
        key_confidence=key_conf,
        harmonic_ratio=harm_ratio,
        spectral_centroid_hz=centroid,
        dynamic_range_db=dyn_db,
        version_style=style,
        chroma_summary=[round(float(v), 4) for v in chroma.mean(axis=1)],
        chroma_frames=[[round(float(x), 4) for x in row] for row in chroma.tolist()],
    )


def _cosine_sequence_similarity(q: np.ndarray, r: np.ndarray) -> float:
    """Calcula similaridade média alinhando sub-sequências por correlação deslizante."""
    # Garante q como sequência menor ou igual a r
    if q.shape[1] > r.shape[1]:
        q, r = r, q

    len_q = q.shape[1]
    len_r = r.shape[1]
    if len_q == 0 or len_r == 0:
        return 0.0

    best = 0.0
    for start in range(0, len_r - len_q + 1):
        window = r[:, start : start + len_q]
        sim = float(np.mean(np.sum(q * window, axis=0)))
        if sim > best:
            best = sim
    return best


def compare_chroma_cover(
    query_frames: List[List[float]],
    ref_frames: List[List[float]],
) -> Tuple[float, int]:
    """
    Compara duas matrizes de chroma testando todas as 12 transposições de semitom.
    Retorna (similaridade_0_a_100, deslocamento_de_semitons).
    """
    q = np.array(query_frames, dtype=np.float32)
    r = np.array(ref_frames, dtype=np.float32)

    best_score = -1.0
    best_shift = 0
    for shift in range(12):
        q_shifted = np.roll(q, shift, axis=0)
        score = _cosine_sequence_similarity(q_shifted, r)
        if score > best_score:
            best_score = score
            best_shift = shift

    # Converte deslocamento para intervalo mínimo (-5 a +6 semitons)
    if best_shift > 6:
        best_shift -= 12

    pct = max(0.0, min(100.0, round(best_score * 100.0, 1)))
    return pct, best_shift
