"""
Captura digital direta do áudio reproduzido no Windows (WASAPI Loopback).

Motor principal: `soundcard` (COM/IMMDevice nativo do Windows, sem depender de PortAudio).
Fallback: `pyaudiowpatch` com leitura síncrona `stream.read()`.
Roda em thread dedicada com `CoInitializeEx(COINIT_MULTITHREADED)` para não conflitar
com o COM STA do pywebview/WebView2.
"""

from __future__ import annotations

import ctypes
import io
import threading
import time
import wave
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import soundcard as sc  # type: ignore

    HAS_SOUNDCARD = True
except ImportError:
    HAS_SOUNDCARD = False

try:
    import pyaudiowpatch as pyaudio  # type: ignore

    HAS_PYAUDIO_WP = True
except ImportError:
    HAS_PYAUDIO_WP = False

HAS_SYSTEM_AUDIO = HAS_SOUNDCARD or HAS_PYAUDIO_WP


def _run_in_mta_thread(fn):
    """Executa função de áudio WASAPI em uma thread limpa com COM MTA."""
    result: Dict[str, Any] = {}

    def _worker():
        com_inited = False
        try:
            ctypes.windll.ole32.CoInitializeEx(0, 0)  # COINIT_MULTITHREADED
            com_inited = True
        except Exception:
            pass
        try:
            result["value"] = fn()
        except Exception as exc:
            result["error"] = exc
        finally:
            if com_inited:
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _encode_wav_mono(mono_f32: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(mono_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def check_system_audio_available() -> Dict[str, Any]:
    if not HAS_SYSTEM_AUDIO:
        return {"available": False, "device": None}

    def _check() -> Dict[str, Any]:
        if HAS_SOUNDCARD:
            try:
                spk = sc.default_speaker()
                if spk is not None:
                    return {"available": True, "device": f"{spk.name} [Loopback]"}
            except Exception:
                pass
        if HAS_PYAUDIO_WP:
            p = pyaudio.PyAudio()
            try:
                dev = p.get_default_wasapi_loopback()
                if dev:
                    return {"available": True, "device": dev.get("name")}
            except Exception:
                pass
            finally:
                p.terminate()
        return {"available": False, "device": None}

    try:
        return _run_in_mta_thread(_check)
    except Exception:
        return {"available": False, "device": None}


def _record_via_soundcard(duration_sec: float) -> Dict[str, Any]:
    spk = sc.default_speaker()
    if spk is None:
        raise RuntimeError("Nenhum alto-falante padrão encontrado no Windows.")

    mic = sc.get_microphone(id=str(spk.name), include_loopback=True)
    sample_rate = 48000
    total_frames = int(sample_rate * duration_sec)
    chunk_frames = int(sample_rate * 0.25)
    parts: List[np.ndarray] = []

    with mic.recorder(samplerate=sample_rate, channels=1, blocksize=chunk_frames) as rec:
        captured = 0
        while captured < total_frames:
            need = min(chunk_frames, total_frames - captured)
            block = rec.record(numframes=need)
            parts.append(np.asarray(block, dtype=np.float32).reshape(-1))
            captured += need

    mono = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    wav_bytes = _encode_wav_mono(mono, sample_rate) if mono.size else b""
    return {
        "wav_bytes": wav_bytes,
        "peak": round(peak, 5),
        "silent": peak < 0.002,
        "device_name": f"{mic.name} [Loopback]",
        "sample_rate": sample_rate,
    }


def _record_via_pyaudio(duration_sec: float) -> Dict[str, Any]:
    p = pyaudio.PyAudio()
    stream = None
    try:
        candidates: List[Dict[str, Any]] = []
        try:
            candidates.append(p.get_default_wasapi_loopback())
        except Exception:
            pass
        for dev in p.get_loopback_device_info_generator():
            if not any(c.get("index") == dev.get("index") for c in candidates):
                candidates.append(dev)

        last_err: Optional[Exception] = None
        for dev in candidates:
            channels = max(1, int(dev.get("maxInputChannels", 2)))
            sample_rate = int(dev.get("defaultSampleRate", 48000))
            frames_per_buffer = 1024
            try:
                stream = p.open(
                    format=pyaudio.paInt16,
                    channels=channels,
                    rate=sample_rate,
                    input=True,
                    input_device_index=int(dev["index"]),
                    frames_per_buffer=frames_per_buffer,
                )
                chunks: List[bytes] = []
                deadline = time.monotonic() + duration_sec
                while time.monotonic() < deadline:
                    chunks.append(stream.read(frames_per_buffer, exception_on_overflow=False))
                stream.stop_stream()
                stream.close()
                stream = None

                raw_pcm = b"".join(chunks)
                arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                if channels > 1:
                    usable = (arr.size // channels) * channels
                    mono = arr[:usable].reshape(-1, channels).mean(axis=1)
                else:
                    mono = arr
                peak = float(np.max(np.abs(mono))) if mono.size else 0.0
                return {
                    "wav_bytes": _encode_wav_mono(mono, sample_rate) if mono.size else b"",
                    "peak": round(peak, 5),
                    "silent": peak < 0.002,
                    "device_name": dev.get("name", ""),
                    "sample_rate": sample_rate,
                }
            except Exception as exc:
                last_err = exc
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                    stream = None
                continue

        raise RuntimeError(f"Não foi possível abrir o dispositivo de áudio do Windows: {last_err}")
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        p.terminate()


def record_system_audio_wav(duration_sec: float = 12.0) -> Dict[str, Any]:
    """Grava o áudio digital que está tocando no Windows via WASAPI Loopback."""
    if not HAS_SYSTEM_AUDIO:
        raise RuntimeError("Captura de áudio do sistema indisponível neste ambiente.")

    dur = max(2.0, min(20.0, float(duration_sec)))

    def _run() -> Dict[str, Any]:
        errors: List[str] = []
        if HAS_SOUNDCARD:
            try:
                return _record_via_soundcard(dur)
            except Exception as exc:
                errors.append(f"soundcard: {exc}")
        if HAS_PYAUDIO_WP:
            try:
                return _record_via_pyaudio(dur)
            except Exception as exc:
                errors.append(f"pyaudiowpatch: {exc}")
        raise RuntimeError(" | ".join(errors) or "Falha ao capturar áudio do sistema.")

    return _run_in_mta_thread(_run)
