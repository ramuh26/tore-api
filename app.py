"""
API FastAPI e servidor do PWA Rastro Sonoro.

Expõe endpoints para:
- Identificação de áudio por DNA musical (melodia/chroma, tom, BPM, sonoridade e covers)
- Indexação de novas músicas (mainstream ou underground)
- Busca FTS5 local e consulta aberta ao MusicBrainz
- Entrega dos arquivos estáticos do PWA (frontend/)
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from db import add_recording, init_db, match_audio_dna, search_catalog
from mir_engine import HAS_LIBROSA, extract_audio_dna
from musicbrainz_client import search_musicbrainz_works
from recognition_engine import (
    HAS_SHAZAMIO,
    HAS_SR,
    identify_global_and_lyrics,
    search_lrclib_by_text,
)
from system_audio import (
    check_system_audio_available,
    record_system_audio_wav,
)


def _resolve_frontend_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "frontend"
    return Path(__file__).resolve().parent.parent / "frontend"


FRONTEND_DIR = _resolve_frontend_dir()

app = FastAPI(
    title="Toré API",
    description="Identificação musical por melodia, tom, BPM, sonoridade e detecção de covers (mainstream e underground).",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    sys_audio = check_system_audio_available()
    return {
        "status": "ok",
        "service": "Toré",
        "librosa_enabled": HAS_LIBROSA,
        "lyrics_stt_enabled": HAS_SR,
        "global_audio_enabled": HAS_SHAZAMIO,
        "system_audio_enabled": sys_audio["available"],
        "system_audio_device": sys_audio["device"],
    }


@app.get("/api/network-info")
def network_info() -> Dict[str, Any]:
    ip = "127.0.0.1"
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
    except OSError:
        pass
    finally:
        sock.close()
    return {"local_ip": ip, "network_url": f"http://{ip}:8000"}


def _identify_raw_bytes(raw: bytes, online: bool = True, capture_source: str = "Arquivo / Microfone") -> Dict[str, Any]:
    try:
        dna = extract_audio_dna(raw)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Não foi possível decodificar o áudio enviado: {exc}",
        ) from exc

    local_matches = match_audio_dna(
        query_chroma=dna.chroma_frames,
        query_bpm=dna.bpm,
        query_harmonic_ratio=dna.harmonic_ratio,
        top_k=5,
        min_similarity=78.0,
    )

    global_info: Dict[str, Any] = {
        "heard_lyrics": "",
        "lyrics_language": None,
        "lyrics_status": "skipped",
        "global_matches": [],
        "related_versions": [],
    }
    if online:
        global_info = identify_global_and_lyrics(raw, version_style=dna.version_style)

    combined_matches = global_info["global_matches"] + local_matches
    combined_matches.sort(key=lambda x: x.get("similarity", 0), reverse=True)

    # Auto-indexação automática: o próprio Toré aprende e salva o DNA musical
    # das músicas e covers identificados (sem o usuário precisar indexar manualmente)
    if combined_matches and combined_matches[0].get("similarity", 0) >= 75.0:
        top = combined_matches[0]
        if top.get("source") != "Índice Local (Melodia/Cover)" and top.get("title"):
            try:
                add_recording(
                    title=top["title"],
                    original_artist=top.get("original_artist") or top.get("artist") or "Desconhecido",
                    artist=top.get("artist") or "Desconhecido",
                    version_label=top.get("version_label") or dna.version_style,
                    version_style=dna.version_style,
                    scene_tier=top.get("scene_tier") or "mainstream",
                    genre=top.get("genre") or "Auto-indexado",
                    bpm=dna.bpm,
                    key_label=dna.key_label,
                    harmonic_ratio=dna.harmonic_ratio,
                    spectral_centroid_hz=dna.spectral_centroid_hz,
                    chroma_frames=dna.chroma_frames,
                    source=f"auto:{top.get('source', 'web')}",
                )
            except Exception:
                pass

    return {
        "capture_source": capture_source,
        "dna": {
            "duration_sec": dna.duration_sec,
            "bpm": dna.bpm,
            "key_label": dna.key_label,
            "key_confidence": dna.key_confidence,
            "harmonic_ratio": dna.harmonic_ratio,
            "spectral_centroid_hz": dna.spectral_centroid_hz,
            "dynamic_range_db": dna.dynamic_range_db,
            "version_style": dna.version_style,
            "chroma_summary": dna.chroma_summary,
        },
        "heard_lyrics": global_info["heard_lyrics"],
        "lyrics_language": global_info["lyrics_language"],
        "lyrics_status": global_info["lyrics_status"],
        "matches": combined_matches[:8],
        "related_versions": global_info["related_versions"],
    }


@app.post("/api/identify")
def identify_audio(
    file: UploadFile = File(...),
    online: bool = True,
) -> Dict[str, Any]:
    raw = file.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Arquivo de áudio vazio.")
    return _identify_raw_bytes(raw, online=online, capture_source=file.filename or "Microfone")


@app.post("/api/listen-system")
def listen_system_audio(
    duration: float = 12.0,
    online: bool = True,
) -> Dict[str, Any]:
    """Captura o áudio que está tocando no Windows (WASAPI Loopback) e identifica."""
    try:
        cap = record_system_audio_wav(duration_sec=duration)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if cap["silent"] or not cap["wav_bytes"]:
        raise HTTPException(
            status_code=422,
            detail="Nenhum som detectado saindo do computador. Dê play na música no PC ou mude para MICROFONE.",
        )

    return _identify_raw_bytes(
        cap["wav_bytes"],
        online=online,
        capture_source=f"Áudio do PC ({cap['device_name']})",
    )


@app.get("/api/search-lyrics")
def search_lyrics(q: str = "") -> Dict[str, Any]:
    return {"items": search_lrclib_by_text(q, limit=8)}


@app.post("/api/index-track")
def index_track(
    file: UploadFile = File(...),
    title: str = Form(...),
    artist: str = Form(...),
    original_artist: str = Form(""),
    version_label: str = Form("Versão Independente"),
    scene_tier: str = Form("underground"),
    genre: str = Form("Independente"),
) -> Dict[str, Any]:
    raw = file.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Arquivo de áudio vazio.")

    try:
        dna = extract_audio_dna(raw)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Não foi possível extrair o DNA musical do arquivo: {exc}",
        ) from exc

    rec_id = add_recording(
        title=title.strip(),
        original_artist=(original_artist or artist).strip(),
        artist=artist.strip(),
        version_label=version_label.strip(),
        version_style=dna.version_style,
        scene_tier=scene_tier.strip().lower(),
        genre=genre.strip(),
        bpm=dna.bpm,
        key_label=dna.key_label,
        harmonic_ratio=dna.harmonic_ratio,
        spectral_centroid_hz=dna.spectral_centroid_hz,
        chroma_frames=dna.chroma_frames,
        source="local-upload",
    )

    return {
        "status": "indexed",
        "recording_id": rec_id,
        "dna": {
            "bpm": dna.bpm,
            "key_label": dna.key_label,
            "version_style": dna.version_style,
            "harmonic_ratio": dna.harmonic_ratio,
        },
    }


@app.get("/api/catalog")
def get_catalog(q: str = "", limit: int = 20) -> Dict[str, Any]:
    return {"items": search_catalog(query=q, limit=limit)}


@app.get("/api/musicbrainz")
async def query_musicbrainz(q: str = "") -> Dict[str, Any]:
    return {"items": await search_musicbrainz_works(query=q)}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend não encontrado.")
    return FileResponse(str(index_file))


@app.get("/manifest.json")
def serve_manifest() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "manifest.json"))


@app.get("/sw.js")
def serve_sw() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "sw.js"), media_type="application/javascript")
