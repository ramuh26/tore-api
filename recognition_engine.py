"""
Motor Multi-Camadas de Identificação Musical, Covers e Web (YouTube/SoundCloud) do Toré.

Fluxo validado em covers reais:
1. Reconhecimento acústico mundial (shazamio sobre o WAV original intacto)
2. Transcrição de canto com Whisper (faster-whisper via array NumPy 16kHz, sem PyAV, vad_filter=False)
3. Busca em janelas deslizantes de letra no YouTube (yt-dlp) + validação cruzada de letra no LRCLIB
4. Descoberta de covers, versões acústicas e artistas underground no YouTube, SoundCloud e Deezer
"""

from __future__ import annotations

import asyncio
import difflib
import io
import os
import re
import tempfile
import unicodedata
import wave
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from scipy.signal import butter, filtfilt

from mir_engine import load_audio_bytes

try:
    import speech_recognition as sr_lib  # type: ignore

    HAS_SR = True
except ImportError:
    HAS_SR = False

try:
    from shazamio import Shazam  # type: ignore

    HAS_SHAZAMIO = True
except ImportError:
    HAS_SHAZAMIO = False

try:
    from faster_whisper import WhisperModel  # type: ignore

    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False

try:
    import yt_dlp  # type: ignore

    HAS_YTDLP = True
except ImportError:
    HAS_YTDLP = False

USER_AGENT = "Tore/0.5 (https://github.com/ia-projects/tore)"

_WHISPER_INSTANCE: Optional[Any] = None

_WHISPER_HALLUCINATIONS = {
    "obrigado por assistir",
    "obrigada por assistir",
    "legendas pela comunidade",
    "inscreva se no canal",
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
}

# Frases curtas que o Whisper "ouve" em trechos instrumentais/silenciosos.
# Comparação EXATA (não substring) para não censurar letras reais que as contenham.
_WHISPER_HALLUCINATIONS_EXACT = {
    "thank you",
    "thanks",
    "thank you very much",
    "obrigado",
    "obrigada",
    "valeu",
}


def _get_whisper_model() -> Optional[Any]:
    """
    Carrega o Whisper preferindo o modelo 'small' (bem mais preciso em voz cantada
    sobre música do que o 'base'); se ele falhar (download/memória), cai para o 'base'.
    Pode ser forçado pela variável de ambiente TORE_WHISPER_MODEL (ex.: "base").
    """
    global _WHISPER_INSTANCE
    if not HAS_WHISPER:
        return None
    if _WHISPER_INSTANCE is None:
        preference = [
            s.strip()
            for s in (os.environ.get("TORE_WHISPER_MODEL") or "small,base").split(",")
            if s.strip()
        ]
        for size in preference:
            try:
                _WHISPER_INSTANCE = WhisperModel(size, device="cpu", compute_type="int8")
                break
            except Exception:
                continue
    return _WHISPER_INSTANCE


def _normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    clean = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]", " ", clean).strip()


def _prepare_clean_wav(raw_audio: bytes, target_sr: int = 44100) -> bytes:
    """Garante WAV PCM 16-bit limpo SEM filtro espectral para reconhecimento acústico."""
    if raw_audio[:4] == b"RIFF" and raw_audio[8:12] == b"WAVE":
        return raw_audio

    y, sr = load_audio_bytes(raw_audio, target_sr=target_sr)
    if y.size == 0:
        return b""
    max_abs = float(np.max(np.abs(y)))
    if max_abs > 0:
        y = (y / max_abs) * 0.95
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _is_hallucination(text: str) -> bool:
    norm = _normalize_text(text)
    if len(norm) < 6:
        return True
    if norm in _WHISPER_HALLUCINATIONS_EXACT:
        return True
    for h in _WHISPER_HALLUCINATIONS:
        if h in norm:
            return True
    return False


def _segment_text_is_sane(text: str) -> bool:
    """
    Detecta os dois modos clássicos de alucinação do Whisper sobre música:
    1. Texto em alfabetos aleatórios (devanágari, cingalês, khmer...) com
       logprob altíssimo negativo — em letras pt/en/es o alfabeto é latino.
    2. Loop de repetição de um único caractere/palavra ("වවවව...", "hold on" x40).
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if c.isascii() or "À" <= c <= "ÿ")
    if latin / len(letters) < 0.85:
        return False
    compact = text.replace(" ", "")
    if len(compact) > 10 and len(set(compact)) <= 2:
        return False
    words = text.lower().split()
    if len(words) >= 4:
        most_common = max(words.count(w) for w in set(words))
        if most_common / len(words) > 0.6:
            return False
    return True


def _prep_whisper_segment(seg: np.ndarray) -> np.ndarray:
    """Remove ronco grave (<100 Hz) de microfone e normaliza sem distorcer a voz."""
    y = seg.astype(np.float32, copy=True)
    if y.size > 128:
        try:
            b, a = butter(2, 100.0 / 8000.0, btype="highpass")
            y = filtfilt(b, a, y).astype(np.float32)
        except Exception:
            pass
    max_abs = float(np.max(np.abs(y)))
    if max_abs > 0:
        y = (y / max_abs).astype(np.float32)
    return y


def transcribe_lyrics_from_audio(raw_audio: bytes) -> Dict[str, Any]:
    """
    Transcreve letra cantada passando o array NumPy 16kHz float32 diretamente ao Whisper
    (evita bug do PyAV metadata_errors e desativa vad_filter para não cortar canto com música).
    Em arquivos longos com introdução instrumental, testa automaticamente janelas adicionais.
    """
    try:
        y_full, _ = load_audio_bytes(raw_audio, target_sr=16000)
    except Exception:
        return {"text": "", "language": None, "status": "decode_error"}

    if y_full.size == 0:
        return {"text": "", "language": None, "status": "empty"}

    # Monta janelas candidatas: para gravações curtas (microfone <=30s) usa inteiro;
    # para arquivos longos (>30s), testa 20s..45s e, se vier vazio/curto, 45s..70s.
    segments_to_try: List[np.ndarray] = []
    if y_full.size <= 16000 * 30:
        segments_to_try.append(y_full)
    else:
        for start_sec in (20, 45, 70):
            s_idx = start_sec * 16000
            if s_idx + 16000 * 6 <= y_full.size:
                segments_to_try.append(y_full[s_idx : s_idx + 16000 * 25])
        if not segments_to_try:
            segments_to_try.append(y_full[: 16000 * 25])

    # 1. Modo nuvem rápido (Render Free 0.1 vCPU): tenta Google Web Speech primeiro
    # (~1-2s, zero CPU local) e só cai para Whisper tiny (máx 15s) se não retornar letra.
    cloud_fast = os.environ.get("TORE_CLOUD_FAST", "").strip().lower() in ("1", "true", "yes")
    if cloud_fast and HAS_SR:
        y16_fast = _prep_whisper_segment(segments_to_try[0][: 16000 * 15])
        pcm_fast = (np.clip(y16_fast, -1.0, 1.0) * 32767.0).astype(np.int16)
        buf_fast = io.BytesIO()
        with wave.open(buf_fast, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_fast.tobytes())
        wav_fast = buf_fast.getvalue()

        recognizer = sr_lib.Recognizer()
        for lang in ("pt-BR", "en-US"):
            try:
                with sr_lib.AudioFile(io.BytesIO(wav_fast)) as source:
                    audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data, language=lang)
                if text and not _is_hallucination(text):
                    return {"text": text.strip(), "language": lang, "status": "ok-google"}
            except Exception:
                continue
        return {"text": "", "language": None, "status": "no_speech"}

    if cloud_fast:
        return {"text": "", "language": None, "status": "no_speech"}

    # 2. Whisper local direto em array NumPy float32 (16kHz)
    model = _get_whisper_model()
    best_text = ""
    best_lang = "auto"
    if model is not None:
        for seg_raw in segments_to_try:
            # No modo nuvem gratuito (0.1 vCPU / 512 MB RAM), usa 1 passagem rápida
            # com beam_size=1 e no máximo 15s para responder sem travar a requisição.
            # No desktop, tenta preparo + áudio cru com beam_size=5 para máxima precisão.
            if cloud_fast:
                variants = [seg_raw[: 16000 * 15].astype(np.float32, copy=True)]
                beam_size = 1
            else:
                variants = [
                    _prep_whisper_segment(seg_raw),
                    seg_raw.astype(np.float32, copy=True),
                ]
                beam_size = 5
            for y16 in variants:
                try:
                    segments, info = model.transcribe(
                        y16,
                        beam_size=beam_size,
                        vad_filter=False,
                        condition_on_previous_text=False,
                    )
                    # Descarta segmentos não confiáveis pela confiança média
                    # (avg_logprob < -1.0) e pelo filtro de sanidade, que barra os
                    # textos inventados em alfabetos aleatórios e os loops de
                    # repetição de introduções instrumentais/notas sustentadas.
                    # NÃO filtramos por no_speech_prob: sobre música ele marca
                    # até 0.68 em segmentos com a letra cantada perfeitamente
                    # audível (medido no caso real) — quem separa lixo de letra
                    # aqui é o avg_logprob + sanidade.
                    parts = [
                        seg.text.strip()
                        for seg in segments
                        if seg.text
                        and seg.text.strip()
                        and getattr(seg, "avg_logprob", 0.0) >= -1.0
                        and _segment_text_is_sane(seg.text.strip())
                    ]
                    full_text = " ".join(parts).strip()
                    # Guarda anti-alucinação: em introdução instrumental o Whisper
                    # às vezes devolve símbolos/repetições sem nenhuma palavra
                    # real. Só vale como "letra" com >= 4 palavras de verdade.
                    real_words = [
                        w for w in _normalize_text(full_text).split() if len(w) >= 3
                    ]
                    if full_text and len(real_words) < 4:
                        full_text = ""
                    if full_text and not _is_hallucination(full_text):
                        if len(full_text.split()) > len(best_text.split()):
                            best_text = full_text
                            best_lang = getattr(info, "language", "auto")
                        if len(best_text.split()) >= 5:
                            return {
                                "text": best_text,
                                "language": best_lang,
                                "status": "ok-whisper",
                            }
                except Exception:
                    continue
        if best_text:
            return {
                "text": best_text,
                "language": best_lang,
                "status": "ok-whisper",
            }

    y16 = _prep_whisper_segment(segments_to_try[0])

    # 2. Fallback: SpeechRecognition (Google Web Speech)
    if HAS_SR:
        pcm = (np.clip(y16, -1.0, 1.0) * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        wav_bytes = buf.getvalue()

        recognizer = sr_lib.Recognizer()
        for lang in ("pt-BR", "en-US"):
            try:
                with sr_lib.AudioFile(io.BytesIO(wav_bytes)) as source:
                    audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data, language=lang)
                if text and not _is_hallucination(text):
                    return {"text": text.strip(), "language": lang, "status": "ok-google"}
            except Exception:
                continue
        return {"text": "", "language": None, "status": "no_speech"}

    if cloud_fast:
        return {"text": "", "language": None, "status": "no_speech"}

    return {"text": "", "language": None, "status": "no_speech"}


def _run_shazam_sync(raw_audio: bytes) -> Optional[Dict[str, Any]]:
    """Executa reconhecimento acústico mundial via shazamio sobre o áudio ORIGINAL intacto."""
    if not HAS_SHAZAMIO:
        return None

    clean_wav = _prepare_clean_wav(raw_audio)
    if not clean_wav:
        return None

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(clean_wav)
            tmp_path = tf.name

        async def _recognize() -> Dict[str, Any]:
            shazam = Shazam()
            return await shazam.recognize(tmp_path)

        data = asyncio.run(_recognize())
        track = data.get("track") if isinstance(data, dict) else None
        if not track:
            return None

        lyrics_snippet = ""
        for sec in track.get("sections", []):
            if sec.get("type") == "LYRICS" and sec.get("text"):
                lyrics_snippet = "\n".join(sec["text"][:8])
                break

        from urllib.parse import quote_plus

        title_val = (track.get("title") or "").strip()
        artist_val = (track.get("subtitle") or "").strip()
        yt_query = quote_plus(f"{title_val} {artist_val}".strip())
        listen_url = f"https://www.youtube.com/results?search_query={yt_query}" if yt_query else ""

        return {
            "source": "Catálogo Acústico Mundial",
            "title": title_val,
            "artist": artist_val,
            "original_artist": artist_val,
            "genre": (track.get("genres") or {}).get("primary", ""),
            "version_label": "Gravação Identificada (Áudio)",
            "scene_tier": "mainstream",
            "similarity": 98.0,
            "detected_relation": "Correspondência Acústica Direta",
            "cover_art": (track.get("images") or {}).get("coverart", ""),
            "lyrics_excerpt": lyrics_snippet,
            "url": listen_url,
        }
    except Exception:
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _fuzzy_lyrics_score(heard: str, candidate_lyrics: str, candidate_title: str) -> float:
    """Pontuação tolerante a erros de canto: mede quantas palavras da frase ouvida existem na letra."""
    heard_words = [w for w in _normalize_text(heard).split() if len(w) >= 3]
    if len(heard_words) < 2:
        return 0.0

    haystack = _normalize_text(f"{candidate_title} {candidate_lyrics}")
    if not haystack:
        return 0.0

    hay_set = set(haystack.split())
    matched = 0.0
    for hw in heard_words:
        if hw in hay_set:
            matched += 1.0
        else:
            best_w = max((difflib.SequenceMatcher(None, hw, cw).ratio() for cw in hay_set), default=0.0)
            if best_w >= 0.82:
                matched += 0.85

    word_ratio = matched / len(heard_words)

    # Verifica se alguma subsequência de 4 palavras da frase ouvida aparece literalmente na letra
    bonus = 0.0
    if len(heard_words) >= 4:
        for i in range(len(heard_words) - 3):
            chunk = " ".join(heard_words[i : i + 4])
            if chunk in haystack:
                bonus = 18.0
                break

    return min(96.0, round(word_ratio * 78.0 + bonus, 1))


def _clean_yt_title(raw_title: str) -> Tuple[str, str]:
    """Separa 'Artista - Título (Lyrics)' em (título_limpo, artista_limpo)."""
    cleaned = re.sub(r"\s*[\(\[].*?[\)\]]", "", raw_title).strip()
    cleaned = re.sub(r"[♫♪★•|]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if " - " in cleaned:
        artist, title = cleaned.split(" - ", 1)
        return title.strip(), artist.strip()
    return cleaned, ""


def _build_lyric_windows(heard_lyrics: str) -> List[str]:
    """
    Gera janelas deslizantes de 5 palavras ao longo de TODA a letra ouvida
    (fim, início, meio e passos intermediários), para que uma palavra mal
    transcrita — ou um trecho fraco — não derrube a busca inteira.
    Retorna no máximo 5 janelas únicas.
    """
    words = heard_lyrics.strip().split()
    if len(words) <= 6:
        return [heard_lyrics.strip()]

    starts: List[int] = [len(words) - 5, 0]
    if len(words) >= 9:
        starts.append(len(words) // 2 - 2)
    # Passos intermediários cobrem versos diferentes da mesma captação
    step = 4
    pos = step
    while pos + 5 <= len(words) and len(starts) < 7:
        starts.append(pos)
        pos += step

    seen = set()
    unique: List[str] = []
    for s in starts:
        w = " ".join(words[s : s + 5])
        if w.lower() not in seen and len(w) >= 8:
            seen.add(w.lower())
            unique.append(w)
        if len(unique) >= 5:
            break
    return unique


def _fetch_lrclib_lyrics(query: str) -> Optional[Dict[str, Any]]:
    """Busca letra completa de uma obra candidata no LRCLIB pelo nome da música/artista."""
    try:
        resp = httpx.get(
            "https://lrclib.net/api/search",
            params={"q": query},
            headers={"User-Agent": USER_AGENT},
            timeout=5.0,
        )
        if resp.status_code == 200:
            rows = resp.json()
            if isinstance(rows, list) and rows:
                for r in rows:
                    if r.get("plainLyrics"):
                        return r
                return rows[0]
    except Exception:
        pass
    return None


def _fetch_lrclib_for_candidate(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Tenta achar a letra oficial do candidato no LRCLIB com variações da consulta:
    'artista título', só o título e, quando o título vem no formato 'Artista - Música'
    (comum no LRCLIB/YouTube), as partes invertidas. Retorna a primeira variação
    que trouxer letra; sem letra, guarda a melhor resposta para não perder o candidato.
    """
    title = (cand.get("title") or "").strip()
    artist = (cand.get("artist") or "").strip()
    queries: List[str] = []
    if artist and title:
        queries.append(f"{artist} {title}")
    if title:
        queries.append(title)
    if " - " in title:
        left, right = title.split(" - ", 1)
        queries.append(f"{right} {left}")
        queries.append(right)
    if artist and title:
        queries.append(f"{title} {artist}")

    fallback: Optional[Dict[str, Any]] = None
    seen_q = set()
    for q in queries:
        if q.lower() in seen_q:
            continue
        seen_q.add(q.lower())
        row = _fetch_lrclib_lyrics(q)
        if row is None:
            continue
        if row.get("plainLyrics"):
            return row
        if fallback is None:
            fallback = row
    return fallback


def identify_by_lyrics_web(heard_lyrics: str, version_style: str) -> List[Dict[str, Any]]:
    """
    Identifica a música original a partir da letra cantada (mesmo em covers):
    1. Busca janelas da letra no YouTube ('<trecho> lyrics') via yt-dlp
    2. Valida cada candidato cruzando com a letra completa oficial no LRCLIB
    """
    if not HAS_YTDLP or not heard_lyrics.strip():
        return []

    windows = _build_lyric_windows(heard_lyrics)
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "socket_timeout": 7,
    }

    candidates: Dict[str, Dict[str, Any]] = {}
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            for win in windows[:5]:
                info = ydl.extract_info(f"ytsearch4:{win} lyrics", download=False)
                for entry in (info.get("entries", []) if isinstance(info, dict) else []):
                    if not isinstance(entry, dict):
                        continue
                    raw_title = (entry.get("title") or "").strip()
                    if not raw_title:
                        continue
                    title, artist = _clean_yt_title(raw_title)
                    if not artist:
                        artist = (entry.get("uploader") or entry.get("channel") or "Artista").strip()
                    key = _normalize_text(f"{artist} {title}")
                    if not key or key in candidates:
                        continue
                    url = entry.get("webpage_url") or entry.get("url") or ""
                    if url and not url.startswith("http"):
                        url = f"https://www.youtube.com/watch?v={url}"
                    candidates[key] = {
                        "title": title,
                        "artist": artist,
                        "raw_title": raw_title,
                        "url": url,
                    }
    except Exception:
        pass

    scored: List[Dict[str, Any]] = []
    # Valida até 10 candidatos: o correto nem sempre está entre os 5 primeiros
    # resultados somados de todas as janelas de busca.
    for cand in list(candidates.values())[:10]:
        lrc = _fetch_lrclib_for_candidate(cand)
        plain = (lrc.get("plainLyrics") or "") if lrc else ""
        score = _fuzzy_lyrics_score(heard_lyrics, plain, cand["title"]) if plain else 0.0
        if score < 48.0:
            continue

        official_title = (lrc.get("trackName") if lrc else None) or cand["title"]
        official_artist = (lrc.get("artistName") if lrc else None) or cand["artist"]
        scored.append(
            {
                "source": "Letra Cantada (Whisper + YouTube + LRCLIB)",
                "title": official_title,
                "artist": official_artist,
                "original_artist": official_artist,
                "genre": (lrc.get("albumName") if lrc else "") or "Identificado pela Letra",
                "version_label": f"Cover / Versão ({version_style})",
                "version_style": version_style,
                "scene_tier": "underground" if "cover" in cand["raw_title"].lower() else "mainstream",
                "similarity": score,
                "detected_relation": f"Cover / Releitura identificada pela letra cantada",
                "lyrics_excerpt": "\n".join(plain.splitlines()[:6]) if plain else "",
                "url": cand["url"],
            }
        )

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    # Candidatos diferentes do YouTube podem validar para a MESMA obra oficial
    # no LRCLIB — remove duplicadas mantendo a maior pontuação.
    deduped: List[Dict[str, Any]] = []
    seen_keys = set()
    for hit in scored:
        k = _normalize_text(f"{hit.get('artist', '')} {hit.get('title', '')}")
        if k in seen_keys:
            continue
        seen_keys.add(k)
        deduped.append(hit)
    return deduped[:4]


def search_lrclib_by_text(query: str, limit: int = 5, strict_match: bool = True) -> List[Dict[str, Any]]:
    """Busca direta no LRCLIB por título/artista (usado também no endpoint /api/search-lyrics)."""
    q = query.strip()
    if len(q) < 3:
        return []
    try:
        resp = httpx.get(
            "https://lrclib.net/api/search",
            params={"q": q},
            headers={"User-Agent": USER_AGENT},
            timeout=6.0,
        )
        if resp.status_code != 200:
            return []
        rows = resp.json()
    except Exception:
        return []

    results: List[Dict[str, Any]] = []
    seen = set()
    for r in rows:
        title = (r.get("trackName") or "").strip()
        artist = (r.get("artistName") or "").strip()
        key = (title.lower(), artist.lower())
        if not title or key in seen:
            continue
        seen.add(key)
        plain = (r.get("plainLyrics") or "").strip()
        results.append(
            {
                "source": "LRCLIB",
                "title": title,
                "artist": artist or "Artista Desconhecido",
                "original_artist": artist or "Artista Desconhecido",
                "version_label": "Obra (LRCLIB)",
                "scene_tier": "mainstream",
                "similarity": 80.0,
                "detected_relation": "Busca por Letra/Título",
                "lyrics_excerpt": "\n".join(plain.splitlines()[:6]) if plain else "",
                "url": "",
            }
        )
        if len(results) >= limit:
            break
    return results


def search_web_covers_ytdlp(query: str, platform: str = "youtube", limit: int = 4) -> List[Dict[str, Any]]:
    """Busca covers, versões acústicas e artistas underground no YouTube ou SoundCloud."""
    if not HAS_YTDLP or not query.strip():
        return []

    prefix = f"ytsearch{limit}" if platform == "youtube" else f"scsearch{limit}"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "socket_timeout": 8,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"{prefix}:{query.strip()}", download=False)
        entries = info.get("entries", []) if isinstance(info, dict) else []
    except Exception:
        return []

    results: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        title = (entry.get("title") or "").strip()
        channel = (entry.get("uploader") or entry.get("channel") or "Artista Independente").strip()
        url = entry.get("webpage_url") or entry.get("url") or ""
        if platform == "youtube" and url and not url.startswith("http"):
            url = f"https://www.youtube.com/watch?v={url}"

        lower_t = title.lower()
        is_cover = any(
            kw in lower_t for kw in ("cover", "acústic", "acoustic", "violão", "live", "ao vivo", "versão", "unplugged")
        )
        results.append(
            {
                "source": "YouTube" if platform == "youtube" else "SoundCloud",
                "title": title,
                "artist": channel,
                "original_artist": channel,
                "version_label": "Cover / Versão Web" if is_cover else f"Faixa no {'YouTube' if platform == 'youtube' else 'SoundCloud'}",
                "scene_tier": "underground" if (platform == "soundcloud" or is_cover) else "mainstream",
                "similarity": 84.0 if is_cover else 78.0,
                "detected_relation": f"Encontrado no {'YouTube' if platform == 'youtube' else 'SoundCloud'}",
                "url": url,
            }
        )
    return results


def identify_global_and_lyrics(raw_audio: bytes, version_style: str) -> Dict[str, Any]:
    """
    Pipeline completo para originais, covers, versões acústicas e artistas independentes.
    """
    cloud_fast = os.environ.get("TORE_CLOUD_FAST", "").strip().lower() in ("1", "true", "yes")
    global_matches: List[Dict[str, Any]] = []

    shazam_hit = _run_shazam_sync(raw_audio)
    if shazam_hit:
        shazam_hit["version_style"] = version_style
        global_matches.append(shazam_hit)

    # No modo nuvem (Render Free 0.1 vCPU), se o reconhecimento acústico já
    # identificou a faixa, evita rodar Whisper pesado à toa e responde em ~3s.
    if cloud_fast and shazam_hit:
        stt = {"text": "", "language": None, "status": "skipped-acoustics-hit"}
    else:
        stt = transcribe_lyrics_from_audio(raw_audio)
    heard_lyrics = stt.get("text", "")

    if heard_lyrics:
        # Mesmo quando o catálogo acústico retorna algo, valida a letra cantada
        # para evitar falsos positivos em covers ao vivo ou intros instrumentais.
        shazam_matches_lyrics = False
        if shazam_hit and shazam_hit.get("lyrics_excerpt"):
            shazam_matches_lyrics = (
                _fuzzy_lyrics_score(heard_lyrics, shazam_hit["lyrics_excerpt"], shazam_hit.get("title", "")) >= 45.0
            )
        if not shazam_hit or (not shazam_matches_lyrics and len(heard_lyrics.split()) >= 4):
            lyric_hits = identify_by_lyrics_web(heard_lyrics, version_style=version_style)
            if lyric_hits:
                if shazam_hit and not shazam_matches_lyrics and lyric_hits[0]["similarity"] >= 65.0:
                    # Resultado validado pela letra cantada supera falso positivo acústico
                    shazam_hit["similarity"] = min(shazam_hit.get("similarity", 98.0), 60.0)
                global_matches.extend(lyric_hits)
                global_matches.sort(key=lambda x: x.get("similarity", 0), reverse=True)

    related_versions: List[Dict[str, Any]] = []
    if global_matches:
        lead = global_matches[0]
        seed = f"{lead.get('title', '')} {lead.get('artist', '')}".strip()
        if seed:
            related_versions.extend(search_web_covers_ytdlp(f"{seed} cover", platform="youtube", limit=4))
            related_versions.extend(search_web_covers_ytdlp(seed, platform="soundcloud", limit=3))

    return {
        "heard_lyrics": heard_lyrics,
        "lyrics_language": stt.get("language"),
        "lyrics_status": stt.get("status"),
        "global_matches": global_matches,
        "related_versions": related_versions,
    }
