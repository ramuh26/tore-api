"""
Camada de persistência SQLite + FTS5 do Rastro Sonoro.

Armazena obras musicais (works) e gravações/versões (recordings), permitindo
busca textual em português (insensível a acentos) e comparação por DNA musical
(melodia/chroma, BPM, tonalidade e sonoridade) tanto de artistas mainstream
quanto underground.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from mir_engine import NOTE_NAMES, compare_chroma_cover


def _get_data_dir() -> Path:
    """Quando empacotado (.exe), salva o banco ao lado do executável para persistir dados."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


DB_PATH = _get_data_dir() / "tore.db"


def get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = db_path or DB_PATH
    conn = sqlite3.connect(str(target), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    conn = get_conn(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS works (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                original_artist TEXT NOT NULL,
                genre TEXT DEFAULT '',
                scene_tier TEXT DEFAULT 'mainstream',
                musicbrainz_work_id TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                UNIQUE(title, original_artist)
            );

            CREATE TABLE IF NOT EXISTS recordings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                work_id INTEGER NOT NULL REFERENCES works(id) ON DELETE CASCADE,
                artist TEXT NOT NULL,
                version_label TEXT NOT NULL,
                version_style TEXT NOT NULL,
                scene_tier TEXT DEFAULT 'mainstream',
                bpm REAL NOT NULL,
                key_label TEXT NOT NULL,
                harmonic_ratio REAL NOT NULL,
                spectral_centroid_hz REAL NOT NULL,
                chroma_frames_json TEXT NOT NULL,
                source TEXT DEFAULT 'local',
                created_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS catalog_fts USING fts5(
                recording_id UNINDEXED,
                work_id UNINDEXED,
                title,
                artist,
                original_artist,
                version_label,
                scene_tier,
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def rebuild_fts(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM catalog_fts")
    rows = conn.execute(
        """
        SELECT r.id AS recording_id, w.id AS work_id, w.title, r.artist,
               w.original_artist, r.version_label, r.scene_tier
        FROM recordings r
        JOIN works w ON w.id = r.work_id
        """
    ).fetchall()
    for row in rows:
        conn.execute(
            """
            INSERT INTO catalog_fts(recording_id, work_id, title, artist, original_artist, version_label, scene_tier)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["recording_id"],
                row["work_id"],
                row["title"],
                row["artist"],
                row["original_artist"],
                row["version_label"],
                row["scene_tier"],
            ),
        )
    conn.commit()


def _synthetic_chroma_from_progression(semitones: List[int], frames_per_chord: int = 8) -> List[List[float]]:
    """Gera cromagrama de referência para obras de demonstração sem arquivo MP3 prévio."""
    cols: List[np.ndarray] = []
    for root in semitones:
        vec = np.full(12, 0.05, dtype=np.float32)
        vec[root % 12] = 1.0
        vec[(root + 4) % 12] = 0.72
        vec[(root + 7) % 12] = 0.85
        vec /= np.linalg.norm(vec)
        for _ in range(frames_per_chord):
            cols.append(vec)
    mat = np.column_stack(cols)
    return [[round(float(x), 4) for x in row] for row in mat.tolist()]


def seed_demo_catalog(db_path: Optional[Path] = None) -> None:
    """Popula catálogo inicial com exemplos mainstream e underground para testes imediatos."""
    init_db(db_path)
    conn = get_conn(db_path)
    try:
        if conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0] > 0:
            return
        now = datetime.now().isoformat(timespec="seconds")

        samples = [
            {
                "title": "Construção",
                "original_artist": "Chico Buarque",
                "genre": "MPB",
                "work_tier": "mainstream",
                "recordings": [
                    ("Chico Buarque", "Original (Estúdio 1971)", "Estúdio / Banda Completa", "mainstream", 118.0, "A Menor", 0.64, 1850.0, [9, 5, 0, 4]),
                    ("Coletivo Rua Sonora", "Cover Acústico (Violão & Voz)", "Acústico / Voz e Instrumento", "underground", 96.0, "C Menor", 0.86, 1320.0, [0, 8, 3, 7]),
                ],
            },
            {
                "title": "Tempo Perdido",
                "original_artist": "Legião Urbana",
                "genre": "Rock Nacional",
                "work_tier": "mainstream",
                "recordings": [
                    ("Legião Urbana", "Original (1986)", "Estúdio / Banda Completa", "mainstream", 126.0, "C Maior", 0.58, 2350.0, [0, 9, 5, 7]),
                    ("Projeto Cinza Subterrâneo", "Cover Lo-Fi Acústico", "Acústico / Voz e Instrumento", "underground", 104.0, "D Maior", 0.84, 1480.0, [2, 11, 7, 9]),
                ],
            },
            {
                "title": "Sinal Fechado (Sessão Noturna)",
                "original_artist": "Banda Neblina 038",
                "genre": "Indie / Underground BR",
                "work_tier": "underground",
                "recordings": [
                    ("Banda Neblina 038", "Demo Tape Original", "Ao Vivo / Gravação Orgânica", "underground", 92.0, "E Menor", 0.71, 1690.0, [4, 0, 7, 2]),
                ],
            },
        ]

        for item in samples:
            cur = conn.execute(
                """
                INSERT INTO works (title, original_artist, genre, scene_tier, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (item["title"], item["original_artist"], item["genre"], item["work_tier"], now),
            )
            work_id = cur.lastrowid
            for rec in item["recordings"]:
                artist, vlabel, vstyle, tier, bpm, key_label, harm, cent, prog = rec
                chroma_json = json.dumps(_synthetic_chroma_from_progression(prog))
                conn.execute(
                    """
                    INSERT INTO recordings
                    (work_id, artist, version_label, version_style, scene_tier, bpm, key_label,
                     harmonic_ratio, spectral_centroid_hz, chroma_frames_json, source, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'seed', ?)
                    """,
                    (work_id, artist, vlabel, vstyle, tier, bpm, key_label, harm, cent, chroma_json, now),
                )
        conn.commit()
        rebuild_fts(conn)
    finally:
        conn.close()


def add_recording(
    title: str,
    original_artist: str,
    artist: str,
    version_label: str,
    version_style: str,
    scene_tier: str,
    genre: str,
    bpm: float,
    key_label: str,
    harmonic_ratio: float,
    spectral_centroid_hz: float,
    chroma_frames: List[List[float]],
    source: str = "local",
    db_path: Optional[Path] = None,
) -> int:
    """Cadastra uma obra (se nova) e uma gravação/versão no índice local."""
    init_db(db_path)
    conn = get_conn(db_path)
    now = datetime.now().isoformat(timespec="seconds")
    try:
        row = conn.execute(
            "SELECT id FROM works WHERE title = ? AND original_artist = ?",
            (title, original_artist),
        ).fetchone()
        if row:
            work_id = int(row["id"])
        else:
            cur = conn.execute(
                """
                INSERT INTO works (title, original_artist, genre, scene_tier, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (title, original_artist, genre, scene_tier, now),
            )
            work_id = int(cur.lastrowid)

        cur_rec = conn.execute(
            """
            INSERT INTO recordings
            (work_id, artist, version_label, version_style, scene_tier, bpm, key_label,
             harmonic_ratio, spectral_centroid_hz, chroma_frames_json, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                work_id,
                artist,
                version_label,
                version_style,
                scene_tier,
                bpm,
                key_label,
                harmonic_ratio,
                spectral_centroid_hz,
                json.dumps(chroma_frames),
                source,
                now,
            ),
        )
        conn.commit()
        rebuild_fts(conn)
        return int(cur_rec.lastrowid)
    finally:
        conn.close()


def match_audio_dna(
    query_chroma: List[List[float]],
    query_bpm: float,
    query_harmonic_ratio: float,
    top_k: int = 5,
    min_similarity: float = 78.0,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Compara o DNA musical contra todas as gravações do índice local (invariante a tom)."""
    init_db(db_path)
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            """
            SELECT r.*, w.title, w.original_artist, w.genre
            FROM recordings r
            JOIN works w ON w.id = r.work_id
            """
        ).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            ref_chroma = json.loads(row["chroma_frames_json"])
            chroma_sim, semitone_shift = compare_chroma_cover(query_chroma, ref_chroma)

            # Bônus suave se o BPM estiver próximo (ou em dobro/metade)
            bpm_diff = min(
                abs(query_bpm - row["bpm"]),
                abs(query_bpm * 2 - row["bpm"]),
                abs(query_bpm - row["bpm"] * 2),
            )
            bpm_bonus = max(0.0, 5.0 - (bpm_diff / 4.0))
            final_score = round(min(100.0, chroma_sim * 0.95 + bpm_bonus), 1)

            if semitone_shift == 0 and abs(query_harmonic_ratio - row["harmonic_ratio"]) < 0.12:
                detected_relation = "Mesma Versão / Tom Original"
            elif semitone_shift != 0:
                detected_relation = f"Cover / Versão Transposta ({semitone_shift:+d} semitons)"
            else:
                detected_relation = "Cover / Arranjo Alternativo (Mesmo Tom)"

            if final_score < min_similarity:
                continue

            results.append(
                {
                    "source": "Índice Local (Melodia/Cover)",
                    "recording_id": row["id"],
                    "work_id": row["work_id"],
                    "title": row["title"],
                    "artist": row["artist"],
                    "original_artist": row["original_artist"],
                    "genre": row["genre"],
                    "version_label": row["version_label"],
                    "version_style": row["version_style"],
                    "scene_tier": row["scene_tier"],
                    "bpm": row["bpm"],
                    "key_label": row["key_label"],
                    "similarity": final_score,
                    "semitone_shift": semitone_shift,
                    "detected_relation": detected_relation,
                }
            )

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]
    finally:
        conn.close()


def search_catalog(query: str, limit: int = 20, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Busca FTS5 por título, artista ou cena (mainstream/underground)."""
    init_db(db_path)
    conn = get_conn(db_path)
    try:
        tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", query.strip())
        if not tokens:
            rows = conn.execute(
                """
                SELECT r.id AS recording_id, w.id AS work_id, w.title, r.artist,
                       w.original_artist, w.genre, r.version_label, r.version_style,
                       r.scene_tier, r.bpm, r.key_label, r.source
                FROM recordings r
                JOIN works w ON w.id = r.work_id
                ORDER BY r.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

        fts_q = " AND ".join(f'"{t}"*' for t in tokens)
        rows = conn.execute(
            """
            SELECT r.id AS recording_id, w.id AS work_id, w.title, r.artist,
                   w.original_artist, w.genre, r.version_label, r.version_style,
                   r.scene_tier, r.bpm, r.key_label, r.source
            FROM catalog_fts f
            JOIN recordings r ON r.id = f.recording_id
            JOIN works w ON w.id = r.work_id
            WHERE catalog_fts MATCH ?
            ORDER BY bm25(catalog_fts)
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
