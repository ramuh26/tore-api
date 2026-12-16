"""
Cliente assíncrono para MusicBrainz API v2.

Permite descobrir obras musicais (Works), artistas independentes/underground
e relações de cover/performance sem depender de catálogos comerciais fechados.
"""

from __future__ import annotations

from typing import Any, Dict, List

import httpx

USER_AGENT = "Tore/0.1 (https://github.com/ia-projects/tore)"
BASE_URL = "https://musicbrainz.org/ws/2"


async def search_musicbrainz_works(query: str, limit: int = 8) -> List[Dict[str, Any]]:
    """Busca obras e gravações no MusicBrainz por texto (título, artista ou versão)."""
    q = query.strip()
    if not q:
        return []

    params = {"query": q, "fmt": "json", "limit": limit}
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(f"{BASE_URL}/recording", params=params, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        return [{"error": f"Falha ao consultar MusicBrainz: {exc}"}]

    items: List[Dict[str, Any]] = []
    for rec in data.get("recordings", []):
        artists = ", ".join(
            ac.get("name", "") for ac in rec.get("artist-credit", []) if isinstance(ac, dict)
        )
        releases = [r.get("title", "") for r in rec.get("releases", [])[:2]]
        items.append(
            {
                "mbid": rec.get("id", ""),
                "title": rec.get("title", ""),
                "artist": artists or "Artista Desconhecido",
                "length_sec": round((rec.get("length") or 0) / 1000.0, 1) if rec.get("length") else None,
                "disambiguation": rec.get("disambiguation", ""),
                "releases": releases,
                "score": rec.get("score", 0),
                "url": f"https://musicbrainz.org/recording/{rec.get('id', '')}",
            }
        )
    return items
