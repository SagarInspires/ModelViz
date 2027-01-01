"""Collects a deduplicated, stratified 1,000-paper open-access research corpus
via the legitimate OpenAlex API (metadata only; no copyrighted figures redistributed).
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DISCIPLINES: list[tuple[str, str]] = [
    ("AI & Machine Learning", "machine learning neural network architecture"),
    ("Deep Learning", "deep learning residual transformer architecture"),
    ("Computer Vision", "computer vision convolutional neural network segmentation"),
    ("Natural Language Processing", "transformer attention language model NLP"),
    ("Robotics & Autonomy", "robotics autonomous navigation perception architecture"),
    ("Signal Processing", "signal processing spectrogram deep neural network"),
    ("Electrical Engineering", "electrical engineering circuit neural network hardware"),
    ("Biomedical Engineering", "biomedical engineering MRI segmentation U-Net"),
    ("Computational Biology", "computational biology protein structure graph neural network"),
    ("Physics & Applied Math", "physics informed neural network PDE operator"),
    ("Software & Systems", "distributed systems machine learning inference pipeline"),
    ("Data Science & Statistics", "ensemble learning random forest gradient boosting"),
]

PER_DISCIPLINE = 90  # 12 * 90 = 1,080 candidates -> deduplicates to ~1,000+ unique


def fetch_discipline(label: str, query: str, per_page: int = 90) -> list[dict]:
    params = urllib.parse.urlencode({
        "search": query,
        "filter": "is_oa:true,has_doi:true",
        "sort": "cited_by_count:desc",
        "per-page": str(per_page),
        "select": "id,doi,title,publication_year,cited_by_count,open_access,primary_location,authorships",
        "mailto": "sagar9955300819@gmail.com",
    })
    url = f"https://api.openalex.org/works?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "ModelViz-ResearchCorpus/0.9.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out: list[dict] = []
    for w in data.get("results", []):
        primary = w.get("primary_location") or {}
        source = primary.get("source") or {}
        oa = w.get("open_access") or {}
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in (w.get("authorships") or [])[:5]
        ]
        out.append({
            "openalex_id": w.get("id"),
            "doi": w.get("doi"),
            "title": w.get("title"),
            "authors": [a for a in authors if a],
            "year": w.get("publication_year"),
            "venue": source.get("display_name"),
            "cited_by_count": w.get("cited_by_count", 0),
            "discipline": label,
            "oa_status": oa.get("oa_status"),
            "oa_url": oa.get("oa_url"),
            "license": primary.get("license"),
            "full_text_retrieved": False,
            "figures_extracted": 0,
            "figures_visually_analyzed": 0,
        })
    return out


def main() -> int:
    seen_dois: set[str] = set()
    corpus: list[dict] = []
    by_discipline: dict[str, int] = {}

    for label, query in DISCIPLINES:
        try:
            works = fetch_discipline(label, query, PER_DISCIPLINE)
        except Exception as exc:
            print(f"WARN [{label}]: {exc}", file=sys.stderr)
            continue
        added = 0
        for w in works:
            doi = (w.get("doi") or "").lower().strip()
            if not doi or doi in seen_dois:
                continue
            seen_dois.add(doi)
            corpus.append(w)
            added += 1
        by_discipline[label] = added
        print(f"  {label:<30s}: +{added:3d} unique (total={len(corpus)})")
        time.sleep(0.2)

    out_dir = ROOT / "research_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(
        json.dumps(corpus, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    stats = {
        "source": "OpenAlex API (open-access metadata only; zero copyrighted figures stored)",
        "unique_papers_metadata_retrieved": len(corpus),
        "full_texts_parsed": 0,
        "figures_extracted": 0,
        "figures_visually_analyzed": 0,
        "by_discipline": by_discipline,
        "by_license": {},
        "by_oa_status": {},
    }
    for p in corpus:
        lic = p.get("license") or "unspecified"
        stats["by_license"][lic] = stats["by_license"].get(lic, 0) + 1
        oa_s = p.get("oa_status") or "unknown"
        stats["by_oa_status"][oa_s] = stats["by_oa_status"].get(oa_s, 0) + 1

    (out_dir / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved {len(corpus)} unique open-access papers to {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
