"""Tops up research_corpus/manifest.json from 839 to >=1,000 unique open-access papers
without discarding any existing records, preserving full provenance.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXTRA_QUERIES: list[tuple[str, str]] = [
    ("Computer Vision", "object detection YOLO feature pyramid network"),
    ("Computer Vision", "image classification Vision Transformer ViT"),
    ("Natural Language Processing", "BERT masked language model encoder"),
    ("Software & Systems", "microservice cloud native architecture benchmark"),
    ("Data Science & Statistics", "bayesian neural network uncertainty estimation"),
    ("Deep Learning", "graph attention network message passing GNN"),
    ("Natural Language Processing", "large language model reasoning chain of thought"),
    ("Computer Vision", "diffusion model image synthesis denoising"),
    ("Biomedical Engineering", "medical image segmentation transformer U-Net"),
]


def fetch(query: str, per_page: int = 45) -> list[dict]:
    params = urllib.parse.urlencode({
        "search": query,
        "filter": "is_oa:true,has_doi:true",
        "sort": "cited_by_count:desc",
        "per-page": str(per_page),
        "select": "id,doi,title,publication_year,cited_by_count,open_access,primary_location,authorships",
        "mailto": "sagar9955300819@gmail.com",
    })
    url = f"https://api.openalex.org/works?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "ModelViz-ResearchCorpus/0.9.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8")).get("results", [])


def main() -> int:
    manifest_path = ROOT / "research_corpus" / "manifest.json"
    corpus: list[dict] = json.loads(manifest_path.read_text(encoding="utf-8"))
    seen_dois = {(p.get("doi") or "").lower().strip() for p in corpus if p.get("doi")}
    start = len(corpus)

    for label, query in EXTRA_QUERIES:
        if len(corpus) >= 1000:
            break
        works = fetch(query, per_page=50)
        added = 0
        for w in works:
            if len(corpus) >= 1000:
                break
            doi = (w.get("doi") or "").lower().strip()
            if not doi or doi in seen_dois:
                continue
            seen_dois.add(doi)
            primary = w.get("primary_location") or {}
            source = primary.get("source") or {}
            oa = w.get("open_access") or {}
            authors = [a.get("author", {}).get("display_name", "") for a in (w.get("authorships") or [])[:5]]
            corpus.append({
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
            added += 1
        print(f"  {label:<30s}: +{added:3d} (total={len(corpus)})")
        time.sleep(0.2)

    manifest_path.write_text(json.dumps(corpus, indent=2, ensure_ascii=False), encoding="utf-8")

    by_discipline: dict[str, int] = {}
    by_license: dict[str, int] = {}
    by_oa: dict[str, int] = {}
    for p in corpus:
        d = p.get("discipline") or "unknown"
        by_discipline[d] = by_discipline.get(d, 0) + 1
        lic = p.get("license") or "unspecified"
        by_license[lic] = by_license.get(lic, 0) + 1
        oa_s = p.get("oa_status") or "unknown"
        by_oa[oa_s] = by_oa.get(oa_s, 0) + 1

    stats = {
        "source": "OpenAlex API (open-access metadata only; zero copyrighted figures stored)",
        "unique_papers_metadata_retrieved": len(corpus),
        "added_in_091": len(corpus) - start,
        "by_discipline": by_discipline,
        "by_license": by_license,
        "by_oa_status": by_oa,
    }
    (ROOT / "research_corpus" / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Corpus updated: {start} -> {len(corpus)} unique papers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
