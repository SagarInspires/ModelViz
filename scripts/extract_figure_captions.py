"""Fetches legally open-access Europe PMC JATS XML full text for ML/imaging papers,
extracts real figure labels & captions (NO copyrighted images downloaded), and classifies
them into ModelViz figure grammar categories.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CATEGORY_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("u_net", re.compile(r"\bu[- ]?net\b|encoder[- ]decoder", re.I)),
    ("transformer", re.compile(r"\btransformer\b|self[- ]attention|multi[- ]head", re.I)),
    ("gnn", re.compile(r"\bgraph neural\b|\bgcn\b|\bgat\b|message passing", re.I)),
    ("cnn", re.compile(r"\bcnn\b|convolutional|resnet|convolution", re.I)),
    ("multimodal", re.compile(r"\bmultimodal\b|cross[- ]modal|vision[- ]language", re.I)),
    ("attention_fusion", re.compile(r"\battention\b|feature fusion", re.I)),
    ("data_pipeline", re.compile(r"\bpipeline\b|preprocessing|workflow", re.I)),
    ("architecture_overview", re.compile(r"\barchitecture\b|\boverview\b|\bframework\b|\bdiagram\b", re.I)),
    ("chart_or_plot", re.compile(r"\bcurve\b|\broc\b|\bloss\b|\baccuracy\b|\bplot\b|\bbar\b|\bdistribution\b|\bconfusion\b|\bboxplot\b", re.I)),
    ("qualitative_image", re.compile(r"\bsegmentation\b|\bmri\b|\bct\b|\bimage\b|\bexample\b|\bvisualiz", re.I)),
]


def classify_caption(text: str) -> list[str]:
    hits = [name for name, pat in CATEGORY_RULES if pat.search(text)]
    return hits or ["other"]


def search_epmc_oa(query: str, page_size: int = 25) -> list[dict]:
    params = urllib.parse.urlencode({
        "query": f"({query}) AND OPEN_ACCESS:y",
        "format": "json",
        "pageSize": str(page_size),
    })
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "ModelViz-FigureStudy/0.9.2"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8")).get("resultList", {}).get("result", [])


def fetch_jats_figures(pmcid: str) -> tuple[str | None, list[dict]]:
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    req = urllib.request.Request(url, headers={"User-Agent": "ModelViz-FigureStudy/0.9.2"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read()
    root = ET.fromstring(raw)

    # Extract article-level license text/href if present in JATS <permissions>
    license_url: str | None = None
    for elem in root.iter():
        if elem.tag.endswith("license"):
            for k, v in elem.attrib.items():
                if k.endswith("href") and v:
                    license_url = v
                    break
            if license_url:
                break

    figs: list[dict] = []
    for fig in root.iter():
        if not fig.tag.endswith("fig"):
            continue
        fid = fig.attrib.get("id", "")
        lbl = ""
        cap_parts: list[str] = []
        for child in fig:
            tag = child.tag.split("}", 1)[-1]
            if tag == "label":
                lbl = "".join(child.itertext()).strip()
            elif tag == "caption":
                cap_parts.append(" ".join("".join(child.itertext()).split()))
        caption = " ".join(cap_parts).strip()
        if not caption:
            continue
        figs.append({
            "pmcid": pmcid,
            "fig_id": fid,
            "label": lbl,
            "caption": caption[:600],
            "categories": classify_caption(caption),
            "source_url": url,
            "license": license_url,
            "image_downloaded": False,
        })
    return license_url, figs


STRATIFIED_QUERIES: list[tuple[str, str, int]] = [
    ("u_net", '"U-Net" AND segmentation', 22),
    ("cnn", '"ResNet" OR "convolutional neural network" classification', 22),
    ("transformer", '"transformer architecture" OR "vision transformer"', 22),
    ("gnn", '"graph neural network" OR "graph convolutional network"', 20),
    ("multimodal", '"multimodal" AND "deep learning" architecture', 18),
    ("signal_processing", '"signal processing" AND "deep learning" EEG OR ECG', 18),
]


def main() -> int:
    seen_pmcids: set[str] = set()
    parsed_papers = 0
    attempted_papers = 0
    failed_fetches = 0
    target_papers = 100
    all_figs: list[dict] = []
    by_cat: dict[str, int] = {}
    by_query: dict[str, int] = {}
    by_license: dict[str, int] = {}

    for domain, query, page_size in STRATIFIED_QUERIES:
        if parsed_papers >= target_papers:
            break
        try:
            results = search_epmc_oa(query, page_size=page_size)
        except Exception as exc:
            print(f"  [warn] search failed for {domain}: {exc}", flush=True)
            continue
        batch = []
        for rec in results:
            pmcid = rec.get("pmcid")
            if not pmcid or pmcid in seen_pmcids:
                continue
            seen_pmcids.add(pmcid)
            batch.append(rec)
        attempted_papers += len(batch)
        domain_parsed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            future_map = {
                pool.submit(fetch_jats_figures, rec["pmcid"]): rec for rec in batch
            }
            for fut in concurrent.futures.as_completed(future_map):
                rec = future_map[fut]
                try:
                    lic, figs = fut.result()
                except Exception:
                    failed_fetches += 1
                    continue
                if figs and parsed_papers < target_papers:
                    parsed_papers += 1
                    domain_parsed += 1
                    lic_key = lic or "unspecified"
                    by_license[lic_key] = by_license.get(lic_key, 0) + 1
                    for f in figs:
                        f["doi"] = rec.get("doi")
                        f["title"] = rec.get("title")
                        f["year"] = rec.get("pubYear")
                        f["journal"] = rec.get("journalTitle")
                        f["query_domain"] = domain
                        for c in f["categories"]:
                            by_cat[c] = by_cat.get(c, 0) + 1
                    all_figs.extend(figs)
        by_query[domain] = domain_parsed
        print(f"  {domain:<20s}: parsed {domain_parsed:2d} papers (total={parsed_papers}, figs={len(all_figs)}, failed={failed_fetches})", flush=True)

    out_dir = ROOT / "figure_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "epmc_figures_metadata.json").write_text(
        json.dumps(all_figs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "source": "Europe PMC Open Access JATS XML (captions/metadata only; zero copyrighted images copied)",
        "classification_mode": "multi-label (a single caption can match multiple categories; category counts sum to more than total figures)",
        "full_texts_attempted": attempted_papers,
        "full_texts_parsed": parsed_papers,
        "full_texts_failed": failed_fetches,
        "figures_extracted_metadata": len(all_figs),
        "figures_downloaded": 0,
        "figures_manually_inspected": 0,
        "by_query_domain": by_query,
        "by_license": dict(sorted(by_license.items(), key=lambda kv: kv[1], reverse=True)),
        "by_category": dict(sorted(by_cat.items(), key=lambda kv: kv[1], reverse=True)),
        "total_category_assignments": sum(by_cat.values()),
    }
    (out_dir / "figure_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Parsed {parsed_papers}/{attempted_papers} JATS XML full texts -> extracted {len(all_figs)} figure captions.")
    print("Top categories (multi-label):", dict(list(summary["by_category"].items())[:8]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
