"""Audits Europe PMC OA full-text retrieval failures and article-level licenses.

Produces:
- figure_analysis/retrieval_failure_audit.json
- Updates license coverage honesty notes without downloading copyrighted images.
"""

from __future__ import annotations

import concurrent.futures
import json
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DOMAINS = [
    ("u_net", '"U-Net" AND segmentation', 22),
    ("cnn", '"ResNet" OR "convolutional neural network" classification', 22),
    ("transformer", '"transformer architecture" OR "vision transformer"', 22),
    ("gnn", '"graph neural network" OR "graph convolutional network"', 20),
    ("multimodal", '"multimodal" AND "deep learning" architecture', 18),
    ("signal_processing", '"signal processing" AND "deep learning" EEG OR ECG', 18),
]


def search_epmc(query: str, page_size: int) -> list[dict]:
    params = urllib.parse.urlencode({
        "query": f"({query}) AND OPEN_ACCESS:y",
        "format": "json",
        "pageSize": str(page_size),
    })
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "ModelViz-Audit/0.9.3"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8")).get("resultList", {}).get("result", [])


def probe_pmcid(rec: dict, domain: str) -> dict:
    pmcid = rec.get("pmcid")
    base = {
        "pmcid": pmcid,
        "doi": rec.get("doi"),
        "title": rec.get("title"),
        "year": rec.get("pubYear"),
        "domain": domain,
        "api_license": rec.get("license"),
        "is_oa": rec.get("isOpenAccess"),
    }
    if not pmcid:
        return {**base, "status": "missing_pmcid"}
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    req = urllib.request.Request(url, headers={"User-Agent": "ModelViz-Audit/0.9.3"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = resp.read()
    except TimeoutError:
        return {**base, "status": "timeout"}
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {**base, "status": "missing_full_text", "http_code": exc.code}
        return {**base, "status": "http_error", "http_code": exc.code}
    except urllib.error.URLError as exc:
        reason = str(exc.reason).lower()
        if "timed out" in reason or "timeout" in reason:
            return {**base, "status": "timeout"}
        return {**base, "status": "http_error", "error": str(exc.reason)[:120]}
    except Exception as exc:
        return {**base, "status": "other", "error": type(exc).__name__}

    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return {**base, "status": "invalid_xml"}

    fig_count = sum(1 for el in root.iter() if el.tag.endswith("fig"))
    lic_p = ""
    for el in root.iter():
        if el.tag.endswith("license-p"):
            lic_p = " ".join("".join(el.itertext()).split())[:200]
            break
    if fig_count == 0:
        return {**base, "status": "no_figure_elements", "xml_license_p": lic_p or None}
    return {
        **base,
        "status": "parsed_ok",
        "fig_elements": fig_count,
        "xml_license_p": lic_p or None,
    }


def main() -> int:
    seen: set[str] = set()
    existing_figs = json.loads((ROOT / "figure_analysis" / "epmc_figures_metadata.json").read_text(encoding="utf-8"))
    already_ok = {f["pmcid"] for f in existing_figs if f.get("pmcid")}

    to_probe: list[tuple[dict, str]] = []
    search_licenses: dict[str, int] = {}
    missing_pmcid_records: list[dict] = []
    for domain, query, page_size in DOMAINS:
        try:
            recs = search_epmc(query, page_size)
        except Exception as exc:
            print(f"[warn] search failed {domain}: {exc}", flush=True)
            continue
        for rec in recs:
            pmcid = rec.get("pmcid")
            lic = (rec.get("license") or "unspecified").strip().lower()
            search_licenses[lic] = search_licenses.get(lic, 0) + 1
            if not pmcid:
                missing_pmcid_records.append({"doi": rec.get("doi"), "domain": domain, "status": "missing_pmcid"})
                continue
            if pmcid in seen or pmcid in already_ok:
                continue
            seen.add(pmcid)
            to_probe.append((rec, domain))

    print(f"Already parsed OK: {len(already_ok)}; probing {len(to_probe)} non-parsed/new PMCIDs...", flush=True)
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(probe_pmcid, rec, domain) for rec, domain in to_probe]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    by_status: dict[str, int] = {}
    by_domain_status: dict[str, dict[str, int]] = {}
    for r in results:
        st = r["status"]
        dm = r["domain"]
        by_status[st] = by_status.get(st, 0) + 1
        by_domain_status.setdefault(dm, {})
        by_domain_status[dm][st] = by_domain_status[dm].get(st, 0) + 1

    audit = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "already_parsed_pmcids": len(already_ok),
        "probed_non_parsed_pmcids": len(results),
        "missing_pmcid_in_search": len(missing_pmcid_records),
        "failure_breakdown": dict(sorted(by_status.items(), key=lambda kv: kv[1], reverse=True)),
        "by_domain": by_domain_status,
        "search_api_licenses": dict(sorted(search_licenses.items(), key=lambda kv: kv[1], reverse=True)),
        "records": results,
    }
    out = ROOT / "figure_analysis" / "retrieval_failure_audit.json"
    out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Failure breakdown:", audit["failure_breakdown"], flush=True)
    print("Search API licenses:", audit["search_api_licenses"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
