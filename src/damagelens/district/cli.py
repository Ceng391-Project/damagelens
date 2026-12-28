import argparse
import csv
import json
import webbrowser
from datetime import datetime, UTC
from pathlib import Path

from .. import REPO_ROOT, RUNS_DIR
from .boundaries import DISTRICT_DIR, fetch_boundaries, load_boundaries
from .page import build_page
from .stats import MIN_COVERAGE, district_index, district_table, label_layers, scene_total

LABELS = REPO_ROOT / "labels"


def write_csv(path: Path, rows: list[dict]):
    flat = [{**{k: v for k, v in r.items() if not isinstance(v, dict)}, **{f"{s}_{k}": v for s in ("model", "labels") for k, v in r.get(s, {}).items()}}
            for r in rows]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # the BOM lets Excel read the Turkish names
        w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)


def run_boundaries(name: str):
    m = json.load(open(LABELS / name / "manifest.json"))
    fc = fetch_boundaries(m); idx = district_index(fc, m)
    fc["features"] = [f for k, f in enumerate(fc["features"], 1) if (idx == k).any()]
    DISTRICT_DIR.mkdir(parents=True, exist_ok=True); out = DISTRICT_DIR / f"{name}.geojson"
    out.write_text(json.dumps(fc, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(fc['features'])} neighbourhoods, {(idx > 0).mean():.1%} of the scene, skipped relations {fc['skipped_relations']} -> {out}")


def run_map(a):
    from ..align.compare import raw_area
    m, pre, post = raw_area(a.name)
    fc = load_boundaries(a.name); idx = district_index(fc, m)
    labels = label_layers(LABELS / a.name, m)
    if not labels[1].any():
        labels = None
    prob, thr, model_info = None, 0.5, None
    if not a.no_model:
        from ..mask import DEFAULT
        from ..models import load_model
        from ..summarize import damage_map
        model, meta = load_model(a.model); thr = meta.get("thr", 0.5)
        prob, _ = damage_map(model, pre, post, m["tile"], register=a.register, mask=DEFAULT)
        model_info = dict(name=a.model.parent.name, thr=thr, register=a.register, snow_mask=DEFAULT.to_dict())
    if prob is None and labels is None:
        raise SystemExit(f"{a.name} has no finished label tiles; run without --no-model")
    summary = dict(area=a.name, level="pixel, share of the assessed area", created=datetime.now(UTC).isoformat(timespec="seconds"),
                   pre_date=m["pre_date"], post_date=m["post_date"], gsd=m["gsd"], imagery=m["source"], boundaries=fc["source"],
                   osm_timestamp=fc["osm_timestamp"], model=model_info, min_coverage=MIN_COVERAGE, scene=scene_total(idx, m, prob, thr, labels),
                   districts=district_table(fc, m, idx, prob, thr, labels))
    for s in ("model", "labels"):
        summary["scene"].get(s, {}).pop("ranked", None)
    out = a.out or RUNS_DIR / "district" / a.name; out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(out / "districts.csv", summary["districts"])
    (out / "map.html").write_text(build_page(m, summary, fc, idx, pre, post, prob, thr, labels), encoding="utf-8")
    print(json.dumps(summary["scene"], indent=1)); print("->", out / "map.html")
    if a.open:
        webbrowser.open((out / "map.html").resolve().as_uri())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="damagelens-district", description="Damage summary per neighbourhood (mahalle) and a map page")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("boundaries", help="download the neighbourhood boundaries of an area from OpenStreetMap")
    b.add_argument("name", help="area under labels/, e.g. antakya-center")
    p = sub.add_parser("map", help="write summary.json, districts.csv and a self-contained map.html")
    p.add_argument("name", help="area under labels/, e.g. antakya-center")
    p.add_argument("--model", type=Path, default=RUNS_DIR / "kate_robust" / "model.pt")
    p.add_argument("--no-model", action="store_true", help="hand labels only")
    p.add_argument("--register", action="store_true", help="per-tile phase correlation; off because it does not help on raw Maxar (docs/alignment.md)")
    p.add_argument("--out", type=Path, help="default runs/district/<name>")
    p.add_argument("--open", action="store_true", help="open the map in the browser")
    a = ap.parse_args(argv)
    run_boundaries(a.name) if a.cmd == "boundaries" else run_map(a)


if __name__ == "__main__":
    main()
