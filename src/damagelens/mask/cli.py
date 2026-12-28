import argparse
import json
from pathlib import Path

from .. import REPO_ROOT
from .reference import REF_DIR, cut, ensure_tiles, load_manifest, new_manifest

OUT = REPO_ROOT / "outputs" / "mask"


def add_tile(tile_id, lon, lat, post_date, kind, split, pre_date=None, post_catalog=None, ref_dir=REF_DIR):
    from PIL import Image

    from ..data.maxar import items_near, load_index
    index = load_index()
    pre_d, post_d = items_near(index, lon, lat)
    post = [m for m in post_d.get(post_date, []) if not post_catalog or m["id"].endswith(post_catalog)]
    if not post:
        raise SystemExit(f"no {post_date} scene near {lon}, {lat}")
    f = ref_dir / "manifest.json"
    m = load_manifest(ref_dir) if f.exists() else new_manifest()
    if any(t["id"] == tile_id for t in m["tiles"]):
        raise SystemExit(f"{tile_id} is already in the manifest")
    t = dict(id=tile_id, kind=kind, split=split, lon=lon, lat=lat, post_date=post_date, pre_date=pre_date,
             post_items=[x["id"] for x in post], pre_items=[x["id"] for x in pre_d.get(pre_date, [])] if pre_date else [],
             post_cloud=[x.get("cloud") for x in post])
    pre_img, post_img = cut(t, index, m["gsd"], m["crs"])
    # a scene's bbox can overlap the tile while its pixels do not
    for name, img in (("post", post_img), ("pre", pre_img)):
        if img is not None and (img.max(-1) > 0).mean() < 0.9:
            raise SystemExit(f"{name} image covers less than 90 % of the tile; pick another date or location")
    m["tiles"].append(t)
    (ref_dir / "tiles").mkdir(parents=True, exist_ok=True)
    Image.fromarray(post_img).save(ref_dir / "tiles" / f"{tile_id}_post.png")
    if pre_img is not None:
        Image.fromarray(pre_img).save(ref_dir / "tiles" / f"{tile_id}_pre.png")
    json.dump(m, open(f, "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="damagelens-mask", description="Snow/cloud mask: reference set, calibration and effect on damage maps")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="add a 512 px tile to the reference set (reference/snowcloud/manifest.json)")
    a.add_argument("id"); a.add_argument("--lon", type=float, required=True); a.add_argument("--lat", type=float, required=True)
    a.add_argument("--post-date", required=True); a.add_argument("--pre-date")
    a.add_argument("--post-catalog", help="keep only post scenes whose id ends with this catalog id")
    a.add_argument("--kind", choices=["cloud", "urban"], required=True); a.add_argument("--split", choices=["tune", "holdout"], required=True)
    s = sub.add_parser("serve", help="open the labeling UI for the reference set (regenerates missing tiles)")
    s.add_argument("--port", type=int, default=8766)
    sub.add_parser("status", help="annotation progress of the reference set")
    c = sub.add_parser("calibrate", help="grid-search the mask parameters on the tune tiles; writes JSON")
    c.add_argument("--max-damage-masked", type=float, default=0.01, help="largest share of KATE-CD validation damage pixels the mask may hide")
    c.add_argument("--out", type=Path, default=OUT / "calibration.json")
    g = sub.add_parser("grid-check", help="tune score of a wider parameter grid (holdout untouched); writes JSON")
    g.add_argument("--params", type=Path, default=OUT / "calibration.json"); g.add_argument("--out", type=Path, default=OUT / "grid_check.json")
    e = sub.add_parser("effect", help="effect of the mask on a model's damage predictions; writes JSON")
    e.add_argument("--model", type=Path, required=True); e.add_argument("--params", type=Path, default=OUT / "calibration.json")
    e.add_argument("--out", type=Path, default=OUT / "effect.json")
    e.add_argument("--splits", nargs="+", choices=["validation", "test"], default=["validation"], help="KATE-CD splits to score")
    f = sub.add_parser("figure", help="draw the mask against the reference on every tile")
    f.add_argument("--params", type=Path, default=OUT / "calibration.json"); f.add_argument("--out", type=Path, default=OUT / "reference.png")
    args = ap.parse_args(argv)

    if args.cmd == "add":
        add_tile(args.id, args.lon, args.lat, args.post_date, args.kind, args.split, args.pre_date, args.post_catalog)
        print(f"{args.id} -> {REF_DIR / 'tiles'}")
    elif args.cmd == "serve":
        from ..label.server import serve
        ensure_tiles(); serve(REF_DIR, args.port)
    elif args.cmd == "status":
        m = load_manifest()
        for t in m["tiles"]:
            f = REF_DIR / "annotations" / f"{t['id']}.json"
            ann = json.load(open(f)) if f.exists() else dict(status="todo", polygons=[])
            print(f"{t['id']:<24} {t['kind']:<6} {t['split']:<8} {ann['status']:<5} {len(ann['polygons'])} polygons")
    elif args.cmd == "calibrate":
        from .calibrate import calibrate
        calibrate(args.max_damage_masked, args.out)
    elif args.cmd == "grid-check":
        from .calibrate import grid_check
        grid_check(args.params, out=args.out)
    elif args.cmd == "effect":
        from .calibrate import effect
        effect(args.model, args.params, args.out, tuple(args.splits))
    elif args.cmd == "figure":
        from .calibrate import figure
        figure(args.params, args.out)


if __name__ == "__main__":
    main()
