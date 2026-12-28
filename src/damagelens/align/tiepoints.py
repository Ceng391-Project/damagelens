"""Hand-marked tie points between raw pre and post Maxar tiles (#5).

They give a real reference for the residual misregistration after alignment: a method is good when it maps each
point clicked in the pre tile onto the same point clicked in the post tile.

    uv run damagelens-tiepoints --area antakya-center

Click a ground point in the PRE tile: both panels zoom in around it (the POST panel already shifted by the offset of
the points marked so far, shown as a cyan circle). Click again in PRE to refine, then click the same point in POST.
Mark 4-8 points spread over the tile. Keys: f = full view, u = undo, d = delete the point under the mouse, n = next tile, p = previous tile,
s = mark the tile unusable, q = save and quit. While a toolbar tool (magnifier, pan) is active, clicks add no points.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .. import REPO_ROOT

# 5 inner tiles per 8 x 8 area, spread over the scene (edge tiles are avoided because mosaics can have gaps there)
DEFAULT_TILES = (10, 19, 28, 37, 45)
ZOOM = 64  # half-width (px) of the zoomed view


def tiepoint_dir(area: str, labels=REPO_ROOT / "labels") -> Path:
    return labels / area / "tiepoints"


def load_points(area: str, tile_id: str, labels=REPO_ROOT / "labels") -> dict:
    f = tiepoint_dir(area, labels) / f"{tile_id}.json"
    return json.load(open(f)) if f.exists() else dict(tile=tile_id, area=area, status="todo", points=[])


def residual(model, pre_pts: np.ndarray, post_pts: np.ndarray) -> np.ndarray:
    # distance (px) between where `model` sends each pre point and the matching post point; model None = no alignment
    mapped = pre_pts if model is None else model(pre_pts)
    return np.linalg.norm(mapped - post_pts, axis=1)


def mark(area: str, tiles=None):
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    from .compare import raw_area
    m, pre, post = raw_area(area); k = m["tile"]
    chosen = [m["tiles"][i] for i in (tiles or DEFAULT_TILES)]
    out = tiepoint_dir(area); out.mkdir(parents=True, exist_ok=True)
    state = dict(i=0, pending=None, rec=None)

    for key in ("keymap.pan", "keymap.save", "keymap.quit", "keymap.back", "keymap.forward"):
        plt.rcParams[key] = []  # free p, s, q and arrow keys for the tool
    fig, (ax_pre, ax_post) = plt.subplots(1, 2, figsize=(15, 7.8))

    def save():
        rec = state["rec"]
        if rec["points"] and rec["status"] == "todo":
            rec["status"] = "in progress"
        json.dump(rec, open(out / f"{rec['tile']}.json", "w"), indent=1)

    def offset():
        # median offset of the pairs marked so far on this tile; only the user's own clicks, never an estimator's output
        pts = state["rec"]["points"]
        return np.median([np.subtract(p["post"], p["pre"]) for p in pts], axis=0) if pts else np.zeros(2)

    def zoom(centre_pre=None):
        for ax, c0 in ((ax_pre, centre_pre), (ax_post, None if centre_pre is None else np.add(centre_pre, offset()))):
            if c0 is None:
                ax.set_xlim(-0.5, k - 0.5); ax.set_ylim(k - 0.5, -0.5)
            else:
                ax.set_xlim(c0[0] - ZOOM, c0[0] + ZOOM); ax.set_ylim(c0[1] + ZOOM, c0[1] - ZOOM)

    def show():
        t = chosen[state["i"]]; r, c = t["row"], t["col"]
        state["rec"] = load_points(area, t["id"]) | dict(pre_date=m["pre_date"], post_date=m["post_date"], row=r, col=c)
        state["pending"] = None
        for ax, img, name in ((ax_pre, pre, f"PRE {m['pre_date']} (raw)"), (ax_post, post, f"POST {m['post_date']}")):
            ax.clear(); ax.imshow(img[r:r + k, c:c + k]); ax.set_title(name)
        redraw()

    def redraw():
        for a in (ax_pre, ax_post):
            for artist in list(a.lines) + list(a.texts):
                artist.remove()
        for n, p in enumerate(state["rec"]["points"], 1):
            for ax, (x, y) in ((ax_pre, p["pre"]), (ax_post, p["post"])):
                ax.plot(x, y, "+", c="yellow", ms=14, mew=2); ax.text(x + 6, y - 6, str(n), c="yellow", fontsize=11, weight="bold")
        if state["pending"]:
            ax_pre.plot(*state["pending"], "x", c="red", ms=14, mew=2)
            if state["rec"]["points"]:
                ax_post.plot(*np.add(state["pending"], offset()), "o", mfc="none", c="cyan", ms=28, mew=1.5)
        rec = state["rec"]
        fig.suptitle(f"{area}  tile {state['i'] + 1}/{len(chosen)}  {rec['tile']}  status: {rec['status']}  points: {len(rec['points'])}"
                     "\nclick PRE (zooms in), click again to refine, then the same point in POST  |  f full view  u undo  d delete point under mouse  n next  p prev  s unusable  q quit")
        fig.canvas.draw_idle()

    def on_click(e):
        if fig.canvas.toolbar.mode or e.inaxes is None or e.button != 1:
            return
        if e.inaxes is ax_pre:
            first = state["pending"] is None
            state["pending"] = [float(e.xdata), float(e.ydata)]
            if first:
                zoom(state["pending"])
        elif e.inaxes is ax_post and state["pending"]:
            state["rec"]["points"].append(dict(pre=state["pending"], post=[float(e.xdata), float(e.ydata)]))
            state["pending"] = None; save(); zoom()
        redraw()

    def on_key(e):
        rec = state["rec"]
        if e.key == "f":
            state["pending"] = None; zoom(); redraw()
        elif e.key == "u":
            if state["pending"]:
                state["pending"] = None; zoom()
            elif rec["points"]:
                rec["points"].pop(); save()
            redraw()
        elif e.key == "d" and e.inaxes in (ax_pre, ax_post) and rec["points"]:
            side = "pre" if e.inaxes is ax_pre else "post"
            dist = [np.hypot(p[side][0] - e.xdata, p[side][1] - e.ydata) for p in rec["points"]]
            if min(dist) < 15:
                rec["points"].pop(int(np.argmin(dist))); save(); redraw()
        elif e.key in ("n", "p"):
            if len(rec["points"]) >= 4 and rec["status"] != "unusable":
                rec["status"] = "done"
            save(); state["i"] = (state["i"] + (1 if e.key == "n" else -1)) % len(chosen); show()
        elif e.key == "s":
            rec["status"] = "unusable"; save(); redraw()
        elif e.key == "q":
            if len(rec["points"]) >= 4 and rec["status"] != "unusable":
                rec["status"] = "done"
            save(); plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    show(); plt.tight_layout(); plt.show()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mark tie points between raw pre and post Maxar tiles")
    ap.add_argument("--area", required=True, help="labelling area, e.g. antakya-center")
    ap.add_argument("--tiles", type=int, nargs="*", help=f"tile indices in the manifest (default {list(DEFAULT_TILES)})")
    a = ap.parse_args(argv)
    mark(a.area, a.tiles)


if __name__ == "__main__":
    main()
