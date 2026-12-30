"""Freeze reviewed web sessions and benchmark the current pipeline offline."""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory
from uuid import UUID

import numpy as np
from PIL import Image

from card_grader.analysis import analyze_card
from card_grader.vision.images import SOURCE_FILENAMES
from card_grader.manual.manual_damage import REGIONS, section_name

AXES = ("horizontal", "vertical")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mask(path):
    with Image.open(path) as image:
        a = np.asarray(image)
    if a.ndim != 2 or not np.isin(a, [0, 255]).all():
        raise ValueError(f"Invalid binary mask: {path}")
    return a == 255


def entry(report, name):
    return report.get(section_name(name), {}).get("regions", {}).get(name, {})


def freeze(folder, root, card, light, angle, reviewed):
    session = read(folder / "session.json")
    rev = (
        str(UUID(session["active_revision"]))
        if session.get("active_revision")
        else None
    )
    results = (folder / "revisions" / rev if rev else folder) / "results"
    ref = read(results / "report.json")
    if not card.strip() or ref["card_side"] not in ("front", "back"):
        raise ValueError("Provide physical card ID and select front/back in the app")
    if (
        ref["geometry_source"] != "manual"
        or ref["centering"].get("method") != "manual_inner_borders_v1"
    ):
        raise ValueError("Save outer geometry first, then manual inner borders")
    filename = session["source_file"]
    if (
        filename not in SOURCE_FILENAMES
        or digest(folder / filename) != session["source_sha256"]
    ):
        raise ValueError("Source file mismatch")
    names = sorted(
        set(reviewed)
        | {n for n in REGIONS if entry(ref, n).get("measurement_source") == "manual"}
    )
    root.mkdir(exist_ok=True, parents=True)
    target = root / session["source_sha256"]
    if target.exists():
        raise ValueError("Duplicate photo")
    with TemporaryDirectory(dir=root) as temp:
        out = Path(temp) / "sample"
        out.mkdir()
        shutil.copyfile(folder / filename, out / filename)
        for name in names:
            if entry(ref, name).get("status") != "measured":
                raise ValueError(f"Unavailable region: {name}")
            path = results / section_name(name) / f"{name}_mask.png"
            mask(path)
            shutil.copyfile(path, out / f"{name}.png")
        write(
            out / "reference.json",
            {
                "card": card,
                "light": light,
                "angle": angle,
                "regions": names,
                "source": filename,
                "revision": rev,
                "report": ref,
            },
        )
        out.rename(target)
    return target


def counts(pred, truth):
    if pred.shape != truth.shape:
        raise ValueError("Mask dimensions changed")
    return {
        "tp": int((pred & truth).sum()),
        "fp": int((pred & ~truth).sum()),
        "fn": int((~pred & truth).sum()),
    }


def scores(items):
    tp, fp, fn = (sum(x[k] for x in items) for k in ("tp", "fp", "fn"))

    def ratio(a, b):
        return a / b if b else None

    return {
        "n": len(items),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "iou": ratio(tp, tp + fp + fn),
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "both_empty": sum(not any(x.values()) for x in items),
    }


def evaluate(folder):
    data = read(folder / "reference.json")
    ref = data.pop("report")
    source = folder / data["source"]
    if digest(source) != folder.name:
        raise ValueError("Source hash mismatch")
    side = ref["card_side"]
    with Image.open(source) as image:
        resolution = max(image.size)
    row = dict(
        data, photo=folder.name, side=side, long_px=resolution, masks={}, errors={}
    )
    with TemporaryDirectory() as temp:
        base = Path(temp)
        try:
            auto = analyze_card(
                source, base / "auto", side=side, rotate_180=ref["rotation_180"]
            )
        except ValueError as exc:
            row["errors"]["geometry"] = str(exc)
        else:
            corners = np.array(ref["corners"])
            distances = np.linalg.norm(np.array(auto["corners"]) - corners, axis=1)
            row["corner_error_px"] = distances.tolist()
            row["outer_mean_px"] = float(distances.mean())
            row["outer_pct_diagonal"] = float(
                100 * distances.mean() / np.linalg.norm(corners[0] - corners[2])
            )
            center = auto["centering"]
            row["provisional"] = center.get("provisional", False)
            for axis in AXES:
                if center.get(axis) is not None:
                    row[axis] = center[axis][0]
                    row[axis + "_error_pp"] = row[axis] - ref["centering"][axis][0]
        # Reference corners already include rotation. Keep the crop grid fixed.
        output = base / "fixed"
        try:
            fixed = analyze_card(
                source,
                output,
                side=side,
                source_corners=ref["corners"],
                whitening_enabled=bool(data["regions"]),
                edge_whitening=bool(data["regions"]),
            )
        except ValueError as exc:
            row["errors"]["fixed"] = str(exc)
        else:
            for axis in AXES:
                value = fixed["centering"].get(axis)
                if value is not None:
                    row[axis + "_fixed_error_pp"] = value[0] - ref["centering"][axis][0]
                    if axis in row:
                        row[axis + "_geometry_delta_pp"] = row[axis] - value[0]
            for n in data["regions"]:
                if entry(fixed, n).get("status") != "measured":
                    row["errors"][n] = "unavailable"
                    continue
                pred = mask(output / section_name(n) / f"{n}_mask.png")
                row["masks"][n] = counts(pred, mask(folder / f"{n}.png"))
    return row


def summary(rows):
    result = {"n": len(rows), "cards": len({r["card"] for r in rows})}
    for key in (
        "outer_mean_px",
        "outer_pct_diagonal",
        *(
            a + suffix
            for a in AXES
            for suffix in ("_error_pp", "_fixed_error_pp", "_geometry_delta_pp")
        ),
    ):
        vals = [abs(r[key]) for r in rows if key in r]
        result[key] = {
            "n": len(vals),
            "coverage": len(vals) / len(rows),
            "mae": mean(vals) if vals else None,
        }
    for section in ("whitening", "edge_whitening"):
        items = [
            v for r in rows for n, v in r["masks"].items() if section_name(n) == section
        ]
        result[section] = dict(
            scores(items),
            reviewed=sum(
                section_name(n) == section for r in rows for n in r["regions"]
            ),
        )
    return result


def benchmark(root):
    rows = [evaluate(p.parent) for p in sorted(root.glob("*/reference.json"))]
    if not rows:
        raise ValueError("No frozen samples")
    groups = {}
    for key in ("side", "light", "angle", "long_px"):
        buckets = defaultdict(list)
        for r in rows:
            buckets[str(r[key])].append(r)
        groups[key] = {k: summary(v) for k, v in buckets.items()}
    repeats = []
    for card, side in sorted({(r["card"], r["side"]) for r in rows}):
        batch = [r for r in rows if (r["card"], r["side"]) == (card, side)]
        if len(batch) < 2:
            continue
        item = {"card": card, "side": side, "n": len(batch)}
        for axis in AXES:
            vals = [r[axis] for r in batch if axis in r]
            item[axis] = {
                "n": len(vals),
                "std_pp": pstdev(vals) if len(vals) > 1 else None,
                "range_pp": max(vals) - min(vals) if len(vals) > 1 else None,
            }
        repeats.append(item)
    return {
        "overall": summary(rows),
        "groups": groups,
        "repeats": repeats,
        "photos": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/measurement"))
    sub = parser.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--web", type=Path, default=Path("runs/web"))
    add = sub.add_parser("add")
    add.add_argument("session", type=Path)
    for key in ("card", "light", "angle"):
        add.add_argument("--" + key, required=True)
    add.add_argument("--reviewed", choices=REGIONS, nargs="+", default=[])
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, default=Path("runs/measurement/report.json"))
    args = parser.parse_args()
    if args.action == "list":
        files = sorted(
            args.web.glob("**/session.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in files:
            meta = read(path)
            print(
                meta["options"]["side"],
                "edited" if meta.get("active_revision") else "original",
                path.parent,
            )
    elif args.action == "add":
        print(
            freeze(
                args.session,
                args.root,
                args.card,
                args.light,
                args.angle,
                args.reviewed,
            )
        )
    else:
        result = benchmark(args.root)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        write(args.out, result)
        print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
