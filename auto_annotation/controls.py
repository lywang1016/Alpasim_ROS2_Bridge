# SPDX-License-Identifier: Apache-2.0
"""Generate independent light and sign observations in one atomic report."""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools import jepa_sync as sync

from auto_annotation import lights, signs
from auto_annotation.classifier import Classifier
from auto_annotation.sign_detector import Detector


def process(report, meta, portable, net, args, light_stats):
    key = lights.identity(meta)
    cid = key["clip_id"]
    src = report / cid
    dst = args.output / cid
    links = ci.read_json(src / "map_links.json")
    if lights.identity(links) != key or lights.identity(light_stats) != key:
        raise ValueError(f"Different scene or recording in {cid}")
    inventory = signs.inventory_for(links["objects"], meta)
    table = dict(
        **key,
        signs=inventory,
        source="Step 6A static map. Projection does not establish visibility.",
    )
    ci.atomic_json(dst / "sign_inventory.json", table)
    images = lights.Images(report, meta, portable, args.output)
    history = lights.History(args.confirm, decoder=lambda _: [])
    stats, ui = signs.initial(key, inventory)
    frames = sync.lines(src / "projections.jsonl")
    aligned = sync.lines(dst / "lights.jsonl")
    n = 0
    with (dst / "signs.jsonl").open("x", encoding="utf8") as stream:
        for row, light in zip(frames, aligned, strict=True):
            if any(lights.identity(r) != key for r in [row, light]) or any(
                row[k] != light[k] for k in ["index", "stamp_ns"]
            ):
                raise ValueError(f"Divergent light and sign frame in {cid}")
            frame = signs.review_frame(
                row, images, net, inventory, history, args.sign_threshold, stats, ui
            )
            stream.write(
                json.dumps(dict(**key, **frame), separators=(",", ":"), allow_nan=False)
                + "\n"
            )
            n += 1
            if n % 50 == 0:
                print(f"{cid} · signs {n}/{meta['processed']} frames", flush=True)
    if (
        n != meta["processed"]
        or store.digest(src / "map_links.json") != light_stats["map_links_sha256"]
        or store.digest(src / "projections.jsonl") != light_stats["projections_sha256"]
    ):
        raise ValueError(f"Step 6A data changed during review of {cid}")
    labels = Counter(
        r["confirmed"]["label"] for values in ui["by_tag"].values() for r in values
    )
    result = dict(
        frames=n,
        mapped=len(inventory),
        projected=len(ui["by_tag"]),
        labels=labels,
        **stats,
    )
    print(
        f"{cid} · mapped signs {len(inventory)} · projected {len(ui['by_tag'])} · "
        f"confirmed sign-frames {stats['confirmed']}/{stats['projected_sign_frames']} · "
        f"unmatched detections {stats['unmatched']}/{stats['detections']}",
        flush=True,
    )
    return result, dict(**ui, stats=result)


def run(args, light_net, sign_net):
    def add_signs(opts, report, chosen, portable, summary):
        summary.update(
            format="traffic-controls-review-6b-v2",
            sign_model=sign_net.metadata,
            sign_settings=dict(
                score=opts.sign_threshold,
                min_iou=signs.MIN_IOU,
                ambiguity_gap=signs.GAP,
                min_side_px=signs.MIN_SIDE,
                min_score_margin=signs.SCORE_MARGIN,
                confirm=opts.confirm,
            ),
            scope="Per-head and sign observations. Map labels and visual evidence are separate. No lane permission.",
        )
        pages = []
        for meta, stats in zip(chosen, summary["clips"], strict=True):
            stats["signs"], page = process(
                report, meta, portable, sign_net, opts, stats
            )
            pages.append(page)
        focus = opts.focus if (opts.focus or "").startswith("S") else None
        payload = json.dumps(
            dict(clips=pages, focus=focus, settings=summary["sign_settings"]),
            separators=(",", ":"),
            allow_nan=False,
        ).replace("<", "\\u003c")
        template = Path(__file__).with_name("signs.html").read_text(encoding="utf8")
        (opts.output / "signs.html").write_text(
            template.replace("@@DATA@@", payload), encoding="utf8"
        )

    return lights.run(args, light_net, sign_review=add_signs)


def main():
    options = lights.parse(controls=True)
    cv2.setNumThreads(1)
    run(options, Classifier(threads=options.threads), Detector(threads=options.threads))


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        KeyError,
        IndexError,
        cv2.error,
    ) as exc:
        sys.exit(f"Traffic control review stopped: {exc}")
