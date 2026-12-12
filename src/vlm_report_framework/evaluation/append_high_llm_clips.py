"""Append 20 high-LLM-score (visual-3) clips in-place to the existing human eval kit.

Preserves bundle_id, CAL_01..03, EVAL_01..40, and AB_01..10 untouched so browser
localStorage and already-completed response JSONs remain 100% intact.

Pure Python 3 standard library — no third-party dependencies required.

Usage:
  python src/vlm_report_framework/evaluation/append_high_llm_clips.py
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import random
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_human_eval import (  # noqa: E402
    IDLE_PHASE,
    clinical_content,
    collect_corpus,
    fmt_window,
)


def _select_high_llm_chunks(
    chunks_all: list[dict],
    judgments: dict[tuple[str, str, str, str], dict],
    models: list[str],
    used: set[tuple[str, str]],
    n_active: int,
    n_idle: int,
    max_per_video: int,
    max_per_phase: int,
    rng: random.Random,
) -> list[dict]:
    """Select n_active + n_idle unused chunks with highest visual-3 scores across models."""
    scored_active: list[dict] = []
    scored_idle: list[dict] = []

    for ch in chunks_all:
        vid, cid = ch["video_id"], ch["chunk_id"]
        if (vid, cid) in used:
            continue
        accs = [judgments[(m, "s3", vid, cid)]["accuracy"] for m in models]
        covs = [judgments[(m, "s3", vid, cid)]["coverage"] for m in models]
        mats = [
            any(it.get("severity") == "material" for it in (judgments[(m, "s3", vid, cid)].get("issues") or []))
            for m in models
        ]
        mean_acc = sum(accs) / len(accs)
        mean_cov = sum(covs) / len(covs)
        rec = dict(ch)
        rec["mean_acc"] = mean_acc
        rec["mean_cov"] = mean_cov
        rec["mean_comb"] = (mean_acc + mean_cov) / 2.0
        rec["n_mat"] = sum(mats)
        if ch["phase"] == IDLE_PHASE:
            scored_idle.append(rec)
        else:
            scored_active.append(rec)

    scored_active.sort(key=lambda c: (-c["mean_comb"], -c["mean_acc"], c["n_mat"], c["video_id"], c["chunk_id"]))
    scored_idle.sort(key=lambda c: (-c["mean_comb"], -c["mean_acc"], c["n_mat"], c["video_id"], c["chunk_id"]))

    vid_counts: collections.Counter[str] = collections.Counter()
    phase_counts: collections.Counter[str] = collections.Counter()
    chosen_keys: set[tuple[str, str]] = set()
    chosen: list[dict] = []

    # Active pass: enforce video and phase caps, relaxing only if necessary
    for v_cap, p_cap in ((max_per_video, max_per_phase), (max_per_video + 1, max_per_phase + 2), (99, 99)):
        for c in scored_active:
            if len(chosen) >= n_active:
                break
            k = (c["video_id"], c["chunk_id"])
            if k in chosen_keys:
                continue
            if vid_counts[c["video_id"]] >= v_cap or phase_counts[c["phase"]] >= p_cap:
                continue
            chosen.append(c)
            chosen_keys.add(k)
            vid_counts[c["video_id"]] += 1
            phase_counts[c["phase"]] += 1
        if len(chosen) >= n_active:
            break

    if len(chosen) < n_active:
        raise RuntimeError(f"Only found {len(chosen)} active chunks, needed {n_active}")

    # Idle pass: prefer distinct videos (0 picks so far first), never duplicate video across idle picks
    idle_vids: set[str] = set()
    chosen_idle: list[dict] = []
    for prefer_zero in (True, False):
        for c in scored_idle:
            if len(chosen_idle) >= n_idle:
                break
            k = (c["video_id"], c["chunk_id"])
            if k in chosen_keys or c["video_id"] in idle_vids:
                continue
            if prefer_zero and vid_counts[c["video_id"]] > 0:
                continue
            chosen_idle.append(c)
            chosen_keys.add(k)
            idle_vids.add(c["video_id"])
            vid_counts[c["video_id"]] += 1

    if len(chosen_idle) < n_idle:
        raise RuntimeError(f"Only found {len(chosen_idle)} idle chunks, needed {n_idle}")

    combined = chosen + chosen_idle
    rng.shuffle(combined)
    return combined


def append_clips(args: argparse.Namespace) -> None:
    repo = Path.cwd()
    kit_dir = repo / args.kit_dir
    key_path = repo / args.key_path
    bundle_path = kit_dir / "blinded_eval_bundle.json"
    clips_dir = repo / args.clips_dir

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))

    if len(bundle["eval"]) != 40:
        raise ValueError(f"Expected 40 existing eval clips before appending, found {len(bundle['eval'])}")

    models = list(key["models"])
    labels = list(bundle["labels"])

    # 1. Backups before modification
    key_bak = key_path.parent / "unblinding_key_40eval_backup.json"
    if not key_bak.exists():
        shutil.copy2(key_path, key_bak)
    bun_bak = key_path.parent / "blinded_eval_bundle_40eval_backup.json"
    if not bun_bak.exists():
        shutil.copy2(bundle_path, bun_bak)

    # 2. Load full corpus & judgments
    chunks_all, reports, judgments = collect_corpus(
        repo=repo,
        clips_dir=clips_dir,
        candidates_dir=repo / "output-candidates",
        judgments_dir=repo / "output-evaluation" / args.run_id / "judgments",
        models=models,
        ab_model=key.get("ab_model") or models[0],
        require_ab=False,
    )

    used = {(it["video_id"], it["chunk_id"]) for it in key["items"].values()}
    rng = random.Random(args.shuffle_seed)
    selected = _select_high_llm_chunks(
        chunks_all=chunks_all,
        judgments=judgments,
        models=models,
        used=used,
        n_active=args.n_active,
        n_idle=args.n_idle,
        max_per_video=args.max_per_video,
        max_per_phase=args.max_per_phase,
        rng=rng,
    )

    # 3. Append EVAL_41..EVAL_60 (keeping bundle_id & existing items untouched)
    start_idx = len(bundle["eval"]) + 1
    added_bytes = 0
    for offset, ch in enumerate(selected):
        idx = start_idx + offset
        item_id = f"EVAL_{idx:02d}"
        vid, cid = ch["video_id"], ch["chunk_id"]
        clip_rel = f"clips/{item_id}.mp4"
        clip_dst = kit_dir / clip_rel
        shutil.copy2(ch["clip_src"], clip_dst)
        added_bytes += clip_dst.stat().st_size

        shuffled_models = list(models)
        rng.shuffle(shuffled_models)

        rep_map = {}
        l2m = {}
        l2s = {}
        v3_map = {}
        for lbl, m in zip(labels, shuffled_models):
            rrec = reports[(m, "s3", vid, cid)]
            jrec = judgments[(m, "s3", vid, cid)]
            rep_map[lbl] = clinical_content(rrec["report"])
            l2m[lbl] = m
            l2s[lbl] = "s3"
            issues = jrec.get("issues") or []
            v3_map[lbl] = {
                "accuracy": jrec["accuracy"],
                "coverage": jrec["coverage"],
                "has_material_error": any(it.get("severity") == "material" for it in issues),
                "issues": issues,
                "unassessable": jrec.get("unassessable") or [],
                "report_hash": jrec.get("report_hash"),
            }

        bundle["eval"].append({
            "item_id": item_id,
            "section": "eval",
            "in_overlap": False,
            "clip_path": clip_rel,
            "phase_id": ch["phase"],
            "phase_name": ch["phase_name"],
            "duration_s": ch["duration_s"],
            "window_str": fmt_window(ch["t_start"], ch["t_end"]),
            "reports": rep_map,
        })
        key["items"][item_id] = {
            "item_id": item_id,
            "section": "eval",
            "in_overlap": False,
            "batch": "high_llm_20",
            "video_id": vid,
            "chunk_id": cid,
            "phase": ch["phase"],
            "phase_name": ch["phase_name"],
            "t_start": round(ch["t_start"], 2),
            "t_end": round(ch["t_end"], 2),
            "duration_s": ch["duration_s"],
            "label_to_model": l2m,
            "label_to_setting": l2s,
            "visual3": v3_map,
        }

    # 4. Write updated bundle, bundle_data.js, index.html, unblinding_key.json, debug_key.js
    bundle_json = json.dumps(bundle, indent=2, ensure_ascii=False)
    bundle_path.write_text(bundle_json, encoding="utf-8")
    (kit_dir / "bundle_data.js").write_text(
        "window.BLINDED_EVAL_BUNDLE = " + bundle_json + ";\n", encoding="utf-8"
    )
    template_path = Path(__file__).resolve().parent / "human_eval_template.html"
    shutil.copy2(template_path, kit_dir / "index.html")

    key_path.write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")

    debug_map = {
        iid: {
            lbl: f"{kitem['label_to_model'][lbl]} ({kitem['label_to_setting'][lbl]})"
            for lbl in kitem["label_to_model"]
        }
        for iid, kitem in key["items"].items()
    }
    llm_map = {
        iid: {
            lbl: {
                "acc": kitem["visual3"][lbl]["accuracy"],
                "cov": kitem["visual3"][lbl]["coverage"],
                "mat": bool(kitem["visual3"][lbl]["has_material_error"]),
                "issues": [
                    {"severity": it.get("severity", "minor"), "reason": it.get("reason", "")}
                    for it in (kitem["visual3"][lbl].get("issues") or [])
                ],
            }
            for lbl in kitem["visual3"]
        }
        for iid, kitem in key["items"].items()
    }
    (key_path.parent / "debug_key.js").write_text(
        "window.DEBUG_MODEL_KEY = " + json.dumps(debug_map, indent=2) + ";\n"
        "window.DEBUG_LLM_SCORES = " + json.dumps(llm_map, indent=2) + ";\n",
        encoding="utf-8",
    )

    # 5. Update sampling_summary.json
    eval_items = [it for it in key["items"].values() if it["section"] == "eval"]
    cal_items = [it for it in key["items"].values() if it["section"] == "calibration"]
    ab_items = [it for it in key["items"].values() if it["section"] == "ab_s3_s1"]
    total_bytes = sum((kit_dir / "clips" / f"{iid}.mp4").stat().st_size for iid in key["items"])
    summary = {
        "bundle_id": bundle["bundle_id"],
        "seed": key.get("seed", 42),
        "models": models,
        "ab_model": key.get("ab_model"),
        "counts": {
            "calibration": len(cal_items),
            "eval": len(eval_items),
            "eval_active": sum(1 for c in eval_items if c["phase"] != IDLE_PHASE),
            "eval_idle": sum(1 for c in eval_items if c["phase"] == IDLE_PHASE),
            "eval_videos_covered": len({c["video_id"] for c in eval_items}),
            "overlap": sum(1 for c in eval_items if c.get("in_overlap")),
            "ab_s3_s1": len(ab_items),
            "total_clips": len(key["items"]),
            "total_clips_mb": round(total_bytes / 1e6, 2),
        },
        "eval_phase_counts": dict(sorted(collections.Counter(c["phase"] for c in eval_items).items())),
        "high_llm_20": {
            "count": len(selected),
            "active": sum(1 for c in selected if c["phase"] != IDLE_PHASE),
            "idle": sum(1 for c in selected if c["phase"] == IDLE_PHASE),
            "phase_counts": dict(sorted(collections.Counter(c["phase"] for c in selected).items())),
            "mean_visual3_acc": round(sum(c["mean_acc"] for c in selected) / len(selected), 3),
            "mean_visual3_cov": round(sum(c["mean_cov"] for c in selected) / len(selected), 3),
            "added_clips_mb": round(added_bytes / 1e6, 2),
        },
        "eval_video_counts": dict(sorted(collections.Counter(c["video_id"] for c in eval_items).items())),
    }
    (key_path.parent / "sampling_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"Appended {len(selected)} high-LLM-score clips (EVAL_{start_idx:02d}..EVAL_{start_idx + len(selected) - 1:02d}).")
    print("high_llm_20 summary:", json.dumps(summary["high_llm_20"], indent=2))
    print("New totals:", json.dumps(summary["counts"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Append 20 high-LLM-score clips in-place to human_eval_kit.")
    ap.add_argument("--kit-dir", default="human_eval_kit")
    ap.add_argument("--key-path", default="human_eval_private/unblinding_key.json")
    ap.add_argument("--clips-dir", default="hf_dataset/clips")
    ap.add_argument("--run-id", default="v21full")
    ap.add_argument("--n-active", type=int, default=18)
    ap.add_argument("--n-idle", type=int, default=2)
    ap.add_argument("--max-per-video", type=int, default=2)
    ap.add_argument("--max-per-phase", type=int, default=4)
    ap.add_argument("--shuffle-seed", type=int, default=4220)
    args = ap.parse_args()
    append_clips(args)


if __name__ == "__main__":
    main()
