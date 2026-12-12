"""Upgrade an existing blinded human evaluation kit in-place by adding a model.

Preserves all existing sampled clips, updates calibration & eval items to include
the new model (reshuffling A..E per clip for true double-blinding), updates
unblinding_key.json + debug_key.js, and migrates an existing rater response
JSON by model identity:
  - Preserves accuracy, coverage, material_error, and note verbatim
  - Clears rank -> None so the rater can re-rank 1..N with the new model
  - Leaves the newly added model blank (pending)

Pure Python 3 standard library — no third-party dependencies required.

Usage:
  python src/vlm_report_framework/evaluation/add_model_to_kit.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_human_eval import (  # noqa: E402
    _instructions_html,
    _instructions_markdown,
    clinical_content,
    load_jsonl_by_chunk,
)


def _has_any_input(rec: dict) -> bool:
    for r in (rec.get("ratings") or {}).values():
        if any(r.get(f) is not None for f in ("accuracy", "coverage", "material_error", "rank")):
            return True
        if (r.get("note") or "").strip():
            return True
    return False


def upgrade_kit(args: argparse.Namespace) -> None:
    repo = Path.cwd()
    kit_dir = repo / args.kit_dir
    key_path = repo / args.key_path
    bundle_path = kit_dir / "blinded_eval_bundle.json"
    resp_in = Path(args.responses_in)
    resp_out = repo / args.responses_out

    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing bundle: {bundle_path}")
    if not key_path.exists():
        raise FileNotFoundError(f"Missing key: {key_path}")
    if not resp_in.exists():
        raise FileNotFoundError(f"Missing responses backup: {resp_in}")

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    old_key = json.loads(key_path.read_text(encoding="utf-8"))
    old_models: list[str] = list(old_key["models"])
    add_model = args.add_model.strip()
    if add_model in old_models:
        raise ValueError(f"Model {add_model!r} is already in key models: {old_models}")

    # 1. Backups first
    key_backup = key_path.parent / f"unblinding_key_{len(old_models)}models_backup.json"
    if not key_backup.exists():
        shutil.copy2(key_path, key_backup)
    resp_backup = key_path.parent / f"rater_rater1_{len(old_models)}models_backup.json"
    shutil.copy2(resp_in, resp_backup)

    # 2. Load reports & visual-3 judgments for the new model across all videos in key
    cand_dir = repo / "output-candidates" / add_model / "s3"
    jud_dir = repo / "output-evaluation" / args.run_id / "judgments"
    vids = sorted({item["video_id"] for item in old_key["items"].values()})
    new_reports_by_vid: dict[str, dict[str, dict]] = {}
    new_judgments_by_vid: dict[str, dict[str, dict]] = {}
    for vid in vids:
        rp = cand_dir / f"{vid}_reports.jsonl"
        jp = jud_dir / f"{vid}.{add_model}.s3.jsonl"
        if not rp.exists():
            raise FileNotFoundError(f"Missing {add_model} reports: {rp}")
        if not jp.exists():
            raise FileNotFoundError(f"Missing {add_model} judgments: {jp}")
        new_reports_by_vid[vid] = load_jsonl_by_chunk(rp)
        new_judgments_by_vid[vid] = load_jsonl_by_chunk(jp)

    # 3. Upgrade calibration & eval items
    new_models = old_models + [add_model]
    new_labels = [chr(ord("A") + i) for i in range(len(new_models))]
    seed_val = old_key.get("seed", 42)
    new_bundle_id = f"cataract-human-eval-seed{seed_val}-{len(new_models)}models"

    rng = random.Random(args.shuffle_seed)
    new_key = json.loads(json.dumps(old_key))
    new_key["bundle_id"] = new_bundle_id
    new_key["models"] = new_models

    bundle["bundle_id"] = new_bundle_id
    bundle["n_models"] = len(new_models)
    bundle["labels"] = new_labels

    model_to_new_label: dict[str, dict[str, str]] = {}

    for sec in ("calibration", "eval"):
        for bitem in bundle[sec]:
            iid = bitem["item_id"]
            kitem = new_key["items"][iid]
            old_kitem = old_key["items"][iid]
            vid, cid = kitem["video_id"], kitem["chunk_id"]

            # Collect existing 4 models' report texts & visual-3 records
            per_model_rep: dict[str, str] = {}
            per_model_v3: dict[str, dict] = {}
            for old_lbl, m in old_kitem["label_to_model"].items():
                per_model_rep[m] = bitem["reports"][old_lbl]
                per_model_v3[m] = old_kitem["visual3"][old_lbl]

            # Add new model's report & visual-3 judgment
            rrec = new_reports_by_vid[vid].get(cid)
            jrec = new_judgments_by_vid[vid].get(cid)
            if not rrec or not jrec or jrec.get("error") or jrec.get("accuracy") is None or jrec.get("coverage") is None:
                raise RuntimeError(f"Incomplete {add_model} data for {iid} ({vid} {cid})")

            per_model_rep[add_model] = clinical_content(rrec["report"])
            issues = jrec.get("issues") or []
            per_model_v3[add_model] = {
                "accuracy": jrec["accuracy"],
                "coverage": jrec["coverage"],
                "has_material_error": any(it.get("severity") == "material" for it in issues),
                "issues": issues,
                "unassessable": jrec.get("unassessable") or [],
                "report_hash": jrec.get("report_hash"),
            }

            # Shuffle all N models independently per clip
            shuffled = list(new_models)
            rng.shuffle(shuffled)

            rep_map = {}
            l2m = {}
            l2s = {}
            v3_map = {}
            m2l = {}
            for lbl, m in zip(new_labels, shuffled):
                rep_map[lbl] = per_model_rep[m]
                l2m[lbl] = m
                l2s[lbl] = "s3"
                v3_map[lbl] = per_model_v3[m]
                m2l[m] = lbl

            bitem["reports"] = rep_map
            kitem["label_to_model"] = l2m
            kitem["label_to_setting"] = l2s
            kitem["visual3"] = v3_map
            model_to_new_label[iid] = m2l

    # 4. Write updated kit files (clips/ remain untouched)
    bundle_json = json.dumps(bundle, indent=2, ensure_ascii=False)
    bundle_path.write_text(bundle_json, encoding="utf-8")
    (kit_dir / "bundle_data.js").write_text(
        "window.BLINDED_EVAL_BUNDLE = " + bundle_json + ";\n", encoding="utf-8"
    )

    template_path = Path(__file__).resolve().parent / "human_eval_template.html"
    shutil.copy2(template_path, kit_dir / "index.html")

    has_ab = len(bundle.get("ab_s3_s1") or []) > 0
    instr_md = _instructions_markdown(len(new_models), new_labels, has_ab)
    (kit_dir / "RATER_INSTRUCTIONS.md").write_text(instr_md, encoding="utf-8")
    (kit_dir / "RATER_INSTRUCTIONS.html").write_text(_instructions_html(instr_md), encoding="utf-8")

    # 5. Write updated unblinding_key.json, debug_key.js, and sampling_summary.json
    key_path.write_text(json.dumps(new_key, indent=2, ensure_ascii=False), encoding="utf-8")
    debug_map = {
        iid: {
            lbl: f"{kitem['label_to_model'][lbl]} ({kitem['label_to_setting'][lbl]})"
            for lbl in kitem["label_to_model"]
        }
        for iid, kitem in new_key["items"].items()
    }
    (key_path.parent / "debug_key.js").write_text(
        "window.DEBUG_MODEL_KEY = " + json.dumps(debug_map, indent=2) + ";\n",
        encoding="utf-8",
    )
    summary_path = key_path.parent / "sampling_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["bundle_id"] = new_bundle_id
        summary["models"] = new_models
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 6. Migrate existing rater responses by model identity
    old_resp = json.loads(resp_in.read_text(encoding="utf-8"))
    new_responses: dict[str, dict] = {}
    migrated_items = 0
    migrated_model_scores = 0

    for iid, old_rec in (old_resp.get("responses") or {}).items():
        old_kitem = old_key["items"].get(iid)
        if not old_kitem:
            continue
        sec = old_kitem["section"]
        if sec == "ab_s3_s1":
            new_responses[iid] = old_rec
            continue
        if not _has_any_input(old_rec):
            continue  # drop completely unrated stubs like EVAL_11

        new_ratings = {
            lbl: {"accuracy": None, "coverage": None, "material_error": None, "rank": None, "note": ""}
            for lbl in new_labels
        }
        for old_lbl, r in (old_rec.get("ratings") or {}).items():
            model = old_kitem["label_to_model"].get(old_lbl)
            if not model:
                continue
            new_lbl = model_to_new_label[iid][model]
            new_ratings[new_lbl] = {
                "accuracy": r.get("accuracy"),
                "coverage": r.get("coverage"),
                "material_error": r.get("material_error"),
                "rank": None,  # cleared for 1..5 re-ranking
                "note": r.get("note", ""),
            }
            if r.get("accuracy") is not None:
                migrated_model_scores += 1
        new_responses[iid] = {
            "allow_tie": bool(old_rec.get("allow_tie", False)),
            "ratings": new_ratings,
        }
        migrated_items += 1

    migrated_payload = {
        "schema_version": old_resp.get("schema_version", "human-eval-v1"),
        "bundle_id": new_bundle_id,
        "rubric_scale": old_resp.get("rubric_scale", "0-3"),
        "rater_id": old_resp.get("rater_id", "rater1"),
        "rater_scope": old_resp.get("rater_scope", "full"),
        "exported_at": old_resp.get("exported_at"),
        "responses": new_responses,
    }
    resp_out.parent.mkdir(parents=True, exist_ok=True)
    resp_out.write_text(json.dumps(migrated_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Upgraded kit to {len(new_models)} models ({new_bundle_id}): {new_models}")
    print(f"Backups: {key_backup}, {resp_backup}")
    print(f"Migrated {migrated_items} items ({migrated_model_scores} model scores preserved; ranks cleared for 1-5 re-ranking)")
    print(f"Migrated JSON written to: {resp_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Add a model to an existing human eval kit and migrate responses.")
    ap.add_argument("--kit-dir", default="human_eval_kit")
    ap.add_argument("--key-path", default="human_eval_private/unblinding_key.json")
    ap.add_argument("--add-model", default="lingshu-7b")
    ap.add_argument("--run-id", default="v21full")
    ap.add_argument("--shuffle-seed", type=int, default=4205)
    ap.add_argument("--responses-in", default=r"C:\Users\Shahed\Downloads\rater_rater1_responses (2).json")
    ap.add_argument("--responses-out", default="human_eval_private/rater_rater1_migrated_5models.json")
    args = ap.parse_args()
    upgrade_kit(args)


if __name__ == "__main__":
    main()
