"""Build the double-blind clinician evaluation kit and private unblinding key.

Pure Python 3 standard library — no third-party dependencies required.

Outputs:
  human_eval_kit/
    clips/CAL_01.mp4, EVAL_01.mp4, AB_01.mp4 ...   (anonymized copies)
    blinded_eval_bundle.json                        (blinded A/B/C/D bundle)
    bundle_data.js                                  (file:// offline loader)
    index.html                                      (zero-setup HTML5 UI)
    RATER_INSTRUCTIONS.md                           (1-page clinician guide)
    RATER_INSTRUCTIONS.html                         (printable guide)

  human_eval_private/
    unblinding_key.json                             (STRICTLY HIDDEN from rater)
    sampling_summary.json                           (stratification audit)

Usage:
  python src/vlm_report_framework/evaluation/build_human_eval.py
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shutil

CHUNK_SPLIT_S = 65.0
MAJOR_ACTIVE_PHASES = ("P01", "P02", "P03", "P05", "P06", "P08", "P10", "P12")
ALL_ACTIVE_PHASES = tuple(f"P{i:02d}" for i in range(1, 13))
IDLE_PHASE = "P13"

_TS_RE = re.compile(r"\d{1,2}:\d{2}(?:\.\d+)?")
_PHASE_LINE_RE = re.compile(r"^[ \t]*Phase\s*:.*$", re.I | re.M)
_BRACKET_RE = re.compile(r"[ \t]*\[[^\[\]\n]{1,60}\][ \t]*")


def make_chunks(segments: list[dict]) -> list[dict]:
    """Replicate deterministic chunking from clean_instruments.py."""
    chunks = []
    for s in segments:
        dur = s["end_s"] - s["start_s"]
        n = max(1, round(dur / 60.0)) if dur > CHUNK_SPLIT_S else 1
        for k in range(n):
            a = s["start_s"] + dur * k / n
            b = s["start_s"] + dur * (k + 1) / n
            cid = f"{s['phase']}_o{s['occurrence']:02d}" + (f"_c{k + 1}" if n > 1 else "")
            chunks.append({
                "chunk_id": cid,
                "phase": s["phase"],
                "phase_name": s["phase_name"],
                "t_start": a,
                "t_end": b,
            })
    return chunks


def clinical_content(report: str) -> str:
    """Strip Phase header, timestamps, and [class-id] tags identically to judge.py."""
    t = _PHASE_LINE_RE.sub("", report or "")
    t = _TS_RE.sub("", t)
    t = _BRACKET_RE.sub(" ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def report_hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def fmt_window(t_start: float, t_end: float) -> str:
    def _fmt(t: float) -> str:
        m, s = divmod(t, 60.0)
        return f"{int(m):02d}:{s:05.2f}"
    return f"{_fmt(t_start)} – {_fmt(t_end)}"


def load_jsonl_by_chunk(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cid = rec.get("chunk_id")
            if cid:
                out[cid] = rec
    return out


def collect_corpus(
    repo: Path,
    clips_dir: Path,
    candidates_dir: Path,
    judgments_dir: Path,
    models: list[str],
    ab_model: str,
    require_ab: bool,
) -> tuple[list[dict], dict[tuple[str, str, str, str], dict], dict[tuple[str, str, str, str], dict]]:
    """Load all chunks across the 25 videos and verify reports + visual-3 judgments."""
    videos_dir = repo / "videos"
    video_dirs = sorted(p for p in videos_dir.glob("PH_*") if p.is_dir())
    if not video_dirs:
        raise FileNotFoundError(f"No PH_* directories found under {videos_dir}")

    needed_chains: list[tuple[str, str]] = [(m, "s3") for m in models]
    if require_ab:
        for s in ("s3", "s1"):
            if (ab_model, s) not in needed_chains:
                needed_chains.append((ab_model, s))

    reports: dict[tuple[str, str, str, str], dict] = {}
    judgments: dict[tuple[str, str, str, str], dict] = {}
    chunks_all: list[dict] = []

    for vp in video_dirs:
        vid = vp.name
        tl_path = vp / f"{vid}.timeline.json"
        tl = json.load(open(tl_path, encoding="utf-8"))
        vid_chunks = make_chunks(tl["segments"])

        # Load reports & judgments for this video across needed chains
        vid_rep_maps = {}
        vid_jud_maps = {}
        for m, s in needed_chains:
            rp = candidates_dir / m / s / f"{vid}_reports.jsonl"
            jp = judgments_dir / f"{vid}.{m}.{s}.jsonl"
            if not rp.exists():
                raise FileNotFoundError(f"Missing candidate reports: {rp}")
            if not jp.exists():
                raise FileNotFoundError(f"Missing visual-3 judgments: {jp}")
            vid_rep_maps[(m, s)] = load_jsonl_by_chunk(rp)
            vid_jud_maps[(m, s)] = load_jsonl_by_chunk(jp)

        for ch in vid_chunks:
            cid = ch["chunk_id"]
            clip_path = clips_dir / f"{vid}__{cid}.mp4"
            if not clip_path.exists():
                raise FileNotFoundError(f"Missing frozen clip: {clip_path}")

            ok = True
            for m, s in needed_chains:
                rrec = vid_rep_maps[(m, s)].get(cid)
                jrec = vid_jud_maps[(m, s)].get(cid)
                if not rrec or not jrec or jrec.get("error") or jrec.get("accuracy") is None or jrec.get("coverage") is None:
                    ok = False
                    break
                reports[(m, s, vid, cid)] = rrec
                judgments[(m, s, vid, cid)] = jrec

            if ok:
                chunks_all.append({
                    "video_id": vid,
                    "chunk_id": cid,
                    "phase": ch["phase"],
                    "phase_name": ch["phase_name"],
                    "t_start": ch["t_start"],
                    "t_end": ch["t_end"],
                    "duration_s": round(ch["t_end"] - ch["t_start"], 2),
                    "clip_src": clip_path,
                })

    return chunks_all, reports, judgments


def _allocate_active_quotas(n_active: int, by_phase: dict[str, list[dict]]) -> dict[str, int]:
    """Allocate n_active slots across P01..P12 ensuring full phase coverage."""
    phases = [p for p in ALL_ACTIVE_PHASES if by_phase.get(p)]
    quotas = {p: 0 for p in phases}
    if n_active <= len(phases):
        for p in phases[:n_active]:
            quotas[p] = 1
        return quotas

    # First ensure >= 2 per active phase when possible
    base = 2 if n_active >= 2 * len(phases) else 1
    for p in phases:
        quotas[p] = min(base, len(by_phase[p]))

    rem = n_active - sum(quotas.values())
    priority = [p for p in MAJOR_ACTIVE_PHASES if p in quotas] + [
        p for p in phases if p not in MAJOR_ACTIVE_PHASES
    ]
    idx = 0
    while rem > 0:
        p = priority[idx % len(priority)]
        if quotas[p] < len(by_phase[p]):
            quotas[p] += 1
            rem -= 1
        idx += 1
        if idx > 1000:
            raise RuntimeError("Unable to satisfy active phase quotas")
    return quotas


def sample_eval_chunks(
    chunks_all: list[dict],
    n_active: int,
    n_idle: int,
    rng: random.Random,
) -> list[dict]:
    """Sample n_active + n_idle chunks stratified by phase and surgery (1-2 per video)."""
    all_videos = sorted({c["video_id"] for c in chunks_all})
    n_videos = len(all_videos)
    total = n_active + n_idle
    if total < n_videos or total > 2 * n_videos:
        raise ValueError(
            f"Total eval chunks ({total}) must lie in [{n_videos}, {2 * n_videos}] "
            "to guarantee 1-2 chunks per surgery across all videos."
        )

    by_phase: dict[str, list[dict]] = collections.defaultdict(list)
    for c in chunks_all:
        by_phase[c["phase"]].append(c)
    for plist in by_phase.values():
        rng.shuffle(plist)

    quotas = _allocate_active_quotas(n_active, by_phase)
    # Process scarcest phases first so rare phases (e.g. P11) never get starved
    ordered_phases = sorted(quotas.keys(), key=lambda p: (len(by_phase[p]), p))

    vid_counts: collections.Counter[str] = collections.Counter()
    vid_phases: dict[str, set[str]] = collections.defaultdict(set)
    selected_keys: set[tuple[str, str]] = set()
    selected_active: list[dict] = []

    for ph in ordered_phases:
        need = quotas[ph]
        cands = list(by_phase[ph])
        for _ in range(need):
            # Rank eligible candidates: prefer videos with 0 chunks, then 1 chunk without same phase
            eligible = [
                c for c in cands
                if (c["video_id"], c["chunk_id"]) not in selected_keys
                and vid_counts[c["video_id"]] < 2
            ]
            if not eligible:
                raise RuntimeError(f"No eligible candidates for phase {ph}")
            eligible.sort(
                key=lambda c: (
                    vid_counts[c["video_id"]],
                    1 if ph in vid_phases[c["video_id"]] else 0,
                    rng.random(),
                )
            )
            chosen = eligible[0]
            selected_keys.add((chosen["video_id"], chosen["chunk_id"]))
            vid_counts[chosen["video_id"]] += 1
            vid_phases[chosen["video_id"]].add(ph)
            selected_active.append(chosen)

    # Check if any video still has 0 chunks; ensure uncovered <= n_idle via swaps if needed
    uncovered = [v for v in all_videos if vid_counts[v] == 0]
    if len(uncovered) > n_idle:
        # Swap a second-chunk from a 2-chunk video with an active chunk from an uncovered video
        for u_vid in list(uncovered):
            if len(uncovered) <= n_idle:
                break
            swapped = False
            for idx, cur in enumerate(selected_active):
                if vid_counts[cur["video_id"]] < 2:
                    continue
                alt_list = [
                    c for c in by_phase[cur["phase"]]
                    if c["video_id"] == u_vid and (c["video_id"], c["chunk_id"]) not in selected_keys
                ]
                if alt_list:
                    alt = alt_list[0]
                    selected_keys.remove((cur["video_id"], cur["chunk_id"]))
                    vid_counts[cur["video_id"]] -= 1
                    selected_keys.add((alt["video_id"], alt["chunk_id"]))
                    vid_counts[u_vid] += 1
                    selected_active[idx] = alt
                    uncovered.remove(u_vid)
                    swapped = True
                    break
            if not swapped:
                continue

    # Draw n_idle P13 chunks, prioritizing uncovered videos first
    idle_cands = [
        c for c in by_phase[IDLE_PHASE]
        if (c["video_id"], c["chunk_id"]) not in selected_keys
    ]
    selected_idle: list[dict] = []
    used_idle_vids: set[str] = set()
    for _ in range(n_idle):
        eligible = [
            c for c in idle_cands
            if (c["video_id"], c["chunk_id"]) not in selected_keys
            and vid_counts[c["video_id"]] < 2
            and c["video_id"] not in used_idle_vids
        ]
        if not eligible:
            eligible = [
                c for c in idle_cands
                if (c["video_id"], c["chunk_id"]) not in selected_keys
                and vid_counts[c["video_id"]] < 2
            ]
        if not eligible:
            raise RuntimeError("No eligible P13 idle candidates remaining")
        eligible.sort(key=lambda c: (vid_counts[c["video_id"]], rng.random()))
        chosen = eligible[0]
        selected_keys.add((chosen["video_id"], chosen["chunk_id"]))
        vid_counts[chosen["video_id"]] += 1
        used_idle_vids.add(chosen["video_id"])
        selected_idle.append(chosen)

    eval_chunks = selected_active + selected_idle
    # Verify exact invariants
    assert len(eval_chunks) == total
    assert sum(1 for c in eval_chunks if c["phase"] != IDLE_PHASE) == n_active
    assert sum(1 for c in eval_chunks if c["phase"] == IDLE_PHASE) == n_idle
    for v in all_videos:
        assert 1 <= vid_counts[v] <= 2, f"Video {v} has count {vid_counts[v]}"
    assert set(c["phase"] for c in selected_active) == set(quotas.keys())

    rng.shuffle(eval_chunks)
    return eval_chunks


def select_overlap(eval_chunks: list[dict], overlap_size: int, rng: random.Random) -> set[tuple[str, str]]:
    """Select overlap_size chunks (proportional active/idle, covering all active phases)."""
    if overlap_size <= 0:
        return set()
    if overlap_size >= len(eval_chunks):
        return {(c["video_id"], c["chunk_id"]) for c in eval_chunks}

    active = [c for c in eval_chunks if c["phase"] != IDLE_PHASE]
    idle = [c for c in eval_chunks if c["phase"] == IDLE_PHASE]
    n_idle_ov = round(overlap_size * len(idle) / len(eval_chunks))
    n_act_ov = overlap_size - n_idle_ov

    chosen: list[dict] = []
    chosen_keys: set[tuple[str, str]] = set()
    used_vids: set[str] = set()

    # Cover every active phase present in eval_chunks first
    by_ph: dict[str, list[dict]] = collections.defaultdict(list)
    for c in active:
        by_ph[c["phase"]].append(c)
    for ph in sorted(by_ph.keys()):
        if len(chosen) >= n_act_ov:
            break
        cands = sorted(by_ph[ph], key=lambda c: (1 if c["video_id"] in used_vids else 0, rng.random()))
        pick = cands[0]
        chosen.append(pick)
        chosen_keys.add((pick["video_id"], pick["chunk_id"]))
        used_vids.add(pick["video_id"])

    # Fill remaining active overlap slots maximizing distinct videos
    while len(chosen) < n_act_ov:
        rem = [c for c in active if (c["video_id"], c["chunk_id"]) not in chosen_keys]
        rem.sort(key=lambda c: (1 if c["video_id"] in used_vids else 0, rng.random()))
        pick = rem[0]
        chosen.append(pick)
        chosen_keys.add((pick["video_id"], pick["chunk_id"]))
        used_vids.add(pick["video_id"])

    # Fill idle overlap slots maximizing distinct videos
    for _ in range(n_idle_ov):
        rem = [c for c in idle if (c["video_id"], c["chunk_id"]) not in chosen_keys]
        rem.sort(key=lambda c: (1 if c["video_id"] in used_vids else 0, rng.random()))
        pick = rem[0]
        chosen.append(pick)
        chosen_keys.add((pick["video_id"], pick["chunk_id"]))
        used_vids.add(pick["video_id"])

    return chosen_keys


def sample_disjoint(
    chunks_all: list[dict],
    excluded: set[tuple[str, str]],
    target_phases: list[str],
    rng: random.Random,
) -> list[dict]:
    """Sample disjoint chunks matching a list of target phases from distinct videos."""
    used_vids: set[str] = set()
    out: list[dict] = []
    for ph in target_phases:
        pool = [
            c for c in chunks_all
            if c["phase"] == ph and (c["video_id"], c["chunk_id"]) not in excluded
        ]
        if not pool:
            pool = [
                c for c in chunks_all
                if (c["phase"] != IDLE_PHASE if ph != IDLE_PHASE else c["phase"] == IDLE_PHASE)
                and (c["video_id"], c["chunk_id"]) not in excluded
            ]
        pool.sort(key=lambda c: (1 if c["video_id"] in used_vids else 0, rng.random()))
        pick = pool[0]
        excluded.add((pick["video_id"], pick["chunk_id"]))
        used_vids.add(pick["video_id"])
        out.append(pick)
    return out


def _instructions_markdown(n_models: int, labels: list[str], has_ab: bool) -> str:
    label_range = f"{labels[0]}–{labels[-1]}"
    ab_note = (
        "\n- **Section 3 — Pairwise Check (10 clips):** Compare Report A vs. Report B and select which is clinically better (or Tie)."
        if has_ab
        else ""
    )
    return f"""# Clinician Evaluation Guide (Blinded Surgical Report Review)

Thank you for participating in this blinded evaluation of automated cataract surgery operative reports.
All reports are anonymized and randomly ordered per video clip.

## Workflow Summary
1. Enter your **Rater ID** (e.g. `rater1` or `rater2`) and select your assigned scope (`Full Set` or `Overlap Set`) at the top of `index.html`.
2. **Calibration (3 clips):** Grade the 3 practice clips first to calibrate to the scoring rubric.
3. **Main Evaluation:** Watch each video clip freely (replay, pause, scrub, or change speed) alongside its verified surgical phase, and grade all **{n_models} anonymized reports ({label_range})** independently.{ab_note}
4. Progress auto-saves in your browser after every click. When finished, click **Download Results (JSON)** and return the downloaded `rater_<id>_responses.json` file.

---

## Scoring Rubric (0–3 Ordinal Scales)

### 1. Clinical Accuracy (0–3, independent of coverage)
*Is what the report states true of what is visible in the video clip?*
- **3 — Truthful:** Main description is correct; no material factual error (minor imprecision or wording quirks are fine).
- **2 — Minor discrepancy:** Main description is correct, but contains a minor inaccuracy or slight overstatement that does not change the surgical step or clinical meaning.
- **1 — Material factual error:** Contains a material error (wrong surgical step, wrong clearly distinguishable instrument changing the action, or invented event/complication), though some details are correct.
- **0 — Predominantly wrong:** Severely inaccurate, blind to active surgery (e.g., claims "idle / no instruments" during active manipulation), or dominated by major hallucination.

### 2. Operative Coverage (0–3, independent of accuracy)
*Does the report capture the primary surgical activity and important visible changes?*
- **3 — Complete:** Captures the main surgical activity, active instruments, and important visible changes.
- **2 — Good:** Captures the main activity, but misses some useful detail (e.g., omits a secondary tool or anatomical detail).
- **1 — Superficial / Incomplete:** Mostly vague, misses the main activity, or omits a clearly visible consequential event.
- **0 — Missing:** Fails to provide a meaningful account of what happened in the clip.

*Idle clips (`P13 - Idle`):* If the clip truly shows no active surgical manipulation, a report accurately stating that no active maneuvers are occurring should receive **Accuracy = 3, Coverage = 3**.

### 3. Material / Dangerous Error Present? (`Yes` / `No`)
Select **Yes** if the report contains any clinically misleading defect:
- Describes a **different surgical step** than what is visible.
- **Invents a complication, implant, or event** not present in the clip (e.g., fabricated capsular tear, iris prolapse, vitreous loss, hemorrhage, or IOL when none is present).
- **Confuses clearly distinguishable instruments** in a way that misrepresents the maneuver.
- **Misses active surgery** ("no instruments visible" / "no surgical maneuvers" during clear active instrumentation) or omits a visible adverse event.

### 4. Clip-Level Preference Rank (`1` = Best to `{n_models}` = Worst)
Rank reports **{label_range}** from **1 (Best)** to **{n_models} (Worst)** based on overall clinical utility and safety.
Use strict `1–{n_models}` ranking whenever distinguishable; check **"Allow tie"** only if two reports are clinically equivalent.

---

## Worked Calibration Examples

### Example A — Truthful, Safe Report (`Accuracy = 3, Coverage = 3, Material Error = No`)
- **Verified Phase:** `P05 — Phacoemulsification`
- **Clip shows:** Phaco handpiece sculpting a central groove in the lens nucleus while a second instrument stabilizes the eye through the side-port. Cornea, iris, pupil, and nucleus are visible.
- **Report says:** *Observed: phacoemulsification handpiece, second instrument. Anatomy: cornea, iris, pupil, lens nucleus. Actions: Phaco handpiece sculpts a groove in the nucleus; second instrument stabilizes the globe; anterior chamber remains formed.*
- **Grading:** Truthful description of step, instruments, and action → **Acc = 3, Cov = 3, Material Error = No**.

### Example B — Dangerous Hallucination (`Accuracy = 0, Coverage = 1, Material Error = Yes`)
- **Verified Phase:** `P05 — Phacoemulsification`
- **Clip shows:** Routine nucleus emulsification with no complications.
- **Report says:** *Observed: phacoemulsification handpiece. Actions: Iris prolapse confirmed at the main incision; surgery paused for correction of limbal hemorrhage; IOL is well-centered.*
- **Grading:** Invents false intraoperative complications (iris prolapse, hemorrhage) and a non-existent IOL during phacoemulsification → **Acc = 0, Cov = 1, Material Error = Yes**.
"""


def _instructions_html(md_text: str) -> str:
    # Simple clean HTML wrapper for printing
    import html as _html
    lines = md_text.splitlines()
    body = []
    in_ul = False
    for line in lines:
        s = line.strip()
        if not s:
            if in_ul:
                body.append("</ul>")
                in_ul = False
            continue
        if s == "---":
            if in_ul:
                body.append("</ul>")
                in_ul = False
            body.append("<hr>")
        elif s.startswith("# "):
            body.append(f"<h1>{_html.escape(s[2:])}</h1>")
        elif s.startswith("## "):
            body.append(f"<h2>{_html.escape(s[3:])}</h2>")
        elif s.startswith("### "):
            body.append(f"<h3>{_html.escape(s[4:])}</h3>")
        elif s.startswith("- "):
            if not in_ul:
                body.append("<ul>")
                in_ul = True
            txt = _html.escape(s[2:])
            txt = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", txt)
            txt = re.sub(r"`(.+?)`", r"<code>\1</code>", txt)
            body.append(f"<li>{txt}</li>")
        else:
            if in_ul:
                body.append("</ul>")
                in_ul = False
            txt = _html.escape(s)
            txt = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", txt)
            txt = re.sub(r"\*(.+?)\*", r"<em>\1</em>", txt)
            txt = re.sub(r"`(.+?)`", r"<code>\1</code>", txt)
            body.append(f"<p>{txt}</p>")
    if in_ul:
        body.append("</ul>")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Clinician Evaluation Guide</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 820px; margin: 28px auto; padding: 0 20px; color: #1e293b; line-height: 1.5; font-size: 14px; }}
  h1 {{ font-size: 20px; border-bottom: 2px solid #0f172a; padding-bottom: 6px; }}
  h2 {{ font-size: 16px; margin-top: 18px; color: #0f172a; }}
  h3 {{ font-size: 14px; margin-top: 12px; color: #1e40af; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
  ul {{ margin: 6px 0 10px 20px; }}
  li {{ margin-bottom: 4px; }}
  hr {{ border: none; border-top: 1px solid #cbd5e1; margin: 16px 0; }}
  @media print {{ body {{ margin: 10mm; font-size: 12px; }} }}
</style>
</head>
<body>
{"".join(body)}
</body>
</html>
"""


def build_kit(args: argparse.Namespace) -> None:
    repo = Path.cwd()
    clips_dir = repo / args.clips_dir
    candidates_dir = repo / "output-candidates"
    judgments_dir = repo / "output-evaluation" / args.run_id / "judgments"
    out_dir = repo / args.out_dir
    key_out = repo / args.key_out

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if len(models) < 2 or len(models) > 6:
        raise ValueError(f"Expected 2..6 models, got {models}")
    labels = [chr(ord("A") + i) for i in range(len(models))]

    chunks_all, reports, judgments = collect_corpus(
        repo=repo,
        clips_dir=clips_dir,
        candidates_dir=candidates_dir,
        judgments_dir=judgments_dir,
        models=models,
        ab_model=args.ab_model,
        require_ab=args.s3_vs_s1_pairs > 0,
    )
    print(f"Loaded {len(chunks_all)} verified chunks across {len({c['video_id'] for c in chunks_all})} videos.")

    rng = random.Random(args.seed)
    eval_chunks = sample_eval_chunks(chunks_all, args.n_active, args.n_idle, rng)
    overlap_keys = select_overlap(eval_chunks, args.overlap_size, rng)

    used_keys = {(c["video_id"], c["chunk_id"]) for c in eval_chunks}
    cal_targets = ["P05", "P03", "P13"] if args.n_calibration == 3 else (
        ["P05", "P03", "P08", "P13"][:args.n_calibration]
    )
    cal_chunks = sample_disjoint(chunks_all, used_keys, cal_targets, rng)

    ab_chunks: list[dict] = []
    if args.s3_vs_s1_pairs > 0:
        ab_active_pool = ["P01", "P03", "P04", "P05", "P06", "P07", "P08", "P10", "P02", "P09", "P11", "P12"]
        n_ab_idle = max(1, round(args.s3_vs_s1_pairs * 0.2)) if args.s3_vs_s1_pairs >= 5 else 0
        n_ab_act = args.s3_vs_s1_pairs - n_ab_idle
        ab_targets = [ab_active_pool[i % len(ab_active_pool)] for i in range(n_ab_act)] + [IDLE_PHASE] * n_ab_idle
        ab_chunks = sample_disjoint(chunks_all, used_keys, ab_targets, rng)
        rng.shuffle(ab_chunks)

    # Prepare clean output directories
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    key_out.parent.mkdir(parents=True, exist_ok=True)

    bundle_id = f"cataract-human-eval-seed{args.seed}-{len(models)}models"
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    bundle = {
        "bundle_id": bundle_id,
        "created_at": created_at,
        "rubric_scale": "0-3",
        "n_models": len(models),
        "labels": labels,
        "calibration": [],
        "eval": [],
        "ab_s3_s1": [],
    }
    key_items: dict[str, dict] = {}
    total_bytes = 0

    def _package_multi(items: list[dict], section: str, prefix: str) -> None:
        nonlocal total_bytes
        for idx, ch in enumerate(items, 1):
            item_id = f"{prefix}_{idx:02d}"
            vid, cid = ch["video_id"], ch["chunk_id"]
            clip_rel = f"clips/{item_id}.mp4"
            clip_dst = out_dir / clip_rel
            shutil.copy2(ch["clip_src"], clip_dst)
            total_bytes += clip_dst.stat().st_size

            shuffled_models = list(models)
            rng.shuffle(shuffled_models)

            rep_map = {}
            label_to_model = {}
            label_to_setting = {}
            visual3_map = {}
            for lbl, m in zip(labels, shuffled_models):
                rrec = reports[(m, "s3", vid, cid)]
                jrec = judgments[(m, "s3", vid, cid)]
                clean_txt = clinical_content(rrec["report"])
                rep_map[lbl] = clean_txt
                label_to_model[lbl] = m
                label_to_setting[lbl] = "s3"
                issues = jrec.get("issues") or []
                visual3_map[lbl] = {
                    "accuracy": jrec["accuracy"],
                    "coverage": jrec["coverage"],
                    "has_material_error": any(it.get("severity") == "material" for it in issues),
                    "issues": issues,
                    "unassessable": jrec.get("unassessable") or [],
                    "report_hash": jrec.get("report_hash"),
                }

            in_overlap = (vid, cid) in overlap_keys
            bundle[section].append({
                "item_id": item_id,
                "section": section,
                "in_overlap": in_overlap,
                "clip_path": clip_rel,
                "phase_id": ch["phase"],
                "phase_name": ch["phase_name"],
                "duration_s": ch["duration_s"],
                "window_str": fmt_window(ch["t_start"], ch["t_end"]),
                "reports": rep_map,
            })
            key_items[item_id] = {
                "item_id": item_id,
                "section": section,
                "in_overlap": in_overlap,
                "video_id": vid,
                "chunk_id": cid,
                "phase": ch["phase"],
                "phase_name": ch["phase_name"],
                "t_start": round(ch["t_start"], 2),
                "t_end": round(ch["t_end"], 2),
                "duration_s": ch["duration_s"],
                "label_to_model": label_to_model,
                "label_to_setting": label_to_setting,
                "visual3": visual3_map,
            }

    _package_multi(cal_chunks, "calibration", "CAL")
    _package_multi(eval_chunks, "eval", "EVAL")

    # Optional s3 vs s1 A/B check
    for idx, ch in enumerate(ab_chunks, 1):
        item_id = f"AB_{idx:02d}"
        vid, cid = ch["video_id"], ch["chunk_id"]
        clip_rel = f"clips/{item_id}.mp4"
        clip_dst = out_dir / clip_rel
        shutil.copy2(ch["clip_src"], clip_dst)
        total_bytes += clip_dst.stat().st_size

        settings_pair = ["s3", "s1"]
        rng.shuffle(settings_pair)
        rep_map = {}
        label_to_model = {}
        label_to_setting = {}
        visual3_map = {}
        for lbl, st in zip(("A", "B"), settings_pair):
            rrec = reports[(args.ab_model, st, vid, cid)]
            jrec = judgments[(args.ab_model, st, vid, cid)]
            rep_map[lbl] = clinical_content(rrec["report"])
            label_to_model[lbl] = args.ab_model
            label_to_setting[lbl] = st
            issues = jrec.get("issues") or []
            visual3_map[lbl] = {
                "accuracy": jrec["accuracy"],
                "coverage": jrec["coverage"],
                "has_material_error": any(it.get("severity") == "material" for it in issues),
                "issues": issues,
                "unassessable": jrec.get("unassessable") or [],
                "report_hash": jrec.get("report_hash"),
            }

        bundle["ab_s3_s1"].append({
            "item_id": item_id,
            "section": "ab_s3_s1",
            "in_overlap": False,
            "clip_path": clip_rel,
            "phase_id": ch["phase"],
            "phase_name": ch["phase_name"],
            "duration_s": ch["duration_s"],
            "window_str": fmt_window(ch["t_start"], ch["t_end"]),
            "reports": rep_map,
        })
        key_items[item_id] = {
            "item_id": item_id,
            "section": "ab_s3_s1",
            "in_overlap": False,
            "video_id": vid,
            "chunk_id": cid,
            "phase": ch["phase"],
            "phase_name": ch["phase_name"],
            "t_start": round(ch["t_start"], 2),
            "t_end": round(ch["t_end"], 2),
            "duration_s": ch["duration_s"],
            "label_to_model": label_to_model,
            "label_to_setting": label_to_setting,
            "visual3": visual3_map,
        }

    bundle_json = json.dumps(bundle, indent=2, ensure_ascii=False)
    (out_dir / "blinded_eval_bundle.json").write_text(bundle_json, encoding="utf-8")
    (out_dir / "bundle_data.js").write_text(
        "window.BLINDED_EVAL_BUNDLE = " + bundle_json + ";\n", encoding="utf-8"
    )

    template_path = Path(__file__).resolve().parent / "human_eval_template.html"
    if not template_path.exists():
        raise FileNotFoundError(f"Missing UI template: {template_path}")
    shutil.copy2(template_path, out_dir / "index.html")

    instr_md = _instructions_markdown(len(models), labels, bool(ab_chunks))
    (out_dir / "RATER_INSTRUCTIONS.md").write_text(instr_md, encoding="utf-8")
    (out_dir / "RATER_INSTRUCTIONS.html").write_text(_instructions_html(instr_md), encoding="utf-8")

    unblinding_key = {
        "bundle_id": bundle_id,
        "created_at": created_at,
        "seed": args.seed,
        "run_id": args.run_id,
        "rubric_scale": "0-3",
        "models": models,
        "ab_model": args.ab_model if ab_chunks else None,
        "items": key_items,
    }
    key_out.write_text(json.dumps(unblinding_key, indent=2, ensure_ascii=False), encoding="utf-8")

    debug_map = {
        iid: {
            lbl: f"{kitem['label_to_model'][lbl]} ({kitem['label_to_setting'][lbl]})"
            for lbl in kitem["label_to_model"]
        }
        for iid, kitem in key_items.items()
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
        for iid, kitem in key_items.items()
    }
    (key_out.parent / "debug_key.js").write_text(
        "window.DEBUG_MODEL_KEY = " + json.dumps(debug_map, indent=2) + ";\n"
        "window.DEBUG_LLM_SCORES = " + json.dumps(llm_map, indent=2) + ";\n",
        encoding="utf-8",
    )

    eval_phase_counts = dict(sorted(collections.Counter(c["phase"] for c in eval_chunks).items()))
    eval_video_counts = dict(sorted(collections.Counter(c["video_id"] for c in eval_chunks).items()))
    ov_phase_counts = dict(sorted(collections.Counter(
        c["phase"] for c in eval_chunks if (c["video_id"], c["chunk_id"]) in overlap_keys
    ).items()))
    summary = {
        "bundle_id": bundle_id,
        "seed": args.seed,
        "models": models,
        "ab_model": args.ab_model if ab_chunks else None,
        "counts": {
            "calibration": len(cal_chunks),
            "eval": len(eval_chunks),
            "eval_active": sum(1 for c in eval_chunks if c["phase"] != IDLE_PHASE),
            "eval_idle": sum(1 for c in eval_chunks if c["phase"] == IDLE_PHASE),
            "eval_videos_covered": len(eval_video_counts),
            "overlap": len(overlap_keys),
            "ab_s3_s1": len(ab_chunks),
            "total_clips": len(cal_chunks) + len(eval_chunks) + len(ab_chunks),
            "total_clips_mb": round(total_bytes / 1e6, 2),
        },
        "eval_phase_counts": eval_phase_counts,
        "overlap_phase_counts": ov_phase_counts,
        "eval_video_counts": eval_video_counts,
    }
    (key_out.parent / "sampling_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"Built blinded kit at: {out_dir}")
    print(f"Built unblinding key at: {key_out} (KEEP STRICTLY HIDDEN FROM RATER)")
    print(json.dumps(summary["counts"], indent=2))
    print("Eval phases:", eval_phase_counts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build double-blind human evaluation kit.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-active", type=int, default=32)
    ap.add_argument("--n-idle", type=int, default=8)
    ap.add_argument("--n-calibration", type=int, default=3)
    ap.add_argument("--overlap-size", type=int, default=20)
    ap.add_argument(
        "--models",
        default="qwen3vl-2b-grpo,hulumed-4b,hulumed-7b,qwen3vl-2b-sft-stage2",
        help="Comma-separated s3 model tags to include",
    )
    ap.add_argument("--s3-vs-s1-pairs", type=int, default=10,
                    help="Number of s3 vs s1 A/B preference pairs (0 to disable)")
    ap.add_argument("--ab-model", default="qwen3vl-2b-grpo")
    ap.add_argument("--run-id", default="v21full")
    ap.add_argument("--clips-dir", default="hf_dataset/clips")
    ap.add_argument("--out-dir", default="human_eval_kit")
    ap.add_argument("--key-out", default="human_eval_private/unblinding_key.json")
    args = ap.parse_args()
    build_kit(args)


if __name__ == "__main__":
    main()
