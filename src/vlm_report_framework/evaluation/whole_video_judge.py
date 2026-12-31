"""One-pass whole-video 1-10 judge for surgical operative reports.

Assembles one deterministic, double-blind full-video report per
(video_id, model_tag, setting) using compile_self.build_spine/stitch_spine and
grades the ENTIRE operative note against the FULL surgery in ONE multimodal
call on a realistic, non-punitive 1-10 rubric.

Backends:
  - google: Native Google AI SDK (google-genai) Files API video upload +
            VideoMetadata(fps=...). Uses a mixed-model / multi-key
            QuotaWaterfall alternating models first under each key
            (default: gemini-helium, gemini-4-hydrogen; 20 RPD, 5 RPM) to
            reduce single-model bias and maximize uploaded-file reuse.
  - openai: Any OpenAI-compatible vision endpoint using phase-stratified
            timestamped keyframes (guarantees >=2 frames per active phase
            P01-P12 and >=1 per idle block P13, capped at --max-frames).

Resume-safe per (video_id, tag, setting) via whole_video_judgments.jsonl and
persisted daily quota tracking via quota_state.json.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import compile_self, ingest  # noqa: E402
from run_state import REPO, load_timeline, parse_json_loose  # noqa: E402

RUBRIC_VERSION = "whole-video-v1"
DEFAULT_GOOGLE_MODELS = ("gemini-helium", "gemini-4-hydrogen")
DEFAULT_SETTINGS = ("s1", "s3")
DEFAULT_VIDEO_FPS = 0.5
DEFAULT_MAX_FRAMES = 64
DEFAULT_MAX_WIDTH = 640
DEFAULT_MAX_TOKENS = 2048
FILE_CACHE_TTL_S = 44 * 3600  # Gemini Files API retains uploads for 48h

OUT_EVAL = REPO / "output-evaluation"
CAND_DIR = REPO / "output-candidates"
VIDEOS_DIR = REPO / "videos"

SCORE_KEYS = (
    "overall",
    "phase_coverage",
    "instrument_grounding",
    "clinical_safety",
    "narrative_flow",
    "draft_utility",
)

# Strip [class-id] tags while preserving [MM:SS.ss-MM:SS.ss] timestamp spans
_BRACKET_CLASS_RE = re.compile(r"[ \t]*\[(?![0-9]{1,2}:[0-9]{2})[^\[\]\n]{1,60}\][ \t]*")

WHOLE_VIDEO_SYSTEM = """You are an experienced cataract surgeon evaluating a complete, automatically generated draft operative report for a full-length phacoemulsification cataract surgery video.

Reporting a real surgical video from start to finish is genuinely difficult even for human trainees: instruments are partially occluded or blurred by viscoelastic and corneal edema, transparent fluids and anterior chamber depth changes are subtle, and brief transition moments are easy to miss. Grade fairly, holistically, and realistically like a senior attending reviewing a resident's first draft.

SCORING RUBRIC (integers 1-10, independent):
1. phase_coverage (1-10): Does the report follow the main surgical sequence actually performed (incision, viscoelastic, capsulorhexis, hydrodissection, phacoemulsification, irrigation-aspiration, IOL implantation/positioning, viscoelastic removal, closure/hydration, idle pauses)? Minor boundary drift or omitting a brief transition deducts 1-2 points, not a fail.
2. instrument_grounding (1-10): Do the named instruments and maneuvers generally match what is shown? Treat equivalent clinical terms as fully correct (e.g., "phaco probe" = "phaco handpiece", "keratome" = "primary knife", "chopper" = "second instrument", "I/A" = "irrigation-aspiration"). Do not heavily penalize omitting a secondary tool obscured by glare.
3. clinical_safety (1-10): Control of major fabricated complications or severely misleading claims (e.g., inventing posterior capsule rupture, vitreous loss, iris prolapse, or repeating a phantom complication across unrelated phases). Isolated minor misstatements or hedged phrasing ("possible", "appears to", "uncertain") still deserve 6-8/10. Only pervasive or critical fabrications drop below 5/10.
4. narrative_flow (1-10): Readability, chronological coherence, and lack of disruptive verbatim looping or contradictory jumps across phases.
5. draft_utility (1-10): How useful is this text as a first-draft operative note that a surgeon could quickly edit into a final chart note?
6. overall (1-10): Holistic clinical quality score:
   - 9-10: Near-ready operative note; accurate, coherent, safe, minimal edits.
   - 7-8: Strong useful draft; captures the surgery well with minor errors/omissions.
   - 5-6: Partially accurate and usable as a rough scaffold; needs moderate editing.
   - 3-4: Substantial errors, pervasive repetition, or recurring phantom complications.
   - 1-2: Predominantly wrong, incoherent, or unusable.

Be blind to formatting quirks and focus on clinical substance. Do not punish cautious hedging. Judge the WHOLE report holistically rather than letting one imperfect segment ruin the entire surgery's score.

OUTPUT FORMAT — return ONLY a single valid JSON object (no markdown fences, no extra text):
{
  "overall": <int 1-10>,
  "phase_coverage": <int 1-10>,
  "instrument_grounding": <int 1-10>,
  "clinical_safety": <int 1-10>,
  "narrative_flow": <int 1-10>,
  "draft_utility": <int 1-10>,
  "strengths": ["<concise strength>", ...],
  "major_issues": ["<concise real issue, if any>", ...],
  "summary": "<2-3 sentence balanced clinical assessment>"
}"""


def _fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def _utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _key_id(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _safe_clip_hash(video_id: str) -> str:
    return "case-" + hashlib.sha1(video_id.encode("utf-8")).hexdigest()[:10]


def load_api_keys(
    keys_file: str | None = None,
    env_vars: tuple[str, ...] = ("GEMINI_API_KEYS", "JUDGE_API_KEYS", "GEMINI_API_KEY", "JUDGE_API_KEY"),
) -> list[str]:
    """Load deduplicated API keys from file or environment (never prints keys)."""
    keys: list[str] = []
    if keys_file:
        p = Path(keys_file)
        if not p.exists():
            raise FileNotFoundError(f"Keys file not found: {p}")
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            keys.append(line)
    else:
        for var in env_vars:
            val = os.environ.get(var, "").strip()
            if not val:
                continue
            for part in re.split(r"[,\n;]+", val):
                k = part.strip()
                if k:
                    keys.append(k)
            if keys:
                break

    deduped: list[str] = []
    seen: set[str] = set()
    for k in keys:
        if k not in seen:
            seen.add(k)
            deduped.append(k)
    return deduped


def _strip_blind_tags(text: str, tag: str, setting: str) -> str:
    out = _BRACKET_CLASS_RE.sub(" ", text or "")
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    # Remove accidental model/setting leaks if any appear in free text
    if tag:
        out = re.sub(re.escape(tag), "[MODEL]", out, flags=re.I)
    return out.strip()


def build_blind_report(tag: str, setting: str, video_id: str) -> tuple[str, str, int]:
    """Assemble a deterministic blind whole-video report and its sha256[:12] hash."""
    mp = CAND_DIR / tag / setting / f"{video_id}_reports.jsonl"
    if not mp.exists():
        raise FileNotFoundError(f"Missing candidate master file: {mp}")
    rows = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: (float(r.get("t_start", 0.0)), float(r.get("t_end", 0.0))))
    blocks = compile_self.build_spine(rows)
    stitched = compile_self.stitch_spine(blocks)
    blind = _strip_blind_tags(stitched, tag, setting)
    rhash = hashlib.sha256(blind.encode("utf-8")).hexdigest()[:12]
    return blind, rhash, len(rows)


def build_timeline_anchor(video_id: str) -> str:
    """Format ground-truth phase timeline as an objective judge reference."""
    segs = load_timeline(video_id)
    lines = []
    for s in segs:
        start = _fmt_mmss(float(s.get("start_s", 0.0)))
        end = _fmt_mmss(float(s.get("end_s", 0.0)))
        phase = s.get("phase", "?")
        pname = s.get("phase_name", "?")
        lines.append(f"- {start}-{end}: {phase} ({pname})")
    return "\n".join(lines)


def build_user_prompt(
    video_id: str,
    blind_report: str,
    include_timeline: bool = True,
    frame_index_note: str = "",
) -> str:
    parts = [f"CASE ID: {_safe_clip_hash(video_id)}"]
    if include_timeline:
        parts.append(
            "VERIFIED PHASE TIMELINE (human-annotated procedural reference; "
            "use as an anchor for transparent/subtle phases):\n"
            + build_timeline_anchor(video_id)
        )
    if frame_index_note:
        parts.append(frame_index_note)
    parts.append(
        "CANDIDATE OPERATIVE REPORT (model identity and operating regime hidden):\n"
        + blind_report
    )
    parts.append("Score this full-video operative report from 1 to 10. Return ONLY the JSON object.")
    return "\n\n".join(parts)


def parse_judge_scores(raw: str) -> dict[str, Any]:
    """Parse and validate the 1-10 JSON verdict."""
    obj = parse_json_loose(raw)
    out: dict[str, Any] = {}
    for k in SCORE_KEYS:
        val = obj.get(k)
        try:
            iv = int(round(float(val)))
        except Exception as exc:
            raise ValueError(f"Invalid score for {k!r}: {val!r}") from exc
        if not (1 <= iv <= 10):
            raise ValueError(f"Score out of 1-10 range for {k!r}: {iv}")
        out[k] = iv

    out["strengths"] = [str(x).strip()[:200] for x in (obj.get("strengths") or []) if str(x).strip()][:5]
    out["major_issues"] = [str(x).strip()[:240] for x in (obj.get("major_issues") or []) if str(x).strip()][:5]
    out["summary"] = str(obj.get("summary") or "").strip()[:800]
    return out


# ── Phase-Stratified Keyframe Sampling (OpenAI-Compatible Backend) ───────────


def compute_stratified_timestamps(
    segments: list[dict[str, Any]],
    video_duration_s: float,
    target_frames: int = DEFAULT_MAX_FRAMES,
) -> list[float]:
    """Pick timestamps guaranteeing >=2 frames per active phase and >=1 per idle
    block whenever target_frames allows, capped strictly at target_frames.
    """
    target_frames = max(1, int(target_frames))
    valid = []
    for s in segments:
        st = max(0.0, float(s.get("start_s", 0.0)))
        en = min(float(video_duration_s), float(s.get("end_s", st)))
        if en > st:
            valid.append((st, en, str(s.get("phase", "")).upper()))
    if not valid:
        return [
            min(max(0.0, video_duration_s - 1e-3), (k + 0.5) * video_duration_s / target_frames)
            for k in range(target_frames)
        ]

    # Allocate counts per segment
    n_segs = len(valid)
    if n_segs > target_frames:
        # Rare edge case: pick longest/evenly spaced segments up to target_frames
        picks = sorted(
            [int((k + 0.5) * n_segs / target_frames) for k in range(target_frames)]
        )
        counts = [0] * n_segs
        for i in picks:
            counts[min(n_segs - 1, i)] += 1
    else:
        counts = [1] * n_segs
        rem = target_frames - sum(counts)
        active_idxs = [i for i, (_, _, ph) in enumerate(valid) if ph != "P13"]
        # Upgrade active phases to >=2 frames (longest first) while budget allows
        for i in sorted(active_idxs, key=lambda idx: -(valid[idx][1] - valid[idx][0])):
            if rem <= 0:
                break
            counts[i] += 1
            rem -= 1
        # Distribute remaining budget proportionally to active durations (or all if no active)
        if rem > 0:
            pool = active_idxs if active_idxs else list(range(n_segs))
            weights = [max(0.1, valid[i][1] - valid[i][0]) for i in pool]
            total_w = sum(weights)
            raw_extra = [rem * w / total_w for w in weights]
            floors = [int(x) for x in raw_extra]
            for i, fl in zip(pool, floors):
                counts[i] += fl
            leftover = rem - sum(floors)
            order = sorted(
                range(len(pool)),
                key=lambda k: -(raw_extra[k] - floors[k]),
            )
            for k in order[:leftover]:
                counts[pool[k]] += 1

    ts: list[float] = []
    for (st, en, _), c in zip(valid, counts):
        if c <= 0:
            continue
        dur = en - st
        for k in range(c):
            t = st + (k + 0.5) * dur / c
            ts.append(min(max(0.0, video_duration_s - 1e-3), t))
    ts.sort()
    return ts[:target_frames]


def sample_phase_stratified_keyframes(
    video_path: Path,
    segments: list[dict[str, Any]],
    target_frames: int = DEFAULT_MAX_FRAMES,
    max_width: int = DEFAULT_MAX_WIDTH,
    jpeg_quality: int = 80,
) -> list[tuple[float, str]]:
    """Extract phase-stratified resized JPEG keyframes as (sec, base64_jpeg)."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise RuntimeError(f"No frames in video: {video_path}")
        dur = total / fps
        timestamps = compute_stratified_timestamps(segments, dur, target_frames=target_frames)
        out: list[tuple[float, str]] = []
        for t in timestamps:
            idx = min(max(0, total - 1), int(round(t * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if max_width > 0 and img.width > max_width:
                nh = max(1, int(round(img.height * (max_width / img.width))))
                img = img.resize((max_width, nh), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=jpeg_quality)
            out.append((t, base64.b64encode(buf.getvalue()).decode("ascii")))
        if not out:
            raise RuntimeError(f"Failed to decode any keyframes from {video_path}")
        return out
    finally:
        cap.release()


# ── Mixed-Model, Multi-Key Quota Waterfall ───────────────────────────────────


class AllQuotasExhausted(RuntimeError):
    """Raised when every (key, model) slot has exhausted its daily quota."""


class QuotaWaterfall:
    """Waterfall over models first (alternating for mixed-model de-biasing),
    then API keys, with persisted daily RPD state and sliding-window RPM.
    """

    def __init__(
        self,
        keys: list[str],
        models: list[str],
        rpd: int = 20,
        rpm: int = 5,
        state_path: Path | None = None,
        clock=time.time,
        sleeper=time.sleep,
    ) -> None:
        if not keys:
            raise ValueError("QuotaWaterfall requires at least one API key.")
        if not models:
            raise ValueError("QuotaWaterfall requires at least one model.")
        self.keys = list(keys)
        self.key_ids = [_key_id(k) for k in self.keys]
        self.models = list(models)
        self.rpd = int(rpd)
        self.rpm = int(rpm)
        self.state_path = state_path
        self._clock = clock
        self._sleep = sleeper
        self._today = _utc_today()

        # Per-key alternating cursor so models split traffic ~50/50 under each key
        self._model_cursor: list[int] = [0] * len(self.keys)
        # Sliding 60s request timestamps per (key_idx, model)
        self._recent: dict[tuple[int, str], deque[float]] = defaultdict(deque)
        # Transient cooldown end-time per (key_idx, model)
        self._cooldown_until: dict[tuple[int, str], float] = {}
        # Persisted daily state: {date: {key_id: {model: {"count": int, "exhausted": bool}}}}
        self._state: dict[str, Any] = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.state_path and self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_state(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _slot_record(self, key_idx: int, model: str) -> dict[str, Any]:
        day = self._state.setdefault(self._today, {})
        krec = day.setdefault(self.key_ids[key_idx], {})
        return krec.setdefault(model, {"count": 0, "exhausted": False})

    def _is_daily_exhausted(self, key_idx: int, model: str) -> bool:
        rec = self._slot_record(key_idx, model)
        if rec.get("exhausted"):
            return True
        if self.rpd > 0 and rec.get("count", 0) >= self.rpd:
            return True
        return False

    def _wait_time_for_slot(self, key_idx: int, model: str, now: float) -> float:
        wait = 0.0
        cd = self._cooldown_until.get((key_idx, model), 0.0)
        if cd > now:
            wait = max(wait, cd - now)
        if self.rpm > 0:
            dq = self._recent[(key_idx, model)]
            while dq and now - dq[0] >= 60.0:
                dq.popleft()
            if len(dq) >= self.rpm:
                wait = max(wait, 60.0 - (now - dq[0]) + 0.05)
        return wait

    def _reserve(self, key_idx: int, model: str, now: float) -> tuple[int, str, str]:
        self._recent[(key_idx, model)].append(now)
        rec = self._slot_record(key_idx, model)
        rec["count"] = int(rec.get("count", 0)) + 1
        self._save_state()
        return key_idx, self.keys[key_idx], model

    def acquire(self) -> tuple[int, str, str]:
        """Acquire (key_idx, api_key, model) alternating models within each key
        before rolling over to the next key.
        """
        while True:
            # Refresh UTC day rollover
            cur_day = _utc_today()
            if cur_day != self._today:
                self._today = cur_day
                self._cooldown_until.clear()

            now = self._clock()
            any_daily_left = False

            for key_idx in range(len(self.keys)):
                live_models = [m for m in self.models if not self._is_daily_exhausted(key_idx, m)]
                if not live_models:
                    continue
                any_daily_left = True

                # Try models starting from this key's round-robin cursor
                n_m = len(self.models)
                start = self._model_cursor[key_idx] % n_m
                min_wait: float | None = None
                for offset in range(n_m):
                    m_pos = (start + offset) % n_m
                    model = self.models[m_pos]
                    if self._is_daily_exhausted(key_idx, model):
                        continue
                    wait = self._wait_time_for_slot(key_idx, model, now)
                    if wait <= 0.0:
                        self._model_cursor[key_idx] = (m_pos + 1) % n_m
                        return self._reserve(key_idx, model, now)
                    min_wait = wait if min_wait is None else min(min_wait, wait)

                # All live models on this key are only in short RPM cooldown:
                # wait here to preserve file-upload locality on this key!
                if min_wait is not None:
                    self._sleep(min(min_wait, 65.0))
                    break

            if not any_daily_left:
                raise AllQuotasExhausted(
                    f"All {len(self.keys)} key(s) x {len(self.models)} model(s) "
                    f"exhausted for UTC date {self._today}."
                )

    def report_error(self, key_idx: int, model: str, exc: Exception) -> str:
        """Classify API error and update cooldown / daily exhaustion state.

        Returns 'daily', 'rpm', or 'other'.
        """
        msg = str(exc).lower()
        now = self._clock()
        is_quota = (
            "429" in msg
            or "resource_exhausted" in msg
            or "quota" in msg
            or "rate" in msg
            or "limit" in msg
        )
        is_daily = (
            "per day" in msg
            or "daily" in msg
            or "rpd" in msg
            or "perday" in msg
            or "free_tier_requests" in msg
            or ("insufficient" in msg and ("credit" in msg or "balance" in msg))
            or "402" in msg
        )
        if is_daily:
            rec = self._slot_record(key_idx, model)
            rec["exhausted"] = True
            self._save_state()
            return "daily"
        if is_quota:
            self._cooldown_until[(key_idx, model)] = now + 65.0
            return "rpm"
        return "other"


# ── Backends ─────────────────────────────────────────────────────────────────


class GoogleVideoJudge:
    """Native Google AI (google-genai) full-video upload + VideoMetadata(fps)."""

    def __init__(
        self,
        video_fps: float = DEFAULT_VIDEO_FPS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        file_cache_path: Path | None = None,
        delete_remote_videos: bool = False,
    ) -> None:
        self.video_fps = float(video_fps)
        self.max_tokens = int(max_tokens)
        self.file_cache_path = file_cache_path
        self.delete_remote_videos = bool(delete_remote_videos)
        self._clients: dict[str, Any] = {}
        self._file_cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.file_cache_path and self.file_cache_path.exists():
            try:
                return json.loads(self.file_cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        if not self.file_cache_path:
            return
        self.file_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file_cache_path.with_suffix(self.file_cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._file_cache, indent=2), encoding="utf-8")
        os.replace(tmp, self.file_cache_path)

    def _get_client(self, api_key: str):
        kid = _key_id(api_key)
        if kid not in self._clients:
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError(
                    "Missing google-genai SDK. Install it with: pip install google-genai"
                ) from exc
            self._clients[kid] = genai.Client(api_key=api_key)
        return self._clients[kid]

    def _ensure_uploaded(self, api_key: str, video_id: str, video_path: Path) -> tuple[str, str, str]:
        """Return (name, uri, mime_type), reusing ACTIVE cached uploads per key."""
        kid = _key_id(api_key)
        cache_key = f"{kid}::{video_id}"
        client = self._get_client(api_key)
        now = time.time()

        entry = self._file_cache.get(cache_key)
        if entry and (now - float(entry.get("uploaded_at", 0.0))) < FILE_CACHE_TTL_S:
            try:
                info = client.files.get(name=entry["name"])
                if getattr(info, "state", None) and info.state.name == "ACTIVE":
                    return info.name, info.uri, getattr(info, "mime_type", None) or "video/mp4"
            except Exception:
                pass

        print(f"    [google] uploading {video_id} ({video_path.stat().st_size / 1e6:.1f} MB) for key {kid[:6]}...", flush=True)
        vf = client.files.upload(file=str(video_path))
        while getattr(vf, "state", None) and vf.state.name == "PROCESSING":
            time.sleep(5)
            vf = client.files.get(name=vf.name)
        if getattr(vf, "state", None) and vf.state.name != "ACTIVE":
            raise RuntimeError(f"Gemini file processing failed for {video_id}: {vf.state.name}")

        mime = getattr(vf, "mime_type", None) or "video/mp4"
        self._file_cache[cache_key] = {
            "name": vf.name,
            "uri": vf.uri,
            "mime_type": mime,
            "uploaded_at": time.time(),
        }
        self._save_cache()
        return vf.name, vf.uri, mime

    def delete_cached_video(self, api_key: str, video_id: str) -> None:
        if not self.delete_remote_videos:
            return
        kid = _key_id(api_key)
        cache_key = f"{kid}::{video_id}"
        entry = self._file_cache.pop(cache_key, None)
        if not entry:
            return
        try:
            self._get_client(api_key).files.delete(name=entry["name"])
        except Exception:
            pass
        self._save_cache()

    def judge(
        self,
        api_key: str,
        model: str,
        video_id: str,
        video_path: Path,
        user_prompt: str,
    ) -> tuple[str, dict[str, Any]]:
        from google.genai import types

        client = self._get_client(api_key)
        _, uri, mime = self._ensure_uploaded(api_key, video_id, video_path)
        t0 = time.time()
        resp = client.models.generate_content(
            model=model,
            contents=types.Content(
                parts=[
                    types.Part(
                        file_data=types.FileData(file_uri=uri, mime_type=mime),
                        video_metadata=types.VideoMetadata(fps=self.video_fps),
                    ),
                    types.Part(text=user_prompt),
                ]
            ),
            config=types.GenerateContentConfig(
                system_instruction=WHOLE_VIDEO_SYSTEM,
                temperature=0.0,
                max_output_tokens=self.max_tokens,
                response_mime_type="application/json",
            ),
        )
        dt = time.time() - t0
        um = getattr(resp, "usage_metadata", None)
        meta = {
            "latency_s": round(dt, 2),
            "prompt_tokens": getattr(um, "prompt_token_count", None) if um else None,
            "completion_tokens": getattr(um, "candidates_token_count", None) if um else None,
            "total_tokens": getattr(um, "total_token_count", None) if um else None,
            "input_mode": f"video@{self.video_fps}fps",
        }
        return resp.text or "", meta


class OpenAIKeyframeJudge:
    """OpenAI-compatible vision endpoint using phase-stratified keyframes."""

    def __init__(
        self,
        base_url: str,
        max_frames: int = DEFAULT_MAX_FRAMES,
        max_width: int = DEFAULT_MAX_WIDTH,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.base_url = base_url
        self.max_frames = int(max_frames)
        self.max_width = int(max_width)
        self.max_tokens = int(max_tokens)
        self._clients: dict[str, Any] = {}
        self._frame_cache: dict[str, list[tuple[float, str]]] = {}

    def _get_client(self, api_key: str):
        kid = _key_id(api_key)
        if kid not in self._clients:
            from openai import OpenAI
            self._clients[kid] = OpenAI(base_url=self.base_url, api_key=api_key)
        return self._clients[kid]

    def _get_frames(self, video_id: str, video_path: Path) -> list[tuple[float, str]]:
        if video_id not in self._frame_cache:
            segs = load_timeline(video_id)
            frames = sample_phase_stratified_keyframes(
                video_path, segs, target_frames=self.max_frames, max_width=self.max_width
            )
            # Keep cache tiny (current video only) to bound memory
            self._frame_cache.clear()
            self._frame_cache[video_id] = frames
        return self._frame_cache[video_id]

    def frame_index_note(self, video_id: str, video_path: Path) -> str:
        frames = self._get_frames(video_id, video_path)
        items = [f"Frame {i + 1}: {_fmt_mmss(t)}" for i, (t, _) in enumerate(frames)]
        return (
            f"PHASE-STRATIFIED KEYFRAMES ({len(frames)} stills in chronological order; "
            f"every active phase has >=2 frames):\n" + " | ".join(items)
        )

    def judge(
        self,
        api_key: str,
        model: str,
        video_id: str,
        video_path: Path,
        user_prompt: str,
    ) -> tuple[str, dict[str, Any]]:
        client = self._get_client(api_key)
        frames = self._get_frames(video_id, video_path)
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for _, b64 in frames:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        t0 = time.time()
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=self.max_tokens,
            timeout=600,
            messages=[
                {"role": "system", "content": WHOLE_VIDEO_SYSTEM},
                {"role": "user", "content": content},
            ],
        )
        dt = time.time() - t0
        um = getattr(resp, "usage", None)
        meta = {
            "latency_s": round(dt, 2),
            "prompt_tokens": getattr(um, "prompt_tokens", None) if um else None,
            "completion_tokens": getattr(um, "completion_tokens", None) if um else None,
            "total_tokens": getattr(um, "total_tokens", None) if um else None,
            "input_mode": f"keyframes@{len(frames)}",
        }
        return resp.choices[0].message.content or "", meta


# ── Persistence & Summary Aggregation ────────────────────────────────────────


def load_completed(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Return {(video_id, tag, setting): latest_row} (last row wins)."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        key = (r.get("video_id", ""), r.get("tag", ""), r.get("setting", ""))
        if all(key):
            out[key] = r
    return out


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def write_summary(run_dir: Path) -> dict[str, Any]:
    """Generate whole_video_summary.json and whole_video_summary.md."""
    jpath = run_dir / "whole_video_judgments.jsonl"
    latest = load_completed(jpath)
    valid = [r for r in latest.values() if not r.get("error") and r.get("overall") is not None]

    by_model_set: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_judge: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        by_model_set[(r["tag"], r["setting"])].append(r)
        by_judge[str(r.get("judge_model", "?"))].append(r)

    leaderboard: list[dict[str, Any]] = []
    for (tag, setting), rows in by_model_set.items():
        entry = {"tag": tag, "setting": setting, "n_videos": len(rows)}
        for k in SCORE_KEYS:
            entry[k] = _mean([float(r[k]) for r in rows if r.get(k) is not None])
        leaderboard.append(entry)
    leaderboard.sort(key=lambda x: -(x["overall"] or 0.0))

    # Paired s3 - s1 contrast per model
    by_tag_vid: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in valid:
        by_tag_vid[(r["tag"], r["video_id"])][r["setting"]] = r
    contrasts: list[dict[str, Any]] = []
    for tag in sorted({r["tag"] for r in valid}):
        pairs = [
            v for (t, _), v in by_tag_vid.items()
            if t == tag and "s1" in v and "s3" in v
        ]
        if not pairs:
            continue
        contrasts.append({
            "tag": tag,
            "n_paired": len(pairs),
            "delta_overall": _mean([float(p["s3"]["overall"]) - float(p["s1"]["overall"]) for p in pairs]),
            "delta_safety": _mean([float(p["s3"]["clinical_safety"]) - float(p["s1"]["clinical_safety"]) for p in pairs]),
            "delta_utility": _mean([float(p["s3"]["draft_utility"]) - float(p["s1"]["draft_utility"]) for p in pairs]),
        })

    judge_breakdown = [
        {
            "judge_model": jm,
            "n": len(rows),
            "mean_overall": _mean([float(r["overall"]) for r in rows]),
            "mean_safety": _mean([float(r["clinical_safety"]) for r in rows]),
        }
        for jm, rows in sorted(by_judge.items())
    ]

    summary = {
        "rubric": RUBRIC_VERSION,
        "total_valid": len(valid),
        "total_errored": sum(1 for r in latest.values() if r.get("error")),
        "leaderboard": leaderboard,
        "paired_contrasts_s3_minus_s1": contrasts,
        "judge_model_breakdown": judge_breakdown,
    }
    (run_dir / "whole_video_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        f"# Whole-Video One-Pass Judge Summary (`{run_dir.name}`)",
        "",
        f"- **Rubric:** `{RUBRIC_VERSION}` (1–10 scale) | **Valid:** `{summary['total_valid']}` | **Errored:** `{summary['total_errored']}`",
        "",
        "## Leaderboard (Model × Setting)",
        "",
        "| Model | Setting | Videos | Overall | Phase Cov | Inst Ground | Safety | Flow | Draft Util |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in leaderboard:
        lines.append(
            f"| `{e['tag']}` | `{e['setting']}` | {e['n_videos']} | **{e['overall']}** | "
            f"{e['phase_coverage']} | {e['instrument_grounding']} | {e['clinical_safety']} | "
            f"{e['narrative_flow']} | {e['draft_utility']} |"
        )
    if contrasts:
        lines.extend([
            "",
            "## Paired Setting Contrasts (`s3 - s1`)",
            "",
            "| Model | Paired Videos | Δ Overall | Δ Safety | Δ Utility |",
            "|---|---:|---:|---:|---:|",
        ])
        for c in contrasts:
            lines.append(
                f"| `{c['tag']}` | {c['n_paired']} | `{c['delta_overall']:+.3f}` | "
                f"`{c['delta_safety']:+.3f}` | `{c['delta_utility']:+.3f}` |"
            )
    if judge_breakdown:
        lines.extend([
            "",
            "## Mixed Judge-Model Calibration Breakdown",
            "",
            "| Judge Model | Judgments | Mean Overall | Mean Safety |",
            "|---|---:|---:|---:|",
        ])
        for jb in judge_breakdown:
            lines.append(
                f"| `{jb['judge_model']}` | {jb['n']} | {jb['mean_overall']} | {jb['mean_safety']} |"
            )
    (run_dir / "whole_video_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ── CLI & Orchestration ──────────────────────────────────────────────────────


def _resolve_videos(spec: str) -> list[str]:
    if spec == "all":
        return sorted(p.name for p in VIDEOS_DIR.glob("PH_*") if p.is_dir())
    return [v.strip() for v in spec.split(",") if v.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="One-pass whole-video 1-10 surgical report judge (Google AI & OpenAI-compatible)."
    )
    ap.add_argument("--backend", choices=("google", "openai"), default="google")
    ap.add_argument("--run-id", default="onepass_v1")
    ap.add_argument("--videos", default="all", help="'all' or comma-separated video IDs")
    ap.add_argument("--tags", default="", help="comma-separated model tags (default: all discovered)")
    ap.add_argument("--settings", default="s1,s3")
    ap.add_argument(
        "--models",
        default="",
        help="comma-separated judge models (default google: gemini-helium,gemini-4-hydrogen)",
    )
    ap.add_argument("--keys-file", default=None, help="path to file with one API key per line")
    ap.add_argument("--base-url", default="", help="OpenAI-compatible base URL (for --backend openai)")
    ap.add_argument("--video-fps", type=float, default=DEFAULT_VIDEO_FPS, help="Google VideoMetadata fps")
    ap.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES, help="OpenAI stratified keyframe cap")
    ap.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH, help="OpenAI max frame width in px")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--rpm", type=int, default=None, help="requests/min per (key, model) (default: 5 google, 0 openai)")
    ap.add_argument("--rpd", type=int, default=None, help="requests/day per (key, model) (default: 20 google, 0 openai)")
    ap.add_argument("--no-timeline-anchor", action="store_true")
    ap.add_argument("--delete-remote-videos", action="store_true")
    ap.add_argument("--max-attempts", type=int, default=3, help="retries per report across waterfall slots")
    ap.add_argument("--summary-only", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_dir = OUT_EVAL / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    jpath = run_dir / "whole_video_judgments.jsonl"

    if args.summary_only:
        s = write_summary(run_dir)
        print(f">>> summary updated: {run_dir / 'whole_video_summary.md'} ({s['total_valid']} valid)")
        return 0

    videos = _resolve_videos(args.videos)
    tags = [t.strip() for t in args.tags.split(",") if t.strip()] or ingest.discover_tags()
    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else (list(DEFAULT_GOOGLE_MODELS) if args.backend == "google" else [])
    )
    if not models:
        raise ValueError("Provide --models for --backend openai.")

    rpm = args.rpm if args.rpm is not None else (5 if args.backend == "google" else 0)
    rpd = args.rpd if args.rpd is not None else (20 if args.backend == "google" else 0)
    keys = load_api_keys(args.keys_file)
    if not keys:
        raise ValueError(
            "No API keys found. Pass --keys-file or set GEMINI_API_KEYS / GEMINI_API_KEY / JUDGE_API_KEY."
        )

    if args.backend == "google":
        backend: Any = GoogleVideoJudge(
            video_fps=args.video_fps,
            max_tokens=args.max_tokens,
            file_cache_path=run_dir / "gemini_file_cache.json",
            delete_remote_videos=args.delete_remote_videos,
        )
    else:
        base_url = args.base_url or os.environ.get("JUDGE_BASE_URL", "")
        if not base_url:
            raise ValueError("Provide --base-url or set JUDGE_BASE_URL for --backend openai.")
        backend = OpenAIKeyframeJudge(
            base_url=base_url,
            max_frames=args.max_frames,
            max_width=args.max_width,
            max_tokens=args.max_tokens,
        )

    waterfall = QuotaWaterfall(
        keys=keys,
        models=models,
        rpd=rpd,
        rpm=rpm,
        state_path=run_dir / "quota_state.json",
    )

    completed = load_completed(jpath)
    # Video-outer loop maximizes Files API upload reuse & keyframe cache hits!
    tasks: list[tuple[str, str, str, str, str, int]] = []
    skipped = 0
    for vid in videos:
        for tag in tags:
            for setting in settings:
                mp = CAND_DIR / tag / setting / f"{vid}_reports.jsonl"
                if not mp.exists():
                    continue
                blind, rhash, n_chunks = build_blind_report(tag, setting, vid)
                ex = completed.get((vid, tag, setting))
                if (
                    ex
                    and ex.get("report_hash") == rhash
                    and ex.get("rubric") == RUBRIC_VERSION
                    and not ex.get("error")
                ):
                    skipped += 1
                    continue
                tasks.append((vid, tag, setting, blind, rhash, n_chunks))

    print(
        f">>> whole_video_judge: backend={args.backend} run_id={args.run_id} "
        f"keys={len(keys)} models={models} rpm={rpm} rpd={rpd} "
        f"todo={len(tasks)} skipped={skipped}",
        flush=True,
    )

    done_ok = 0
    done_err = 0
    cur_vid = ""
    cur_key_used: str | None = None
    try:
        for idx, (vid, tag, setting, blind, rhash, n_chunks) in enumerate(tasks, start=1):
            if cur_vid and cur_vid != vid and args.backend == "google" and cur_key_used:
                backend.delete_cached_video(cur_key_used, cur_vid)
            cur_vid = vid
            video_path = VIDEOS_DIR / vid / f"{vid}.mp4"
            if not video_path.exists():
                raise FileNotFoundError(f"Missing full video file: {video_path}")

            frame_note = (
                backend.frame_index_note(vid, video_path)
                if args.backend == "openai"
                else ""
            )
            user_prompt = build_user_prompt(
                vid,
                blind,
                include_timeline=not args.no_timeline_anchor,
                frame_index_note=frame_note,
            )

            last_err = ""
            saved = False
            for attempt in range(1, max(1, args.max_attempts) + 1):
                key_idx, api_key, model = waterfall.acquire()
                cur_key_used = api_key
                try:
                    raw, meta = backend.judge(api_key, model, vid, video_path, user_prompt)
                    parsed = parse_judge_scores(raw)
                    row = {
                        "video_id": vid,
                        "tag": tag,
                        "setting": setting,
                        "n_chunks": n_chunks,
                        "report_hash": rhash,
                        "rubric": RUBRIC_VERSION,
                        "backend": args.backend,
                        "judge_model": model,
                        "key_id": _key_id(api_key),
                        **parsed,
                        **meta,
                        "error": None,
                    }
                    append_row(jpath, row)
                    done_ok += 1
                    saved = True
                    print(
                        f"  [{idx}/{len(tasks)}] ok {vid} {tag}.{setting} "
                        f"overall={parsed['overall']}/10 safe={parsed['clinical_safety']} "
                        f"model={model} k={key_idx} ({meta['latency_s']}s)",
                        flush=True,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = str(exc)[:300]
                    kind = waterfall.report_error(key_idx, model, exc)
                    print(
                        f"  [{idx}/{len(tasks)}] WARN ({kind}) attempt={attempt} "
                        f"{vid} {tag}.{setting} model={model} k={key_idx}: {last_err[:120]}",
                        flush=True,
                    )
            if not saved:
                append_row(
                    jpath,
                    {
                        "video_id": vid,
                        "tag": tag,
                        "setting": setting,
                        "n_chunks": n_chunks,
                        "report_hash": rhash,
                        "rubric": RUBRIC_VERSION,
                        "backend": args.backend,
                        "error": last_err,
                    },
                )
                done_err += 1
    except AllQuotasExhausted as exc:
        print(f"\n>>> STOPPED CLEANLY (resume tomorrow): {exc}", flush=True)
    finally:
        if cur_vid and args.backend == "google" and cur_key_used:
            backend.delete_cached_video(cur_key_used, cur_vid)
        summary = write_summary(run_dir)
        print(
            f">>> done_ok={done_ok} done_err={done_err} total_valid={summary['total_valid']} "
            f"-> {run_dir / 'whole_video_summary.md'}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
