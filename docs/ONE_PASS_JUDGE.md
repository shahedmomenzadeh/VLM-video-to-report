# One-Pass Whole-Video Judge (`whole_video_judge.py`)

Evaluates a **complete, deterministically stitched operative report** against the **full surgery video** in **one multimodal API call** on a balanced, realistic **1–10** rubric (34× fewer calls than chunk-level `visual-3`).

Supports two backends:
1. **`--backend google`** — Native Google AI (`google-genai`) Files API full-video upload + `VideoMetadata(fps=...)`, with a **mixed-model, multi-key waterfall** alternating **`gemini-helium`** and **`gemini-4-hydrogen`** within each API key before rolling over to the next key (default: **`20 RPD`, `5 RPM`** per `(key, model)` slot = **40 RPD per key**).
2. **`--backend openai`** — Any OpenAI-compatible vision endpoint using **phase-stratified timestamped keyframes** (default 64 stills; guarantees ≥2 frames per active phase `P01–P12` and ≥1 per idle block `P13`).

---

## 1. Install SDK (Google AI Mode)

```bash
pip install google-genai
```

*(OpenAI-compatible mode only needs `openai`, `opencv-python`, and `pillow`.)*

---

## 2. Multi-Key File Format (Keep Outside Git!)

Create a plain text file such as `~/.config/gemini_judge_keys.txt` with **one Google AI Studio API key per line** (blank lines and `#` comments are ignored):

```text
# Account 1
AIzaSy...
# Account 2
AIzaSy...
```

Alternatively, pass keys via `GEMINI_API_KEYS="key1,key2,key3"` (or `GEMINI_API_KEY` for a single key). Keys are hashed (`sha256[:12]`) inside state files and are never printed to stdout.

### Waterfall Order
1. Loops **videos outer** (`video → model → setting`) so each uploaded `.mp4` is reused across all candidate reports under the active key (Files API cache TTL = 44h).
2. Within the active key, **alternates `gemini-helium` ↔ `gemini-4-hydrogen`** so ratings are mixed ~50/50 across both models to reduce single-model calibration bias.
3. If one model hits RPM cooldown or daily quota on the active key, immediately falls back to the other model on the same key.
4. Once both models on the active key exhaust their 20 RPD (or return a daily quota `429`), rolls over to the next key.
5. Persists daily usage in `output-evaluation/<run-id>/quota_state.json`. If all keys hit their daily cap, stops cleanly and resumes seamlessly the next day.

---

## 3. Commands

### A. Google AI Native Video Mode (Mixed `gemini-helium` + `gemini-4-hydrogen`)

```bash
cd /mnt/d/programming/vlm-report-framework

# 2-video pilot across 4 models (16 calls total)
PYTHONPATH=src python3 src/vlm_report_framework/evaluation/whole_video_judge.py \
  --backend google \
  --run-id onepass_4m_gemini \
  --keys-file ~/.config/gemini_judge_keys.txt \
  --models gemini-helium,gemini-4-hydrogen \
  --rpm 5 --rpd 20 \
  --video-fps 0.5 \
  --thinking-level low --timeout 150 --max-tokens 4096 \
  --videos PH_0001_2931_S2,PH_0002_2932_S2 \
  --tags qwen3vl-2b-grpo,qwen3vl-2b-rlvr-vanilla,qwen3vl-2b-rlvr-noluffy,qwen3vl-2b-rlvr-full \
  --settings s1,s3

# Full 25-video sweep (200 calls = 5 keys × 40 RPD in 1 day; auto-skips pilot videos!)
PYTHONPATH=src python3 src/vlm_report_framework/evaluation/whole_video_judge.py \
  --backend google \
  --run-id onepass_4m_gemini \
  --keys-file ~/.config/gemini_judge_keys.txt \
  --models gemini-helium,gemini-4-hydrogen \
  --rpm 5 --rpd 20 \
  --video-fps 0.5 \
  --thinking-level low --timeout 150 --max-tokens 4096 \
  --hf-results-repo shahedm2001/cataract-video-to-report \
  --hf-path-prefix output-evaluation \
  --hf-sync-every 5 \
  --videos all \
  --tags qwen3vl-2b-grpo,qwen3vl-2b-rlvr-vanilla,qwen3vl-2b-rlvr-noluffy,qwen3vl-2b-rlvr-full \
  --settings s1,s3
```

Key reliability flags (Google AI backend uses `api_version="v1beta"`):
- `--thinking-level` (`minimal`, `low`, `medium`, `high`, `none`; default `low`) — prevents unbounded thinking stalls on long surgical videos.
- `--timeout` (default `150` seconds) — per-request timeout with `attempts=1` inside the SDK so `QuotaWaterfall` fails over cleanly on `503`/`504`/timeouts (`20s` cooldown) without burning local RPD.
- `--hf-results-repo`, `--hf-path-prefix` (default `output-evaluation`), & `--hf-sync-every` (default `5`) — pulls and merges prior `whole_video_judgments.jsonl`, `quota_state.json`, and `gemini_file_cache.json` on startup, and syncs those safe artifacts (plus `whole_video_summary.{md,json}`) under `<hf-path-prefix>/<run-id>/` periodically and on exit. Daily quota rollover uses `America/Los_Angeles` (Pacific Time).

### A2. Cloud Runner (Google Colab / Kaggle, CPU-only)

`kaggle_run/run_onepass_judge_cloud.py` downloads only the requested full videos, timelines, and `*_reports.jsonl` files from Hugging Face (all 11 models live in `shahedm2001/cataract-video-to-report/output-candidates/`), and runs `whole_video_judge.py` with HF auto-resume/sync into `output-evaluation/<run-id>/`:

```bash
python3 kaggle_run/run_onepass_judge_cloud.py \
  --videos PH_0002_2932_S2 \
  --run-id onepass_all11_gemini \
  --models gemini-helium,gemini-4-hydrogen \
  --hf-results-repo shahedm2001/cataract-video-to-report \
  --hf-path-prefix output-evaluation \
  --hf-sync-every 5
```

### B. OpenAI-Compatible Keyframe Mode

```bash
cd /mnt/d/programming/vlm-report-framework

JUDGE_API_KEY="YOUR_API_KEY" \
PYTHONPATH=src python3 src/vlm_report_framework/evaluation/whole_video_judge.py \
  --backend openai \
  --base-url https://gw.apx24.ir/v1 \
  --run-id onepass_4m_openai \
  --models deepseek-v4.1-flash-1214 \
  --max-frames 64 --max-width 640 --max-tokens 4096 \
  --videos PH_0001_2931_S2,PH_0002_2932_S2 \
  --tags qwen3vl-2b-grpo,qwen3vl-2b-rlvr-vanilla,qwen3vl-2b-rlvr-noluffy,qwen3vl-2b-rlvr-full \
  --settings s1,s3
```

### C. Rebuild Summary Only

```bash
PYTHONPATH=src python3 src/vlm_report_framework/evaluation/whole_video_judge.py \
  --run-id onepass_4m_gemini --summary-only
```

---

## 4. Outputs (`output-evaluation/<run-id>/`)

- `whole_video_judgments.jsonl` — Resume-safe per-`(video_id, tag, setting)` verdicts (`overall`, `phase_coverage`, `instrument_grounding`, `clinical_safety`, `narrative_flow`, `draft_utility`, `strengths`, `major_issues`, `summary`, `judge_model`, `key_id`, token usage, latency).
- `whole_video_summary.md` / `whole_video_summary.json` — Model × setting leaderboard, paired `s3 - s1` contrasts, and mixed judge-model calibration breakdown.
- `quota_state.json` — Daily per-`(key_id, model)` usage counter.
- `gemini_file_cache.json` — Cached Files API upload URIs per `(key_id, video_id)`.

---

## 5. Call Volume Reference

| Scope | `s1 + s3` Calls | Days w/ 1 Key (`40 RPD`) | Days w/ 5 Keys (`200 RPD`) |
|---|---:|---:|---:|
| 4 models (`grpo` + 3 RLVR) | **200** | 5 days | **1 day** |
| 5 models (+ `sft-v2`) | **250** | 7 days | **2 days** |
| All 11 models | **550** | 14 days | **3 days** |
