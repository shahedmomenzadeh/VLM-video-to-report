"""Cloud runner (Kaggle / Google Colab, CPU-only) for one-pass whole-video judging.

Downloads ONLY the minimal required full videos, timelines, and candidate
*_reports.jsonl files from Hugging Face (avoiding 27k-file rate limits),
extracts the 4 RLVR/SFT-v2 candidate zips, and runs whole_video_judge.py with
automatic HF Hub resume/sync.
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "src" / "vlm_report_framework" / "evaluation"
SRC_DIR = REPO_ROOT / "src" / "vlm_report_framework"
for p in (str(EVAL_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _parse_videos_spec(videos_spec: str) -> list[str]:
    return [v.strip() for v in videos_spec.split(",") if v.strip()]


def build_base_allow_patterns(videos_spec: str) -> list[str]:
    """Return minimal HF allow_patterns for base dataset repo."""
    if videos_spec == "all":
        return [
            "timelines/*.timeline.json",
            "videos/*.mp4",
            "output-candidates/*/*/*_reports.jsonl",
        ]
    patterns: list[str] = []
    for vid in _parse_videos_spec(videos_spec):
        patterns.extend([
            f"timelines/{vid}.timeline.json",
            f"videos/{vid}.mp4",
            f"output-candidates/*/*/{vid}_reports.jsonl",
        ])
    return patterns


def _symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def stage_from_hf(
    dataset_repo: str,
    rlvr_candidates_repo: str,
    videos_spec: str,
    data_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[str], list[str]]:
    """Download minimal inputs from HF and materialize repo directory layout."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    base_dir = data_dir / "base"
    zips_dir = data_dir / "rlvr_zips"
    base_dir.mkdir(parents=True, exist_ok=True)
    zips_dir.mkdir(parents=True, exist_ok=True)

    # 1. Filtered base dataset download (400 files for 'all', 16 files for 1 video)
    patterns = build_base_allow_patterns(videos_spec)
    print(f">>> [cloud] downloading from {dataset_repo} ({len(patterns)} pattern(s))...", flush=True)
    snapshot_download(
        repo_id=dataset_repo,
        repo_type="dataset",
        local_dir=str(base_dir),
        allow_patterns=patterns,
        token=token,
    )

    tl_dir = base_dir / "timelines"
    if videos_spec == "all":
        vids = sorted(p.name.removesuffix(".timeline.json") for p in tl_dir.glob("*.timeline.json"))
    else:
        vids = _parse_videos_spec(videos_spec)
    if not vids:
        raise RuntimeError(f"No videos staged from {dataset_repo} for videos={videos_spec!r}")
    vid_set = set(vids)

    # Symlink videos & timelines into videos/<vid>/<vid>.{mp4,timeline.json}
    for vid in vids:
        mp4 = base_dir / "videos" / f"{vid}.mp4"
        tl = tl_dir / f"{vid}.timeline.json"
        if not mp4.exists():
            raise FileNotFoundError(f"Missing staged video: {mp4}")
        if not tl.exists():
            raise FileNotFoundError(f"Missing staged timeline: {tl}")
        _symlink_force(mp4, repo_root / "videos" / vid / f"{vid}.mp4")
        _symlink_force(tl, repo_root / "videos" / vid / f"{vid}.timeline.json")

    # Symlink base candidate *_reports.jsonl files
    cand_src = base_dir / "output-candidates"
    if cand_src.exists():
        for src_file in sorted(cand_src.glob("*/*/*_reports.jsonl")):
            rel = src_file.relative_to(cand_src)
            _symlink_force(src_file, repo_root / "output-candidates" / rel)

    # 2. Download RLVR/SFT-v2 candidate zips and extract ONLY *_reports.jsonl
    if rlvr_candidates_repo:
        api = HfApi(token=token)
        zip_files = sorted(
            f for f in api.list_repo_files(repo_id=rlvr_candidates_repo, repo_type="dataset")
            if f.endswith("-results.zip")
        )
        print(f">>> [cloud] fetching {len(zip_files)} zip(s) from {rlvr_candidates_repo}...", flush=True)
        for zname in zip_files:
            zpath = Path(
                hf_hub_download(
                    repo_id=rlvr_candidates_repo,
                    repo_type="dataset",
                    filename=zname,
                    local_dir=str(zips_dir),
                    token=token,
                )
            )
            extracted = 0
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.namelist():
                    if not (member.startswith("output-candidates/") and member.endswith("_reports.jsonl")):
                        continue
                    fname = Path(member).name
                    vid_id = fname.removesuffix("_reports.jsonl")
                    if videos_spec != "all" and vid_id not in vid_set:
                        continue
                    dst = repo_root / member
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src_f, open(dst, "wb") as out_f:
                        out_f.write(src_f.read())
                    extracted += 1
            print(f"    extracted {extracted} report file(s) from {zname}", flush=True)

    cand_root = repo_root / "output-candidates"
    models = sorted(
        p.name for p in cand_root.iterdir()
        if p.is_dir() and any((p / s).is_dir() for s in ("s1", "s3"))
    ) if cand_root.exists() else []
    print(f">>> [cloud] staged {len(vids)} video(s), {len(models)} model(s): {models}", flush=True)
    return vids, models


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Cloud (Kaggle/Colab) staging + runner for one-pass whole-video judging."
    )
    ap.add_argument("--videos", default="PH_0002_2932_S2")
    ap.add_argument("--tags", default="")
    ap.add_argument("--settings", default="s1,s3")
    ap.add_argument("--models", default="gemini-helium,gemini-4-hydrogen")
    ap.add_argument("--run-id", default="onepass_all11_gemini")
    ap.add_argument("--dataset-repo", default="shahedm2001/cataract-video-to-report")
    ap.add_argument(
        "--rlvr-candidates-repo",
        default="",
        help="Optional extra repo with *-results.zip (empty now that all 11 models live in --dataset-repo)",
    )
    ap.add_argument(
        "--hf-results-repo",
        default="shahedm2001/cataract-video-to-report",
    )
    ap.add_argument(
        "--hf-path-prefix",
        default="output-evaluation",
    )
    ap.add_argument("--hf-sync-every", type=int, default=5)
    ap.add_argument("--keys-file", default=None)
    ap.add_argument("--rpm", type=int, default=3)
    ap.add_argument("--rpd", type=int, default=20)
    ap.add_argument("--rate-limit-cooldown", type=int, default=240)
    ap.add_argument("--reset-quota", action="store_true")
    ap.add_argument("--video-fps", type=float, default=0.5)
    ap.add_argument(
        "--thinking-level",
        choices=("minimal", "low", "medium", "high", "none"),
        default="low",
    )
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--upload-every-request", action="store_true")
    ap.add_argument("--no-strip-audio", action="store_true")
    ap.add_argument(
        "--media-resolution",
        choices=("low", "medium", "high", "unspecified"),
        default="low",
    )
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-attempts", type=int, default=6)
    ap.add_argument("--delete-remote-videos", action="store_true")
    ap.add_argument("--data-dir", default="/tmp/vlm_onepass_data")
    ap.add_argument("--skip-download", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(REPO_ROOT)

    if not args.skip_download:
        stage_from_hf(
            dataset_repo=args.dataset_repo,
            rlvr_candidates_repo=args.rlvr_candidates_repo,
            videos_spec=args.videos,
            data_dir=Path(args.data_dir),
            repo_root=REPO_ROOT,
        )

    judge_argv = [
        "--backend", "google",
        "--run-id", args.run_id,
        "--videos", args.videos,
        "--settings", args.settings,
        "--models", args.models,
        "--rpm", str(args.rpm),
        "--rpd", str(args.rpd),
        "--rate-limit-cooldown", str(args.rate_limit_cooldown),
        "--video-fps", str(args.video_fps),
        "--thinking-level", args.thinking_level,
        "--timeout", str(args.timeout),
        "--media-resolution", args.media_resolution,
        "--max-tokens", str(args.max_tokens),
        "--max-attempts", str(args.max_attempts),
        "--hf-results-repo", args.hf_results_repo,
        "--hf-path-prefix", args.hf_path_prefix,
        "--hf-sync-every", str(args.hf_sync_every),
    ]
    if args.tags:
        judge_argv.extend(["--tags", args.tags])
    if args.keys_file:
        judge_argv.extend(["--keys-file", args.keys_file])
    if args.delete_remote_videos:
        judge_argv.append("--delete-remote-videos")
    if args.upload_every_request:
        judge_argv.append("--upload-every-request")
    if args.no_strip_audio:
        judge_argv.append("--no-strip-audio")
    if args.no_stream:
        judge_argv.append("--no-stream")
    if args.reset_quota:
        judge_argv.append("--reset-quota")

    import whole_video_judge

    return whole_video_judge.main(judge_argv)


if __name__ == "__main__":
    raise SystemExit(main())
