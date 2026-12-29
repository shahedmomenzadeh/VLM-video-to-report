"""Single-load Kaggle runner for RLVR candidate report sweeps with HF sync.

Loads a Qwen3-VL model ONCE across all requested videos/settings, resumes
automatically from a Hugging Face dataset zip, uploads a checkpoint zip after
every video, skips finished models without downloading weights, downloads only
essential root model files (ignoring checkpoint-* and training_logs/*), and
optionally deletes model weights after completion to protect Kaggle disk space.
"""
from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import zipfile
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "vlm_report_framework"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backends import get_backend  # noqa: E402
import candidate_reports  # noqa: E402
from run_state import read_done_ids, resolve_videos  # noqa: E402

ESSENTIAL_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
]
ESSENTIAL_IGNORE_PATTERNS = [
    "checkpoint-*",
    "checkpoint-*/**",
    "training_logs/*",
    "training_logs/**",
]
DATASET_ALLOW_PATTERNS = [
    "timelines/*.timeline.json",
    "instruments/*_chunk_instruments.csv",
    "clips/*.mp4",
]
DATASET_IGNORE_PATTERNS = [
    "output-candidates/*",
    "output-candidates/**",
    "teacher_reports/*",
    "teacher_reports/**",
    "output-evaluation/*",
    "output-evaluation/**",
    "videos/*",
    "videos/**",
    "memory/*",
    "memory/**",
    "yolo-model/*",
    "yolo-model/**",
]
EXPECTED_ALL_VIDEOS = 25
EXPECTED_ALL_CLIPS = 849


def _parse_videos_spec(videos_spec: str) -> list[str]:
    return [v.strip() for v in videos_spec.split(",") if v.strip()]


def build_dataset_allow_patterns(videos_spec: str) -> list[str]:
    """Return HF snapshot_download allow_patterns for the requested videos."""
    if videos_spec == "all":
        return list(DATASET_ALLOW_PATTERNS)
    patterns: list[str] = []
    for vid in _parse_videos_spec(videos_spec):
        patterns.extend([
            f"timelines/{vid}.timeline.json",
            f"instruments/{vid}_chunk_instruments.csv",
            f"clips/{vid}__*.mp4",
        ])
    return patterns


def is_dataset_ready(data_dir: Path, videos_spec: str) -> bool:
    """Return True if all required frozen inputs are already staged locally."""
    tl_dir = data_dir / "timelines"
    inst_dir = data_dir / "instruments"
    clips_dir = data_dir / "clips"
    if videos_spec == "all":
        return (
            len(list(tl_dir.glob("*.timeline.json"))) >= EXPECTED_ALL_VIDEOS
            and len(list(inst_dir.glob("*_chunk_instruments.csv"))) >= EXPECTED_ALL_VIDEOS
            and len(list(clips_dir.glob("*.mp4"))) >= EXPECTED_ALL_CLIPS
        )
    vids = _parse_videos_spec(videos_spec)
    if not vids:
        return False
    for vid in vids:
        if not (tl_dir / f"{vid}.timeline.json").exists():
            return False
        if not (inst_dir / f"{vid}_chunk_instruments.csv").exists():
            return False
        if not any(clips_dir.glob(f"{vid}__*.mp4")):
            return False
    return True


def _materialize_dataset_symlinks(data_dir: Path, videos_spec: str, repo_root: Path) -> list[str]:
    """Symlink staged timelines, chunk instruments, and clips into repo layout."""
    tl_dir = data_dir / "timelines"
    inst_dir = data_dir / "instruments"
    src_clips_dir = data_dir / "clips"

    if videos_spec == "all":
        vids = sorted(p.name.removesuffix(".timeline.json") for p in tl_dir.glob("*.timeline.json"))
    else:
        vids = _parse_videos_spec(videos_spec)

    if not vids:
        raise RuntimeError(f"No timelines found under {tl_dir} for videos={videos_spec!r}")

    out_inst_dir = repo_root / "output-instruments"
    out_clips_dir = repo_root / "output-teacher" / "clips"
    out_inst_dir.mkdir(parents=True, exist_ok=True)
    out_clips_dir.mkdir(parents=True, exist_ok=True)

    for vid in vids:
        tl_src = tl_dir / f"{vid}.timeline.json"
        inst_src = inst_dir / f"{vid}_chunk_instruments.csv"
        if not tl_src.exists():
            raise FileNotFoundError(f"Missing timeline file: {tl_src}")
        if not inst_src.exists():
            raise FileNotFoundError(f"Missing chunk instruments CSV: {inst_src}")

        vid_dir = repo_root / "videos" / vid
        vid_dir.mkdir(parents=True, exist_ok=True)
        for src, dst in [
            (tl_src, vid_dir / f"{vid}.timeline.json"),
            (inst_src, out_inst_dir / f"{vid}_chunk_instruments.csv"),
        ]:
            dst.unlink(missing_ok=True)
            dst.symlink_to(src.resolve())

        clips = sorted(src_clips_dir.glob(f"{vid}__*.mp4"))
        if not clips:
            raise FileNotFoundError(f"No clips found for {vid} under {src_clips_dir}")
        for clip in clips:
            dst = out_clips_dir / clip.name
            dst.unlink(missing_ok=True)
            dst.symlink_to(clip.resolve())

    return vids


def prepare_dataset(
    dataset_repo: str,
    data_dir: Path,
    videos_spec: str,
    token: str | None,
    max_workers: int = 4,
    force: bool = False,
) -> list[str]:
    """Download only required frozen inputs and symlink them into repo layout."""
    if not force and is_dataset_ready(data_dir, videos_spec):
        print(f">>> dataset already staged at {data_dir} (skipping HF download)", flush=True)
    else:
        from huggingface_hub import snapshot_download

        allow_patterns = build_dataset_allow_patterns(videos_spec)
        data_dir.mkdir(parents=True, exist_ok=True)
        print(
            f">>> dataset sync (filtered): {dataset_repo} -> {data_dir} "
            f"(videos={videos_spec}, max_workers={max_workers})",
            flush=True,
        )
        snapshot_download(
            repo_id=dataset_repo,
            repo_type="dataset",
            local_dir=str(data_dir),
            allow_patterns=allow_patterns,
            ignore_patterns=DATASET_IGNORE_PATTERNS,
            max_workers=max_workers,
            token=token,
        )

    vids = _materialize_dataset_symlinks(data_dir, videos_spec, Path.cwd())
    print(f">>> materialized symlinks for {len(vids)} video(s)", flush=True)
    return vids


def count_nonempty_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())


def count_nonempty_lines_bytes(data: bytes) -> int:
    return sum(1 for line in data.splitlines() if line.strip())


def _is_jsonl_merge_candidate(rel_path: str) -> bool:
    return rel_path.endswith("_reports.jsonl") or rel_path.endswith("_memory.jsonl")


def extract_zip_if_newer(zip_path: Path, model_tag: str, out_root: Path) -> int:
    """Extract missing files or strictly longer remote JSONLs from zip_path.

    Returns the number of files written into out_root / model_tag.
    """
    prefix = f"output-candidates/{model_tag}/"
    target_root = (out_root / model_tag).resolve()
    restored = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if not name.startswith(prefix):
                continue
            rel = name[len(prefix):]
            if not rel or rel.startswith("/"):
                continue
            dest = (target_root / rel).resolve()
            try:
                dest.relative_to(target_root)
            except ValueError:
                print(f"  WARN: skipping unsafe zip entry {name}", flush=True)
                continue

            if dest.exists():
                if not _is_jsonl_merge_candidate(rel):
                    continue
                data = zf.read(info)
                remote_n = count_nonempty_lines_bytes(data)
                local_n = count_nonempty_lines(dest)
                if remote_n <= local_n:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                restored += 1
                print(
                    f"  restored longer {rel} ({local_n} -> {remote_n} lines)",
                    flush=True,
                )
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(info))
                restored += 1

    return restored


def restore_from_hf_zip(
    hf_repo: str,
    model_tag: str,
    out_root: Path,
    token: str | None,
) -> tuple[bool, int]:
    """Download <model_tag>-results.zip from HF dataset repo and merge locally.

    Returns (remote_zip_found, restored_file_count).
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

    filename = f"{model_tag}-results.zip"
    print(f">>> HF resume check: {hf_repo}/{filename}", flush=True)
    try:
        cached = hf_hub_download(
            repo_id=hf_repo,
            repo_type="dataset",
            filename=filename,
            token=token,
        )
    except (EntryNotFoundError, RepositoryNotFoundError):
        print("  no remote checkpoint zip found (fresh run).", flush=True)
        return False, 0
    except Exception as exc:
        print(f"  WARN: HF resume download failed ({exc}); continuing locally.", flush=True)
        return False, 0

    restored = extract_zip_if_newer(Path(cached), model_tag, out_root)
    print(f"  HF resume merged {restored} file(s) from {filename}.", flush=True)
    return True, restored


def zip_results(model_tag: str, out_root: Path, outzip_path: Path) -> Path:
    """Atomically rebuild outzip_path with output-candidates/<model_tag>/."""
    model_out = out_root / model_tag
    if not model_out.exists():
        raise FileNotFoundError(f"Output directory does not exist: {model_out}")

    outzip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = outzip_path.with_suffix(outzip_path.suffix + ".tmp")
    prefix = f"output-candidates/{model_tag}"

    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(model_out.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(model_out).as_posix()
            zf.write(path, arcname=f"{prefix}/{rel}")

    os.replace(tmp_path, outzip_path)
    return outzip_path


def upload_zip_to_hf(
    hf_repo: str,
    outzip_path: Path,
    model_tag: str,
    private: bool,
    token: str | None,
) -> bool:
    """Upload outzip_path to HF dataset repo as <model_tag>-results.zip."""
    from huggingface_hub import HfApi

    filename = f"{model_tag}-results.zip"
    try:
        api = HfApi(token=token)
        api.create_repo(
            repo_id=hf_repo,
            repo_type="dataset",
            private=private,
            exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=str(outzip_path),
            path_in_repo=filename,
            repo_id=hf_repo,
            repo_type="dataset",
            commit_message=f"Sync {model_tag} candidate reports",
        )
        size_mb = outzip_path.stat().st_size / (1024 * 1024)
        print(f"  HF uploaded {filename} ({size_mb:.1f} MB) -> {hf_repo}", flush=True)
        return True
    except Exception as exc:
        print(f"  WARN: HF upload failed ({exc}); local zip kept at {outzip_path}", flush=True)
        return False


def download_model_essentials(
    model_id: str,
    local_dir: Path,
    token: str | None,
) -> Path:
    """Download only essential root model files, skipping checkpoints/logs."""
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f">>> model weights (essentials only): {model_id} -> {local_dir}", flush=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        allow_patterns=ESSENTIAL_ALLOW_PATTERNS,
        ignore_patterns=ESSENTIAL_IGNORE_PATTERNS,
        token=token,
    )
    return local_dir


def resolve_clips_dir() -> Path:
    if candidate_reports.CLIPS.exists():
        return candidate_reports.CLIPS
    fallback = Path.cwd() / "hf_dataset" / "clips"
    if fallback.exists():
        return fallback
    return candidate_reports.CLIPS


def audit_progress(
    model_tag: str,
    out_root: Path,
    clips_dir: Path,
    videos: list[str],
    settings: list[str],
) -> tuple[dict[tuple[str, str], tuple[int, int]], bool]:
    """Return ({(vid, setting): (done_count, expected_count)}, all_done)."""
    stats: dict[tuple[str, str], tuple[int, int]] = {}
    all_done = bool(videos and settings)
    for vid in videos:
        want = len(list(clips_dir.glob(f"{vid}__*.mp4")))
        for s in settings:
            master = out_root / model_tag / s / f"{vid}_reports.jsonl"
            got = len(read_done_ids(master)) if master.exists() else 0
            stats[(vid, s)] = (got, want)
            if want == 0 or got < want:
                all_done = False
    return stats, all_done


def _print_video_audit(
    vid: str,
    settings: list[str],
    stats: dict[tuple[str, str], tuple[int, int]],
) -> None:
    parts = []
    for s in settings:
        got, want = stats[(vid, s)]
        tag = "" if (want > 0 and got >= want) else " [partial]"
        parts.append(f"{s}: {got}/{want}{tag}")
    print(f">>> audit {vid}: " + "  |  ".join(parts), flush=True)


def _checkpoint_and_sync(
    model_tag: str,
    out_root: Path,
    outzip_path: Path,
    hf_repo: str | None,
    hf_private: bool,
    token: str | None,
) -> None:
    model_out = out_root / model_tag
    if not model_out.exists():
        return
    zip_results(model_tag, out_root, outzip_path)
    size_mb = outzip_path.stat().st_size / (1024 * 1024)
    print(f">>> checkpoint zip -> {outzip_path} ({size_mb:.1f} MB)", flush=True)
    if hf_repo:
        upload_zip_to_hf(hf_repo, outzip_path, model_tag, hf_private, token)


def _cleanup_cuda_and_weights(
    ctx: object | None,
    model_dir: Path,
    cleanup_weights: bool,
) -> None:
    if ctx is not None:
        del ctx
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if cleanup_weights and model_dir.exists():
        print(f">>> cleanup weights: deleting {model_dir}", flush=True)
        shutil.rmtree(model_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Single-load Qwen3-VL RLVR candidate runner with HF sync."
    )
    ap.add_argument("--model-id", default=None, help="HF repo id of the model")
    ap.add_argument("--model-tag", default=None, help="output subfolder/zip tag")
    ap.add_argument("--prepare-dataset-only", action="store_true")
    ap.add_argument("--dataset-repo", default="shahedm2001/cataract-video-to-report")
    ap.add_argument("--data-dir", default="/tmp/hf_dataset")
    ap.add_argument("--dataset-max-workers", type=int, default=4)
    ap.add_argument("--force-dataset-sync", action="store_true")
    ap.add_argument("--videos", default="all", help="'all' or comma list of video ids")
    ap.add_argument("--settings", default="s1,s3", help="comma list of {s1,s3} or aliases")
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--max-pixels", type=int, default=307200)
    ap.add_argument("--min-pixels", type=int, default=100352)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--models-dir", default="/tmp/models")
    ap.add_argument("--outzip-dir", default="/kaggle/working")
    ap.add_argument("--hf-output-repo", default=None)
    vis = ap.add_mutually_exclusive_group()
    vis.add_argument("--hf-private", dest="hf_private", action="store_true", default=True)
    vis.add_argument("--hf-public", dest="hf_private", action="store_false")
    ap.add_argument("--cleanup-weights", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = os.environ.get("HF_TOKEN") or None

    if args.prepare_dataset_only:
        prepare_dataset(
            dataset_repo=args.dataset_repo,
            data_dir=Path(args.data_dir),
            videos_spec=args.videos,
            token=token,
            max_workers=args.dataset_max_workers,
            force=args.force_dataset_sync,
        )
        return 0

    if not args.model_id or not args.model_tag:
        raise ValueError("--model-id and --model-tag are required unless --prepare-dataset-only is set")

    raw_settings = [s.strip().lower() for s in args.settings.split(",") if s.strip()]
    settings = [candidate_reports.SETTING_ALIASES.get(s, s) for s in raw_settings]
    if not settings or not (set(settings) <= set(candidate_reports.SETTINGS)):
        raise ValueError(f"Invalid --settings={args.settings!r}; expected subset of s1,s3")

    videos = resolve_videos(args.videos, candidate_reports.DEFAULT_VIDEOS)
    if not videos:
        raise RuntimeError(
            f"No videos found for --videos={args.videos!r} under {Path.cwd() / 'videos'}"
        )

    out_root = candidate_reports.OUT
    clips_dir = resolve_clips_dir()
    outzip_path = Path(args.outzip_dir) / f"{args.model_tag}-results.zip"
    model_dir = Path(args.models_dir) / args.model_tag

    print(
        f">>> run_rlvr_kaggle: model_tag={args.model_tag} model_id={args.model_id} "
        f"videos={len(videos)} settings={settings} max_frames={args.max_frames}",
        flush=True,
    )

    remote_found = False
    if args.hf_output_repo:
        remote_found, _ = restore_from_hf_zip(
            args.hf_output_repo, args.model_tag, out_root, token
        )

    stats, all_done = audit_progress(args.model_tag, out_root, clips_dir, videos, settings)
    missing_clips = [v for v in videos if stats[(v, settings[0])][1] == 0]
    if missing_clips:
        raise RuntimeError(
            f"Missing frozen clips under {clips_dir} for {len(missing_clips)} video(s): "
            f"{missing_clips[:5]}"
        )

    if all_done:
        print(
            f">>> SKIP {args.model_tag}: all {len(videos)} video(s) x {settings} complete.",
            flush=True,
        )
        if not outzip_path.exists() or (args.hf_output_repo and not remote_found):
            _checkpoint_and_sync(
                args.model_tag,
                out_root,
                outzip_path,
                args.hf_output_repo,
                args.hf_private,
                token,
            )
        return 0

    done_vids = sum(
        1 for v in videos if all(stats[(v, s)][0] >= stats[(v, s)][1] for s in settings)
    )
    print(f">>> progress before launch: {done_vids}/{len(videos)} videos complete", flush=True)

    ns = argparse.Namespace(
        model_tag=args.model_tag,
        chunks=None,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        fps=1.0,
        frame_size=480,
        max_frames=args.max_frames,
    )

    download_model_essentials(args.model_id, model_dir, token)
    ctx = None
    ran_any_video = False
    synced_cleanly = False
    try:
        backend = get_backend("qwen3vl", str(model_dir))
        print(f">>> Loading {model_dir} (backend=qwen3vl) ...", flush=True)
        ctx = backend.load()
        print(">>> Model loaded once for full sweep.", flush=True)

        for idx, vid in enumerate(videos, start=1):
            pending_settings = [
                s for s in settings if stats[(vid, s)][0] < stats[(vid, s)][1]
            ]
            if not pending_settings:
                print(f"-- [{idx}/{len(videos)}] skip {vid} (all settings done)", flush=True)
                continue

            print(
                f"\n>>> [{idx}/{len(videos)}] video={vid} pending={pending_settings}",
                flush=True,
            )
            ran_any_video = True
            synced_cleanly = False
            for s in pending_settings:
                candidate_reports.run_combo(backend, ctx, ns, vid, s)

            stats, _ = audit_progress(args.model_tag, out_root, clips_dir, videos, settings)
            _print_video_audit(vid, settings, stats)
            _checkpoint_and_sync(
                args.model_tag,
                out_root,
                outzip_path,
                args.hf_output_repo,
                args.hf_private,
                token,
            )
            synced_cleanly = True
    finally:
        if ran_any_video and not synced_cleanly:
            try:
                _checkpoint_and_sync(
                    args.model_tag,
                    out_root,
                    outzip_path,
                    args.hf_output_repo,
                    args.hf_private,
                    token,
                )
            except Exception as exc:
                print(f"  WARN: final checkpoint zip failed ({exc})", flush=True)
        _cleanup_cuda_and_weights(ctx, model_dir, args.cleanup_weights)
        ctx = None

    print(f">>> DONE {args.model_tag}. Zip: {outzip_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
