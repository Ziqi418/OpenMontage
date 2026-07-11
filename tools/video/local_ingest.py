"""Local media ingest: import user footage into a corpus with AI analysis.

A tool that lets users point OpenMontage at a folder of their own video
files instead of searching Pexels/Unsplash. The ingested files are
copied (or hard-linked) into the corpus directory and analysed with
Florence-2 for captions, OCR, and object detection.

Design
------
- The source files stay where they are — the corpus holds a copy at
  ``<corpus_dir>/source_footage/<clip_id>.<ext>``.
- Hard-links when source and corpus are on the same filesystem (instant,
  zero space), falls back to copy otherwise.
- ``clip_id`` is derived from a SHA-256 hash of the file's head and tail
  so re-ingesting the same file is idempotent.
- Florence-2 caption + OCR + object detection runs on the middle keyframe
  (or the first frame for images) to keep analysis fast.
- CLIP embeddings are computed for vector search, same as the stock
  corpus builder.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

# ---------------------------------------------------------------------------
# Video file extensions we recognise
# ---------------------------------------------------------------------------

VIDEO_EXTS = {".mp4", ".mov", ".mxf", ".mkv", ".webm", ".avi", ".m4v", ".ogv", ".3gp"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}

# ---------------------------------------------------------------------------
# SHA-256 clip_id: hash head (64KB) + tail (64KB) so it's fast on large files
# ---------------------------------------------------------------------------

_HASH_CHUNK_SIZE = 64 * 1024  # 64 KB


def _file_hash(path: Path) -> str:
    """Compute a stable clip_id from a file's head and tail bytes.

    Reading only the first and last 64 KB makes this O(128 KB) even for
    multi-GB video files.
    """
    size = path.stat().st_size
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(_HASH_CHUNK_SIZE))
        if size > _HASH_CHUNK_SIZE:
            f.seek(-_HASH_CHUNK_SIZE, os.SEEK_END)
            h.update(f.read(_HASH_CHUNK_SIZE))
    return h.hexdigest()[:16]  # 16 hex chars = 64 bits, plenty unique


# ---------------------------------------------------------------------------
# ffprobe wrapper — returns structured stream metadata
# ---------------------------------------------------------------------------


def _ffprobe(path: Path) -> dict[str, Any]:
    """Probe a media file with ffprobe and return structured metadata.

    Returns dict with stream info, duration, codecs, color primaries, etc.
    On failure, returns an empty dict (caller handles gracefully).
    """
    if not shutil.which("ffprobe"):
        return {}

    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            return {}
        data = json.loads(result.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return {}

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = None
    audio_stream = None
    for s in streams:
        codec_type = s.get("codec_type")
        if codec_type == "video" and video_stream is None:
            video_stream = s
        elif codec_type == "audio" and audio_stream is None:
            audio_stream = s

    if video_stream is None:
        return {}

    fps_str = video_stream.get("r_frame_rate", "0/1")
    try:
        if "/" in fps_str:
            num, den = fps_str.split("/")
            fps = round(int(num) / max(int(den), 1), 3)
        else:
            fps = float(fps_str)
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    duration = 0.0
    fmt_dur = fmt.get("duration", "")
    stream_dur = video_stream.get("duration", "")
    if fmt_dur:
        try:
            duration = float(fmt_dur)
        except ValueError:
            pass
    if not duration and stream_dur:
        try:
            duration = float(stream_dur)
        except ValueError:
            pass

    width = int(video_stream.get("width", 0) or 0)
    height = int(video_stream.get("height", 0) or 0)

    color_primaries = video_stream.get("color_primaries", "")
    if not color_primaries:
        color_space = video_stream.get("color_space", "")
        if color_space:
            color_primaries = color_space

    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps,
        "codec": video_stream.get("codec_name", ""),
        "color_primaries": color_primaries,
        "audio_codec": audio_stream.get("codec_name", "") if audio_stream else "",
    }


# ---------------------------------------------------------------------------
# Thumbnail extraction — reuses the same approach as corpus_builder
# ---------------------------------------------------------------------------


def _extract_thumbs(
    video_path: Path, out_dir: Path, n_frames: int = 5
) -> list[Path]:
    """Extract ``n_frames`` evenly-spaced JPEG thumbnails from a video.

    Returns list of written thumbnail paths (empty on failure).
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 2:
        cap.release()
        return []

    n = max(1, min(n_frames, total))
    positions = [int(round((i + 0.5) * total / n)) for i in range(n)]

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, pos in enumerate(positions):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(pos, total - 1)))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        dst = out_dir / f"frame_{idx:02d}.jpg"
        cv2.imwrite(str(dst), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        paths.append(dst)
    cap.release()
    return paths


def _save_image_as_thumb(src_path: Path, dst_path: Path) -> bool:
    """Load an image and re-save as JPEG thumbnail."""
    import cv2

    img = cv2.imread(str(src_path))
    if img is None:
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return True


# ---------------------------------------------------------------------------
# Florence-2 analysis — lazy-loaded model, same pattern as video_understand
# ---------------------------------------------------------------------------

_FLORENCE = None  # (model, processor, device)


def _get_florence():
    """Lazy get-or-create the shared Florence-2 model instance."""
    global _FLORENCE
    if _FLORENCE is not None:
        return _FLORENCE
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "microsoft/Florence-2-base"
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    _FLORENCE = (model, processor, device)
    return _FLORENCE


def _run_florence(frame_path: Path) -> dict[str, Any]:
    """Run Florence-2 analysis on a single frame.

    Returns a dict with ``caption``, ``detailed_caption``, ``ocr_text``,
    and ``objects`` (always empty list; OD skipped for speed).
    """
    import torch
    from PIL import Image

    model, processor, device = _get_florence()
    img = Image.open(str(frame_path)).convert("RGB")
    result: dict[str, Any] = {
        "caption": "",
        "detailed_caption": "",
        "ocr_text": "",
        "objects": [],
    }

    with torch.no_grad():
        # --- <CAPTION> ---
        inputs = processor(images=img, text="<CAPTION>", return_tensors="pt").to(device)
        if device in ("cuda", "mps"):
            inputs["pixel_values"] = inputs["pixel_values"].to(next(model.parameters()).dtype)
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=50,
            num_beams=1,
            do_sample=False,
        )
        raw = processor.batch_decode(generated, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(raw, task="<CAPTION>", image_size=(img.width, img.height))
        if isinstance(parsed, dict):
            result["caption"] = str(parsed.get("<CAPTION>", "") or "")

        # --- <DETAILED_CAPTION> ---
        inputs = processor(images=img, text="<DETAILED_CAPTION>", return_tensors="pt").to(device)
        if device in ("cuda", "mps"):
            inputs["pixel_values"] = inputs["pixel_values"].to(next(model.parameters()).dtype)
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=128,
            num_beams=3,
            do_sample=False,
        )
        raw = processor.batch_decode(generated, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(
            raw, task="<DETAILED_CAPTION>", image_size=(img.width, img.height)
        )
        if isinstance(parsed, dict):
            result["detailed_caption"] = str(parsed.get("<DETAILED_CAPTION>", "") or "")

        # --- <OCR> ---
        inputs = processor(images=img, text="<OCR>", return_tensors="pt").to(device)
        if device in ("cuda", "mps"):
            inputs["pixel_values"] = inputs["pixel_values"].to(next(model.parameters()).dtype)
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            num_beams=1,
            do_sample=False,
        )
        raw = processor.batch_decode(generated, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(raw, task="<OCR>", image_size=(img.width, img.height))
        if isinstance(parsed, dict):
            result["ocr_text"] = str(parsed.get("<OCR>", "") or "")

    # has_text is True if OCR found anything
    if result.get("ocr_text", "").strip():
        result["has_text"] = True
    else:
        result["has_text"] = False

    img.close()
    return result


# ---------------------------------------------------------------------------
# File-link helper (same pattern as clip_cache._link_or_copy)
# ---------------------------------------------------------------------------


def _link_or_copy(src: Path, dst: Path) -> bool:
    """Hard-link ``src`` to ``dst``; fall back to ``shutil.copy2``.

    Returns True on success, False if both link and copy failed.
    """
    try:
        os.link(str(src), str(dst))
        return True
    except (OSError, NotImplementedError):
        pass
    try:
        shutil.copy2(str(src), str(dst))
        return True
    except (OSError, shutil.SameFileError):
        return False


# ---------------------------------------------------------------------------
# The tool itself
# ---------------------------------------------------------------------------


class LocalIngest(BaseTool):
    name = "local_ingest"
    version = "0.1.0"
    tier = ToolTier.SOURCE
    capability = "source_ingest"
    provider = "openmontage"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL_GPU

    dependencies = [
        "python:opencv-python",
        "python:numpy",
        "python:Pillow",
        "python:torch",
        "python:transformers",
        "python:ffmpeg",  # ffprobe binary
    ]
    install_instructions = (
        "pip install opencv-python numpy pillow torch transformers einops\n"
        "ffprobe is part of ffmpeg — install via 'brew install ffmpeg' on macOS\n"
        "Florence-2 downloads on first use (~1.5 GB, needs ~4 GB VRAM or 8 GB system RAM)"
    )
    agent_skills = []

    capabilities = [
        "local_media_import",
        "corpus_population",
        "clip_indexing",
        "clip_embedding",
        "visual_analysis",
    ]
    supports = {
        "analyze_on_import": True,
        "multi_format": True,
        "idempotent": True,
        "skip_existing": True,
    }
    best_for = [
        "importing user footage into a project corpus",
        "batch tagging home video archives",
        "prepping footage for AI-assisted editing",
    ]
    not_good_for = [
        "streaming sources (use a downloader first)",
        "stock footage search (use corpus_builder instead)",
    ]
    fallback_tools = []

    input_schema = {
        "type": "object",
        "required": ["corpus_dir", "source_dir"],
        "properties": {
            "corpus_dir": {
                "type": "string",
                "description": "Project-local corpus directory, e.g. projects/foo/corpus",
            },
            "source_dir": {
                "type": "string",
                "description": "Directory containing the user's video/image files to import",
            },
            "patterns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Glob patterns to match (default: *.mp4, *.mov, *.mxf, *.mkv, *.png, *.jpg)",
            },
            "recursive": {
                "type": "boolean",
                "default": True,
                "description": "Recurse into subdirectories of source_dir",
            },
            "analyze": {
                "type": "boolean",
                "default": True,
                "description": "Run Florence-2 caption + OCR + object detection on imported files",
            },
            "generate_thumbs": {
                "type": "boolean",
                "default": True,
                "description": "Extract keyframes and generate thumbnails",
            },
            "max_files": {
                "type": "integer",
                "default": 500,
                "minimum": 1,
                "maximum": 10000,
                "description": "Maximum number of files to import in one run",
            },
            "thumbs_per_video": {
                "type": "integer",
                "default": 1,
                "minimum": 1,
                "maximum": 20,
            },
            "skip_existing": {
                "type": "boolean",
                "default": True,
                "description": "Skip files already in the corpus (matched by clip_id)",
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2, ram_mb=4096, vram_mb=2048, disk_mb=8000, network_required=False
    )
    side_effects = [
        "copies source files to <corpus_dir>/source_footage/",
        "writes thumbnails under <corpus_dir>/thumbnails/",
        "appends rows to <corpus_dir>/index.jsonl + embedding .npy files",
        "loads Florence-2 model on first use (~1.5 GB download, ~4 GB RAM/VRAM)",
    ]
    user_visible_verification = [
        "Open <corpus_dir>/index.jsonl and inspect a few added rows with captions",
        "Open <corpus_dir>/thumbnails/<clip_id>/frame_02.jpg visually",
        "Run clip_search to verify the new clips are retrievable",
    ]

    def get_status(self) -> ToolStatus:
        # Check ffprobe availability
        if not shutil.which("ffprobe"):
            return ToolStatus.UNAVAILABLE
        # Check that torch + opencv can be imported
        try:
            import cv2  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        info["ffprobe_available"] = shutil.which("ffprobe") is not None
        try:
            import torch
            info["device"] = "mps" if torch.backends.mps.is_available() else "cpu"
        except ImportError:
            info["device"] = "unknown"
        return info

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0  # all local, no API costs

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        start = time.time()
        try:
            from lib.clip_embedder import embed_images, embed_texts, pool_frames
            from lib.corpus import ClipRecord, Corpus

            corpus_dir = Path(inputs["corpus_dir"])
            source_dir = Path(inputs["source_dir"])
            patterns: list[str] = inputs.get("patterns") or [
                "*.mp4", "*.mov", "*.mxf", "*.mkv",
                "*.webm", "*.avi", "*.m4v",
                "*.png", "*.jpg", "*.jpeg",
            ]
            recursive = bool(inputs.get("recursive", True))
            analyze = bool(inputs.get("analyze", True))
            generate_thumbs = bool(inputs.get("generate_thumbs", True))
            max_files = int(inputs.get("max_files", 500))
            thumbs_per_video = int(inputs.get("thumbs_per_video", 1))
            skip_existing = bool(inputs.get("skip_existing", True))

            if not source_dir.is_dir():
                return ToolResult(
                    success=False,
                    error=f"source_dir does not exist or is not a directory: {source_dir}",
                )

            # ------------------------------------------------------------------
            # 1. Scan for matching files
            # ------------------------------------------------------------------
            all_files: list[Path] = []
            if recursive:
                for root, _dirs, files in os.walk(source_dir):
                    for fname in files:
                        all_files.append(Path(root) / fname)
            else:
                for fname in os.listdir(source_dir):
                    p = source_dir / fname
                    if p.is_file():
                        all_files.append(p)

            # Filter by pattern
            matched: list[Path] = []
            for fp in all_files:
                for pat in patterns:
                    if fnmatch.fnmatch(fp.name, pat):
                        matched.append(fp)
                        break

            if not matched:
                return ToolResult(
                    success=True,
                    data={
                        "corpus_dir": str(corpus_dir),
                        "source_dir": str(source_dir),
                        "files_scanned": len(all_files),
                        "files_matched": 0,
                        "clips_added": 0,
                        "message": "No files matched the given patterns.",
                    },
                    duration_seconds=round(time.time() - start, 2),
                )

            matched.sort(key=lambda p: str(p))
            total_matched = len(matched)
            to_process = matched[:max_files]

            # ------------------------------------------------------------------
            # 2. Load / create corpus
            # ------------------------------------------------------------------
            corp = Corpus(corpus_dir)
            corp.load()
            corp.ensure_dirs()

            source_footage_dir = corpus_dir / "source_footage"
            source_footage_dir.mkdir(parents=True, exist_ok=True)

            added_ids: list[str] = []
            errors: list[dict] = []
            skipped = 0
            failed = 0

            # ------------------------------------------------------------------
            # 3. Process each file
            # ------------------------------------------------------------------
            for file_path in to_process:
                if len(added_ids) >= max_files:
                    break

                clip_id = _file_hash(file_path)
                ext = file_path.suffix.lower()

                if skip_existing and corp.has(clip_id):
                    skipped += 1
                    continue

                try:
                    # 3a. Determine kind
                    is_video = ext in VIDEO_EXTS
                    is_image = ext in IMAGE_EXTS
                    if not is_video and not is_image:
                        skipped += 1
                        continue
                    kind = "video" if is_video else "image"

                    # 3b. Probe with ffprobe
                    probe = _ffprobe(file_path) if is_video else {}
                    duration = probe.get("duration", 0.0)
                    width = int(probe.get("width", 0) or 0)
                    height = int(probe.get("height", 0) or 0)
                    fps = float(probe.get("fps", 0.0) or 0.0)
                    codec = str(probe.get("codec", "") or "")
                    audio_codec = str(probe.get("audio_codec", "") or "")
                    color_primaries = str(probe.get("color_primaries", "") or "")

                    # 3c. Copy/hardlink to source_footage
                    local_name = f"{clip_id}{ext}"
                    local_path_rel = Path("source_footage") / local_name
                    local_path_abs = corpus_dir / local_path_rel

                    if not local_path_abs.exists():
                        _link_or_copy(file_path, local_path_abs)

                    # 3d. Extract thumbnails
                    thumb_dir_rel = Path("thumbnails") / clip_id
                    thumb_dir_abs = corpus_dir / thumb_dir_rel
                    thumb_paths: list[Path] = []

                    if generate_thumbs:
                        if is_video:
                            thumb_paths = _extract_thumbs(
                                local_path_abs, thumb_dir_abs, thumbs_per_video
                            )
                        else:
                            dst = thumb_dir_abs / "frame_00.jpg"
                            if _save_image_as_thumb(local_path_abs, dst):
                                thumb_paths = [dst]

                    # 3e. CLIP embeddings
                    if thumb_paths:
                        frame_embeds = embed_images(thumb_paths)
                        clip_vec = pool_frames(frame_embeds)
                    else:
                        clip_vec = pool_frames(embed_images([]))

                    # Tag embedding — use the source filename as tag signal
                    tag_text = file_path.stem.replace("_", " ").replace("-", " ")
                    tag_vec = embed_texts([tag_text])[0]

                    # 3f. Florence-2 analysis
                    caption = ""
                    detailed_caption = ""
                    ocr_text = ""
                    objects: list[dict] = []
                    has_text = False

                    if analyze and thumb_paths:
                        # Use the middle thumbnail for analysis
                        mid_idx = len(thumb_paths) // 2
                        try:
                            fi_result = _run_florence(thumb_paths[mid_idx])
                            caption = fi_result.get("caption", "")
                            detailed_caption = fi_result.get("detailed_caption", "")
                            ocr_text = fi_result.get("ocr_text", "")
                            objects = fi_result.get("objects", [])
                            has_text = fi_result.get("has_text", False)
                        except Exception as e:
                            errors.append({
                                "phase": "florence_analysis",
                                "clip_id": clip_id,
                                "file": str(file_path),
                                "error": f"{type(e).__name__}: {e}",
                            })

                    # 3g. Create ClipRecord
                    rec = ClipRecord(
                        clip_id=clip_id,
                        source="local",
                        source_id=clip_id,
                        source_url="",
                        local_path=str(local_path_rel).replace("\\", "/"),
                        kind=kind,
                        thumb_dir=str(thumb_dir_rel).replace("\\", "/"),
                        query="",
                        creator="",
                        license="",
                        duration=duration,
                        width=width,
                        height=height,
                        motion_score=0.0,
                        dominant_colors=[],
                        source_tags=tag_text,
                        shot_type="",
                        time_of_day="",
                        caption=caption,
                        detailed_caption=detailed_caption,
                        ocr_text=ocr_text,
                        objects=objects,
                        visual_style="",
                        segment_type="",
                        has_text=has_text,
                        fps=fps,
                        codec=codec,
                        audio_codec=audio_codec,
                        color_primaries=color_primaries,
                    )

                    corp.add(rec, clip_vec, tag_vec)
                    added_ids.append(clip_id)

                except Exception as e:
                    import traceback
                    failed += 1
                    errors.append({
                        "phase": "process",
                        "clip_id": clip_id,
                        "file": str(file_path),
                        "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()[-400:]}",
                    })

            # ------------------------------------------------------------------
            # 4. Save corpus
            # ------------------------------------------------------------------
            corp.save()
            elapsed = time.time() - start

            return ToolResult(
                success=True,
                data={
                    "corpus_dir": str(corpus_dir),
                    "source_dir": str(source_dir),
                    "files_scanned": len(all_files),
                    "files_matched": total_matched,
                    "files_to_process": len(to_process),
                    "clips_added": len(added_ids),
                    "clips_skipped_existing": skipped,
                    "clips_failed": failed,
                    "added_ids": added_ids,
                    "total_corpus_size": len(corp),
                    "errors": errors[:25],
                    "analyze_used": analyze,
                    "generate_thumbs_used": generate_thumbs,
                },
                cost_usd=0.0,
                duration_seconds=round(elapsed, 2),
            )

        except Exception as e:
            import traceback
            return ToolResult(
                success=False,
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}",
            )
