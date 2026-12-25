"""FFmpeg wrapper for video processing operations."""

import logging
import subprocess
import threading
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from core.binary_resolver import find_binary, get_subprocess_kwargs
from core.paths import is_frozen

logger = logging.getLogger(__name__)


class FFmpegProcessor:
    """Handles FFmpeg operations for video processing."""

    def __init__(self):
        self.ffmpeg_path = find_binary("ffmpeg")
        self.ffprobe_path = find_binary("ffprobe")
        self.ffmpeg_available = self.ffmpeg_path is not None
        self.ffprobe_available = self.ffprobe_path is not None

        if not self.ffmpeg_available:
            if is_frozen():
                logger.warning("FFmpeg not found — features requiring FFmpeg will be disabled")
            else:
                raise RuntimeError(
                    "FFmpeg not found. Please install FFmpeg and ensure it's in your PATH."
                )

        if not self.ffprobe_available:
            if is_frozen():
                logger.warning("FFprobe not found — features requiring FFprobe will be disabled")
            else:
                raise RuntimeError(
                    "FFprobe not found. Please install FFmpeg and ensure it's in your PATH."
                )

    def refresh_binaries(self) -> None:
        """Re-check for FFmpeg/FFprobe after a download completes."""
        self.ffmpeg_path = find_binary("ffmpeg")
        self.ffprobe_path = find_binary("ffprobe")
        self.ffmpeg_available = self.ffmpeg_path is not None
        self.ffprobe_available = self.ffprobe_path is not None

    def extract_clip(
        self,
        input_path: Path,
        output_path: Path,
        start_seconds: float,
        duration_seconds: float,
        fps: float = 30.0,
        accurate: bool = True,
    ) -> bool:
        """
        Extract a clip from a video file.

        Args:
            input_path: Source video file
            output_path: Output clip file
            start_seconds: Start time in seconds
            duration_seconds: Duration in seconds
            fps: Frame rate (used for frame-accurate cutting)
            accurate: If True, re-encode for frame-accurate cuts (slower but precise)

        Returns:
            True if successful
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Extracting clip: input=%s output=%s start=%.3fs duration=%.3fs fps=%.3f accurate=%s",
            input_path,
            output_path,
            start_seconds,
            duration_seconds,
            fps,
            accurate,
        )

        # Subtract one frame so the cut excludes the first frame of the next scene
        frame_duration = 1.0 / fps

        if accurate:
            # Re-encode for frame-accurate cutting
            # Use -ss before -i for fast seeking, then accurate cut
            cmd = [
                self.ffmpeg_path,
                "-y",
                "-ss", str(start_seconds),
                "-i", str(input_path),
                "-to", str(duration_seconds - frame_duration),  # Relative to seek point
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "18",  # High quality
                "-c:a", "aac",
                "-b:a", "192k",
            ]
        else:
            # Stream copy - fast but only keyframe-accurate
            cmd = [
                self.ffmpeg_path,
                "-y",
                "-ss", str(start_seconds),
                "-i", str(input_path),
                "-to", str(duration_seconds - frame_duration),
                "-c", "copy",
                "-avoid_negative_ts", "make_zero",
            ]

        cmd.append(str(output_path))

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout for clip extraction
            **get_subprocess_kwargs(),
        )

        if result.returncode != 0:
            logger.error(
                "FFmpeg clip extraction failed: input=%s output=%s returncode=%s stderr=%s",
                input_path,
                output_path,
                result.returncode,
                (result.stderr or "").strip()[-1000:],
            )

        return result.returncode == 0

    def get_video_info(self, video_path: Path) -> dict:
        """
        Get video metadata using FFprobe.

        Returns dict with: duration, fps, width, height, codec
        """
        cmd = [
            self.ffprobe_path,
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                                **get_subprocess_kwargs())
        if result.returncode != 0:
            raise RuntimeError(f"FFprobe failed: {result.stderr}")

        import json
        data = json.loads(result.stdout)

        # Find video stream
        video_stream = None
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video":
                video_stream = stream
                break

        if not video_stream:
            raise ValueError("No video stream found")

        # Parse frame rate (can be "30/1" or "29.97")
        fps_str = video_stream.get("r_frame_rate", "30/1")
        if "/" in fps_str:
            num, den = fps_str.split("/")
            fps = float(num) / float(den)
        else:
            fps = float(fps_str)

        return {
            "duration": float(data.get("format", {}).get("duration", 0)),
            "fps": fps,
            "width": int(video_stream.get("width", 0)),
            "height": int(video_stream.get("height", 0)),
            "codec": video_stream.get("codec_name", "unknown"),
        }

    def get_audio_info(self, audio_path: Path) -> dict:
        """Get audio metadata using FFprobe.

        Returns dict with: duration, sample_rate, channels, codec

        Raises:
            RuntimeError: If FFprobe fails or no audio stream is found
        """
        cmd = [
            self.ffprobe_path,
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(audio_path),
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30,
            **get_subprocess_kwargs(),
        )
        if result.returncode != 0:
            raise RuntimeError(f"FFprobe failed: {result.stderr}")

        import json
        data = json.loads(result.stdout)

        audio_stream = None
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "audio":
                audio_stream = stream
                break

        if not audio_stream:
            raise ValueError("No audio stream found")

        return {
            "duration": float(data.get("format", {}).get("duration", 0)),
            "sample_rate": int(audio_stream.get("sample_rate", 0)),
            "channels": int(audio_stream.get("channels", 0)),
            "codec": audio_stream.get("codec_name", "unknown"),
        }


def extract_frame(
    video_path: Path,
    frame_number: int,
    output_path: Path,
    fps: float,
) -> bool:
    """Extract a single frame from a video file.

    Args:
        video_path: Path to the video file
        frame_number: The frame number to extract (0-indexed)
        output_path: Path where the frame image will be saved
        fps: Video frame rate (used to calculate timestamp)

    Returns:
        True if extraction was successful, False otherwise
    """
    ffmpeg_path = find_binary("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("FFmpeg not found")

    # Calculate timestamp from frame number
    timestamp = frame_number / fps

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_path,
        "-y",
        "-ss", str(timestamp),
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", "2",  # High quality JPEG
        str(output_path),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
        **get_subprocess_kwargs(),
    )

    return result.returncode == 0 and output_path.exists()


# ---------------------------------------------------------------------------
# Batch frame extraction
# ---------------------------------------------------------------------------

_DEFAULT_PNG_SIZE_ESTIMATE = 500 * 1024  # ~500 KB per 1080p PNG frame


def estimate_extraction_size(
    video_path: Path,
    fps: float,
    mode: str,
    interval: int,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> tuple[int, int]:
    """Estimate disk usage and frame count for a batch extraction.

    Args:
        video_path: Source video file (used only for duration lookup when
            *end_frame* is ``None``).
        fps: Video frame rate.
        mode: Extraction mode – ``"all"``, ``"interval"``, or ``"smart"``.
        interval: Every Nth frame (only meaningful for ``"interval"`` mode).
        start_frame: First frame to extract (0-indexed).
        end_frame: Last frame (exclusive).  ``None`` means until end of video.

    Returns:
        ``(estimated_bytes, frame_count)`` tuple.
    """
    if end_frame is None:
        # Derive total frames from video duration
        ffprobe_path = find_binary("ffprobe")
        if ffprobe_path is None:
            raise RuntimeError("FFprobe not found")
        import json

        cmd = [
            ffprobe_path,
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                                **get_subprocess_kwargs())
        if result.returncode != 0:
            raise RuntimeError(f"FFprobe failed: {result.stderr}")
        data = json.loads(result.stdout)
        duration = float(data.get("format", {}).get("duration", 0))
        end_frame = int(duration * fps)

    total_frames_in_range = max(0, end_frame - start_frame)

    if mode == "interval":
        frame_count = max(0, (total_frames_in_range + interval - 1) // interval)
    elif mode == "smart":
        # Heuristic: assume ~1 scene change per 3 seconds of footage
        duration_secs = total_frames_in_range / fps if fps > 0 else 0
        frame_count = max(1, int(duration_secs / 3))
    else:  # "all"
        frame_count = total_frames_in_range

    estimated_bytes = frame_count * _DEFAULT_PNG_SIZE_ESTIMATE
    return estimated_bytes, frame_count


@lru_cache(maxsize=4)
def _frame_sync_flags(ffmpeg_path: str) -> tuple[str, str]:
    """Preserve frame ordinals on both FFmpeg 4.4 and builds without -vsync."""
    help_text = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-h", "full"], capture_output=True,
        timeout=30, **get_subprocess_kwargs(),
    ).stdout
    return ("-fps_mode", "passthrough") if b"-fps_mode" in help_text else ("-vsync", "0")


def extract_frames_batch(
    video_path: Path,
    output_dir: Path,
    fps: float,
    mode: str = "all",
    interval: int = 1,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> list[Path]:
    """Extract frames from a video in batch.

    Args:
        video_path: Source video file.
        output_dir: Directory to write extracted PNG frames into.
        fps: Video frame rate.
        mode: ``"all"`` extracts every frame, ``"interval"`` every *interval*-th
            frame, ``"smart"`` extracts frames at scene changes.
        interval: Frame interval for ``"interval"`` mode.
        start_frame: First frame (0-indexed, inclusive).
        end_frame: Last frame (exclusive).  ``None`` means until end of video.
        progress_callback: ``callback(current, total)`` invoked after extraction.
        cancel_event: When set, the extraction is aborted early.

    Returns:
        Sorted paths named ``frame_<source_index>.png`` (zero-based).
        Existing extracted images in the output directory are never overwritten.
    """
    from math import isfinite

    if mode not in ("all", "interval", "smart"):
        raise ValueError("Unknown frame extraction mode")
    if not isfinite(fps) or fps <= 0:
        raise ValueError("Frame rate must be positive and finite")
    if type(interval) is not int or interval < 1:
        raise ValueError("Frame interval must be a positive integer")
    if type(start_frame) is not int or start_frame < 0 or (
        end_frame is not None and (type(end_frame) is not int or end_frame <= start_frame)
    ):
        raise ValueError("Frame range must be nonnegative and nonempty")
    if any(output_dir.glob("frame_*.png")):
        raise ValueError("Frame output directory already contains extracted frames")
    ffmpeg_path = find_binary("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("FFmpeg not found")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Early cancellation check
    if cancel_event is not None and cancel_event.is_set():
        return []

    # Compute estimated total for progress reporting
    _, estimated_total = estimate_extraction_size(
        video_path, fps, mode, interval, start_frame, end_frame,
    )

    # Preserve decoded source ordinals as integer PTS. The image encoder uses
    # the same 1-second time base, so frame_pts filenames carry exact indices
    # even after interval/scene selection. PNGs have no playback timing.
    filters = ["settb=1/1", "setpts=N"]
    trim = f"trim=start_frame={start_frame}"
    if end_frame is not None:
        trim += f":end_frame={end_frame}"
    filters.append(trim)
    if mode == "interval":
        filters.append(f"select=not(mod(n\\,{interval}))")
    elif mode == "smart":
        filters.append("select=gt(scene\\,0.3)")
    cmd = [
        ffmpeg_path, "-v", "error", "-nostdin", "-n", "-i", str(video_path),
        "-map", "0:v:0", "-an", "-vf", ",".join(filters),
        "-enc_time_base", "1:1", *_frame_sync_flags(ffmpeg_path), "-frame_pts", "1",
        str(output_dir / "frame_%06d.png"),
    ]

    # communicate() drains stderr while waiting; wait() with a pipe can deadlock.
    with subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        **get_subprocess_kwargs(),
    ) as process:
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    try:
                        process.communicate(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.communicate()
                    return []
                try:
                    _, stderr = process.communicate(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        if process.returncode != 0:
            message = stderr.decode("utf-8", errors="replace") if stderr else ""
            raise RuntimeError(f"FFmpeg frame extraction failed (rc={process.returncode}): {message}")

    # Collect results ---------------------------------------------------------
    extracted = sorted(output_dir.glob("frame_*.png"), key=lambda path: int(path.stem.removeprefix("frame_")))

    if progress_callback is not None:
        progress_callback(len(extracted), estimated_total)

    return extracted
