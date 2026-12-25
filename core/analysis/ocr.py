"""On-screen text extraction using PaddleOCR with VLM fallback.

This module provides text extraction from video frames using a hybrid approach:
1. PaddleOCR PP-OCRv5 (local, fast, free) for text detection + recognition
2. VLM fallback (GPT-4o, Claude, Gemini) for stylized or hard-to-read text

PaddleOCR handles both text detection and recognition in one pass,
replacing the previous EAST + Tesseract pipeline.
"""

import logging
import tempfile
import threading
from pathlib import Path
from typing import Optional, Callable
from core.runtime_families import isolated

logger = logging.getLogger(__name__)

# Thread-safe PaddleOCR availability check
_paddleocr_available: Optional[bool] = None
_paddleocr_lock = threading.Lock()

# Lazy-loaded PaddleOCR instance (heavy init, reuse across calls)
_ocr_engine = None
_ocr_engine_lock = threading.Lock()


def ensure_ocr_runtime_available():
    """Validate that the OCR runtime imports cleanly."""
    global _paddleocr_available

    try:
        from paddleocr import PaddleOCR

        _paddleocr_available = True
        return PaddleOCR
    except Exception as e:
        raise RuntimeError(f"OCR runtime is incomplete: {e}") from e


def _check_paddleocr() -> bool:
    """Check if PaddleOCR is installed and available.

    Returns:
        True if PaddleOCR is available, False otherwise.
    """
    global _paddleocr_available
    from core.runtime_families import family_isolated

    if family_isolated("ocr"):
        return True  # the ocr worker owns the runtime; it reports a missing install itself
    if _paddleocr_available is not None:
        return _paddleocr_available

    with _paddleocr_lock:
        if _paddleocr_available is None:
            try:
                ensure_ocr_runtime_available()
                _paddleocr_available = True
                logger.info("PaddleOCR available")
            except Exception as e:
                _paddleocr_available = False
                logger.info(f"PaddleOCR not available: {e}")

    return _paddleocr_available


def _construct_paddle_engine(PaddleOCR):
    """Build the engine for PaddleOCR 2.x (``use_angle_cls``/``show_log``) or 3.x."""
    import inspect

    try:
        parameters = inspect.signature(PaddleOCR.__init__).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "show_log" in parameters or not parameters:
        engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        is_v3 = False
    else:
        # PaddleOCR 3.x: the document-orientation/unwarping stages are not needed
        # for video frames and only add model downloads.
        engine = PaddleOCR(
            lang="en", use_textline_orientation=True,
            use_doc_orientation_classify=False, use_doc_unwarping=False,
            # Paddle's oneDNN backend fails on PP-OCRv6 array attributes (#79749).
            enable_mkldnn=False,
        )
        is_v3 = True
    try:
        engine._scene_ripper_v3 = is_v3  # decided once, at construction, per engine instance
    except AttributeError:
        pass
    return engine


def _paddle_lines(result) -> list[tuple[str, float]]:
    """Normalize PaddleOCR 2.x (``ocr``) and 3.x (``predict``) outputs to (text, confidence)."""
    lines: list[tuple[str, float]] = []
    for page in result or []:
        # 3.x: an OCRResult mapping with rec_texts/rec_scores; 2.x: a list of [bbox, (text, conf)]
        texts = page.get("rec_texts") if hasattr(page, "get") else None
        if texts is not None:
            scores = page.get("rec_scores") or []
            for index, text in enumerate(texts):
                score = float(scores[index]) if index < len(scores) else 0.0
                lines.append((str(text), score))
            continue
        for line in page or []:
            try:
                text, conf = line[1][0], line[1][1]
            except (IndexError, TypeError, KeyError):
                continue
            lines.append((str(text), float(conf)))
    return lines


def _get_ocr_engine():
    """Get or create PaddleOCR engine (thread-safe singleton)."""
    global _ocr_engine

    if _ocr_engine is not None:
        return _ocr_engine

    with _ocr_engine_lock:
        if _ocr_engine is None:
            PaddleOCR = ensure_ocr_runtime_available()

            try:
                import certifi
                import os as _os
                _os.environ.setdefault("SSL_CERT_FILE", certifi.where())
                _os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
            except ImportError:
                pass

            logger.info("Initializing PaddleOCR engine...")
            try:
                _ocr_engine = _construct_paddle_engine(PaddleOCR)
            except Exception as e:
                from core.errors import ModelDownloadError

                raise ModelDownloadError(
                    f"Failed to initialize PaddleOCR (model download may have failed): {e}"
                ) from e
            logger.info("PaddleOCR engine ready")

    return _ocr_engine


def is_paddleocr_available() -> bool:
    """Public function to check PaddleOCR availability."""
    return _check_paddleocr()


# Legacy alias
def is_tesseract_available() -> bool:
    """Check if local OCR is available. Now backed by PaddleOCR."""
    return _check_paddleocr()


@isolated("ocr", "ocr.paddle", decode=lambda v: (str(v[0]), float(v[1])))
def paddle_extract_text(frame_path: Path, *, cancel_event: Optional[threading.Event] = None) -> tuple[str, float]:
    """Run PaddleOCR on one frame; returns (joined text, mean confidence).

    ``cancel_event`` is checked between loading the engine and inference (in
    the worker it is the task's cancel flag).
    """
    ocr = _get_ocr_engine()
    if cancel_event is not None and cancel_event.is_set():
        return "", 0.0
    if getattr(ocr, "_scene_ripper_v3", False) is True:
        result = ocr.predict(str(frame_path))  # PaddleOCR 3.x
    else:
        result = ocr.ocr(str(frame_path), cls=True)  # PaddleOCR 2.x
    words = []
    confidences = []
    for line_text, line_conf in _paddle_lines(result):
        if line_text.strip():
            words.append(line_text.strip())
            confidences.append(line_conf)
    if not words:
        return "", 0.0
    return " ".join(words), sum(confidences) / len(confidences)


def extract_text_from_frame(
    frame_path: Path,
    use_vlm_fallback: bool = True,
    vlm_model: Optional[str] = None,
    vlm_only: bool = False,
    confidence_threshold: float = 0.6,
    skip_detection: bool = False,
    *,
    cancel_event: Optional[threading.Event] = None,
    raise_errors: bool = False,
) -> tuple[str, float, str]:
    """Extract text from a single video frame.

    Uses PaddleOCR first (if available), then falls back to VLM
    if PaddleOCR fails or returns low-confidence results.

    Args:
        frame_path: Path to the frame image file
        use_vlm_fallback: Whether to use VLM if PaddleOCR fails or has low confidence
        vlm_model: VLM model to use for fallback (default: from settings)
        vlm_only: If True, skip PaddleOCR and only use VLM
        confidence_threshold: Minimum confidence to accept PaddleOCR result (0.0-1.0)
        skip_detection: Ignored (PaddleOCR handles detection internally)
        cancel_event: Stop between provider calls and discard late results.
        raise_errors: Let shared operations distinguish failure from valid empty text.

    Returns:
        Tuple of (text, confidence, source) where:
        - text: The extracted text content
        - confidence: Confidence score from 0.0 to 1.0
        - source: "paddleocr", "vlm", or "none"
    """
    cancel = cancel_event or threading.Event()
    if cancel.is_set():
        return ("", 0.0, "none")

    # VLM-only mode: skip PaddleOCR entirely
    if vlm_only:
        if not use_vlm_fallback:
            if raise_errors:
                raise ValueError("VLM-only OCR requires VLM extraction to be enabled")
            logger.warning(
                "extract_text_from_frame called with vlm_only=True but use_vlm_fallback=False. "
                "This is a contradictory configuration; returning empty result."
            )
            return ("", 0.0, "none")
        try:
            text, conf = _vlm_text_extraction(frame_path, vlm_model)
            if cancel.is_set():
                return ("", 0.0, "none")
            if text:
                logger.debug(f"VLM extracted (VLM-only): '{text[:50]}...' (confidence: {conf:.2f})")
                return (text, conf, "vlm")
        except Exception as e:
            if raise_errors:
                raise
            logger.warning(f"VLM text extraction failed: {e}")
        return ("", 0.0, "none")

    text = ""
    confidence = 0.0
    source = "paddleocr"
    failure: Optional[Exception] = None

    # Try PaddleOCR first (the local runtime; isolated to the ocr worker family)
    if _check_paddleocr():
        try:
            if cancel.is_set():
                return ("", 0.0, "none")
            text, confidence = paddle_extract_text(frame_path, cancel_event=cancel)
            if text:
                source = "paddleocr"
                logger.debug(f"PaddleOCR extracted: '{text[:50]}...' (confidence: {confidence:.2f})")
        except Exception as e:
            failure = e
            logger.warning(f"PaddleOCR extraction failed: {e}")
    else:
        failure = RuntimeError("Local OCR runtime is unavailable")

    if cancel.is_set():
        return ("", 0.0, "none")

    # VLM fallback if PaddleOCR unavailable or low confidence
    if use_vlm_fallback and (not text or confidence < confidence_threshold):
        try:
            vlm_text, vlm_conf = _vlm_text_extraction(frame_path, vlm_model)
            failure = None
            if vlm_text and (not text or vlm_conf > confidence):
                text = vlm_text
                confidence = vlm_conf
                source = "vlm"
                logger.debug(f"VLM extracted: '{text[:50]}...' (confidence: {confidence:.2f})")
        except Exception as e:
            failure = e
            logger.warning(f"VLM text extraction failed: {e}")

    if cancel.is_set():
        return ("", 0.0, "none")
    if raise_errors and failure is not None and not text:
        raise failure
    return text, confidence, source


def _vlm_text_extraction(
    frame_path: Path,
    model: Optional[str] = None,
) -> tuple[str, float]:
    """Extract text using Vision Language Model.

    Args:
        frame_path: Path to the frame image
        model: VLM model to use (default: from settings)

    Returns:
        Tuple of (text, confidence) where confidence is estimated.
    """
    from core.llm_client import complete_routed
    from core.analysis.description import encode_image_base64
    from core.settings import load_settings, get_gemini_api_key, get_openai_api_key, get_anthropic_api_key

    settings = load_settings()
    model = model or settings.description_model_cloud or "gemini-3-flash-preview"
    original_model = model

    # Normalize model name for LiteLLM
    if "gemini" in model.lower() and not any(model.startswith(p) for p in ["gemini/", "vertex_ai/"]):
        model = f"gemini/{model}"
    elif "claude" in model.lower() and not any(model.startswith(p) for p in ["anthropic/", "bedrock/"]):
        model = f"anthropic/{model}"

    # Get appropriate API key
    api_key = None
    if "gpt" in model.lower() or "openai" in model.lower():
        api_key = get_openai_api_key()
    elif "claude" in model.lower() or "anthropic" in model.lower():
        api_key = get_anthropic_api_key()
    elif "gemini" in model.lower():
        api_key = get_gemini_api_key()

    if not api_key:
        raise ValueError(f"No API key found for VLM model {original_model}")

    base64_image = encode_image_base64(frame_path)

    from core.analysis_model_identity import OCR_PROMPT

    prompt = OCR_PROMPT

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                },
            ],
        }
    ]

    logger.debug(f"Calling VLM for text extraction with model={model}")
    response = complete_routed(
        model=model,
        messages=messages,
        api_key=api_key,
    )

    text = response.choices[0].message.content.strip()

    if text == "NO_TEXT_FOUND":
        return "", 0.0

    # VLM confidence is estimated - we trust VLM output fairly highly
    confidence = 0.85 if text else 0.0
    return text, confidence


def extract_text_from_clip(
    clip,
    source,
    num_keyframes: int = 3,
    use_vlm_fallback: bool = True,
    vlm_model: Optional[str] = None,
    vlm_only: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    use_text_detection: bool = True,
    *,
    cancel_event: Optional[threading.Event] = None,
    raise_errors: bool = False,
) -> list:
    """Extract text from multiple keyframes of a clip.

    Samples keyframes evenly across the clip and runs OCR on each.
    Results are returned as a list of ExtractedText objects.

    Args:
        clip: Clip object with start_frame and end_frame
        source: Source object containing the video file path and fps
        num_keyframes: Number of frames to sample (default 3: start, middle, end)
        use_vlm_fallback: Whether to use VLM for low-confidence results
        vlm_model: VLM model to use (default: from settings)
        vlm_only: If True, skip PaddleOCR and only use VLM
        progress_callback: Optional callback(current, total) for progress updates
        use_text_detection: Ignored (PaddleOCR handles detection internally)
        cancel_event: Stop between keyframes and discard an incomplete clip.
        raise_errors: Fail the clip if decoding or extracting any keyframe fails.

    Returns:
        List of ExtractedText objects from models/clip.py
    """
    from core.ffmpeg import extract_frame
    from models.clip import ExtractedText

    results = []
    cancel = cancel_event or threading.Event()
    if cancel.is_set():
        return results

    # Calculate keyframe positions
    total_frames = clip.end_frame - clip.start_frame
    if total_frames <= 0:
        logger.warning(f"Clip {clip.id} has no frames")
        return results

    # Constrain num_keyframes
    num_keyframes = min(max(1, num_keyframes), 5)

    # Distribute keyframes evenly
    if num_keyframes >= total_frames:
        frame_positions = list(range(clip.start_frame, clip.end_frame))
    elif num_keyframes == 1:
        # Just the middle frame
        frame_positions = [clip.start_frame + total_frames // 2]
    else:
        # Evenly distribute: first, middle points, last
        frame_positions = [
            clip.start_frame + i * (total_frames - 1) // (num_keyframes - 1)
            for i in range(num_keyframes)
        ]

    logger.debug(f"Extracting text from clip {clip.id} at frames: {frame_positions}")

    # Extract and OCR each keyframe
    for i, frame_num in enumerate(frame_positions):
        if cancel.is_set():
            return []
        if progress_callback:
            progress_callback(i + 1, len(frame_positions))
        if cancel.is_set():
            return []

        # Create temp file for frame
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            frame_path = Path(tmp.name)

        try:
            # Extract frame from video
            extract_frame(source.file_path, frame_num, frame_path, source.fps)
            if cancel.is_set():
                return []

            if not frame_path.exists() or frame_path.stat().st_size == 0:
                if raise_errors:
                    raise RuntimeError(f"Could not decode OCR frame {frame_num}")
                logger.warning(f"Failed to extract frame {frame_num} from {source.file_path}")
                continue

            # Run OCR
            text, confidence, ocr_source = extract_text_from_frame(
                frame_path,
                use_vlm_fallback=use_vlm_fallback,
                vlm_model=vlm_model,
                vlm_only=vlm_only,
                skip_detection=True,  # PaddleOCR handles detection internally
                cancel_event=cancel,
                raise_errors=raise_errors,
            )
            if cancel.is_set():
                return []

            if text:
                results.append(ExtractedText(
                    frame_number=frame_num,
                    text=text,
                    confidence=confidence,
                    source=ocr_source,
                ))

        except Exception as e:
            if raise_errors:
                raise
            logger.error(f"Error extracting text from frame {frame_num}: {e}")

        finally:
            # Clean up temp file
            try:
                if frame_path.exists():
                    frame_path.unlink()
            except Exception:
                pass

    if cancel.is_set():
        return []
    logger.info(f"Extracted {len(results)} text segments from clip {clip.id}")
    return results
