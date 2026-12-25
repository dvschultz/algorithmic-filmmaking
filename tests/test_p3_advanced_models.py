"""Tests pinning P3 advanced model upgrades.

Covers:
- P3.1: Local cinematography analysis with configurable VLM
- P3.2: YOLOE-26 open-vocabulary detection
- P3.3: Groq cloud transcription backend
"""

import json
from unittest.mock import patch

from core.settings import Settings, _settings_to_json, _load_from_json


# --- P3.1: Local cinematography analysis ---

class TestLocalCinematography:
    """Verify local VLM tier for cinematography analysis."""

    def test_cinematography_tier_default_is_cloud(self):
        settings = Settings()
        assert settings.cinematography_tier == "cloud"

    def test_cinematography_local_model_default(self):
        settings = Settings()
        assert "Qwen2.5-VL-7B" in settings.cinematography_local_model

    def test_cinematography_tier_setting_roundtrip(self, tmp_path):
        s = Settings()
        s.cinematography_tier = "local"
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(_settings_to_json(s)))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.cinematography_tier == "local"

    def test_cinematography_local_model_setting_roundtrip(self, tmp_path):
        s = Settings()
        s.cinematography_local_model = "custom-vlm-model"
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(_settings_to_json(s)))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.cinematography_local_model == "custom-vlm-model"

    def test_cost_estimate_cinematography_has_local(self):
        from core.cost_estimates import TIME_PER_CLIP
        assert "local" in TIME_PER_CLIP["cinematography"]

    def test_cost_estimate_cinematography_local_time(self):
        from core.cost_estimates import TIME_PER_CLIP
        assert TIME_PER_CLIP["cinematography"]["local"] <= 5.0

    def test_tiered_operations_includes_cinematography(self):
        from core.cost_estimates import TIERED_OPERATIONS
        assert "cinematography" in TIERED_OPERATIONS
        assert "local" in TIERED_OPERATIONS["cinematography"]


# --- P3.2: YOLOE-26 open-vocabulary detection ---

class TestYOLOE26OpenVocab:
    """Verify YOLOE-26 open-vocabulary detection mode."""

    def test_yoloe_model_name(self):
        from core.analysis.detection import _YOLOE_MODEL_NAME
        assert _YOLOE_MODEL_NAME == "yoloe-26s.pt"

    def test_detection_mode_default_is_fixed(self):
        settings = Settings()
        assert settings.detection_mode == "fixed"

    def test_detection_custom_classes_default_empty(self):
        settings = Settings()
        assert settings.detection_custom_classes == []

    def test_detection_mode_setting_roundtrip(self, tmp_path):
        s = Settings()
        s.detection_mode = "open_vocab"
        s.detection_custom_classes = ["camera", "microphone", "tripod"]
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(_settings_to_json(s)))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.detection_mode == "open_vocab"
        assert loaded.detection_custom_classes == ["camera", "microphone", "tripod"]


# --- P3.3: Groq cloud transcription ---

class TestGroqCloudTranscription:
    """Verify Groq cloud transcription backend."""

    def test_groq_backend_in_resolve(self):
        """_resolve_backend should accept 'groq' as valid backend."""
        from core.transcription import _resolve_backend
        assert _resolve_backend("groq") == "groq"

    def test_transcription_cloud_model_default(self):
        settings = Settings()
        assert settings.transcription_cloud_model == "whisper-large-v3-turbo"

    def test_transcription_cloud_model_roundtrip(self, tmp_path):
        s = Settings()
        s.transcription_cloud_model = "whisper-large-v3"
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(_settings_to_json(s)))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.transcription_cloud_model == "whisper-large-v3"

    def test_cost_estimate_transcribe_has_cloud(self):
        from core.cost_estimates import TIME_PER_CLIP
        assert "cloud" in TIME_PER_CLIP["transcribe"]

    def test_cost_estimate_transcribe_cloud_cost(self):
        from core.cost_estimates import COST_PER_CLIP
        assert "cloud" in COST_PER_CLIP["transcribe"]
        assert COST_PER_CLIP["transcribe"]["cloud"] < 0.001  # Very cheap per clip

    def test_tiered_operations_includes_transcribe(self):
        from core.cost_estimates import TIERED_OPERATIONS
        assert "transcribe" in TIERED_OPERATIONS
        assert "cloud" in TIERED_OPERATIONS["transcribe"]

    def test_auto_backend_does_not_select_groq(self):
        """'auto' backend should not select groq (must be explicit)."""
        from core.transcription import _resolve_backend
        resolved = _resolve_backend("auto")
        assert resolved != "groq"

    def test_groq_transcription_uses_configured_key(self, tmp_path, monkeypatch):
        """Groq transcription should use the app-stored key, not only env setup."""
        from core.transcription import _transcribe_cloud_groq

        audio_path = tmp_path / "clip.wav"
        audio_path.write_bytes(b"fake wav data")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)

        class Response:
            segments = [
                {"start": 0.0, "end": 1.0, "text": "hello"}
            ]

        with patch("core.settings.get_groq_api_key", return_value="gsk-test"), \
             patch("litellm.transcription", return_value=Response()) as transcription:
            segments = _transcribe_cloud_groq(audio_path)

        assert segments[0].text == "hello"
        assert transcription.call_args.kwargs["model"] == "groq/whisper-large-v3-turbo"
