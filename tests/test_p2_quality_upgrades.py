"""Tests pinning P2 quality upgrades.

Covers:
- P2.0: Embedding architecture migration (dimension-aware validation)
- P2.1: DINOv2 for visual similarity embeddings
- P2.2: Qwen3-VL 4B for local VLM descriptions
- P2.3: PaddleOCR PP-OCRv5 for text extraction
"""

import json

from core.settings import Settings, _settings_to_json, _load_from_json


# --- P2.0: Embedding architecture migration ---

class TestEmbeddingArchitecture:
    """Verify embedding dimension-aware validation and model tagging."""

    def test_embedding_model_roundtrip(self):
        from models.clip import Clip
        c = Clip(
            id="test",
            source_id="s1",
            start_frame=0,
            end_frame=100,
            embedding_model="dinov2-vit-b-14",
        )
        data = c.to_dict()
        assert data["embedding_model"] == "dinov2-vit-b-14"

        restored = Clip.from_dict(data)
        assert restored.embedding_model == "dinov2-vit-b-14"

    def test_invalid_dim_embedding_discarded_on_load(self):
        """Embeddings with invalid dimensions should be discarded on from_dict."""
        from models.clip import Clip
        data = {
            "id": "test",
            "source_id": "s1",
            "start_frame": 0,
            "end_frame": 100,
            "embedding": [0.0] * 256,
        }
        c = Clip.from_dict(data)
        assert c.embedding is None

# --- P2.1: DINOv2 for visual similarity embeddings ---

class TestDINOv2Embeddings:
    """Verify DINOv2 replaces CLIP for embeddings."""

    def test_embedding_model_tag_set_in_remix(self, tmp_path, monkeypatch):
        """Both sequencing prerequisites preserve the computed model identity."""
        from tests.remix_compat import generate_sequence
        from tests.test_description_operations import project_with_thumbnails

        project = project_with_thumbnails(tmp_path, 1)
        source = project.sources[0]
        source.file_path.write_bytes(b"video")
        clips = [(project.clips[0], source)]
        monkeypatch.setattr("core.feature_registry.check_feature", lambda _: (True, []))
        monkeypatch.setattr(
            "core.analysis.embeddings.extract_clip_embeddings_batch",
            lambda paths: [[0.1] * 768 for _ in paths],
        )
        monkeypatch.setattr(
            "core.analysis.embeddings.extract_boundary_embeddings",
            lambda **kwargs: ([0.1] * 768, [0.2] * 768),
        )
        monkeypatch.setattr("core.analysis.embeddings.unload_model", lambda: None)
        for algorithm in ("similarity_chain", "match_cut"):
            result = generate_sequence(algorithm, clips, 1)
            assert result[0][0].embedding_model == "dinov2-vit-b-14"
        assert project.clips[0].embedding_model is None


# --- P2.2: Qwen3-VL 4B for local VLM descriptions ---

class TestQwen3VLDescriptions:
    """Verify Qwen3-VL replaces Moondream for local descriptions."""

    def test_local_vlm_name(self):
        from core.analysis.description import _LOCAL_VLM_NAME
        assert _LOCAL_VLM_NAME == "mlx-community/Qwen3-VL-4B-Instruct-4bit"

    def test_moondream_fallback_preserved(self):
        from core.analysis.description import _LOCAL_VLM_FALLBACK
        assert "moondream" in _LOCAL_VLM_FALLBACK.lower()

    def test_describe_frame_cpu_backward_compat(self):
        """describe_frame_cpu should still exist as an alias."""
        from core.analysis.description import describe_frame_cpu
        assert callable(describe_frame_cpu)

    def test_description_tier_default_is_local(self):
        settings = Settings()
        assert settings.description_model_tier == "local"

    def test_description_model_local_default(self):
        settings = Settings()
        assert settings.description_model_local == "mlx-community/Qwen3-VL-4B-Instruct-4bit"

    def test_tier_migration_cpu_to_local(self, tmp_path):
        """Legacy 'cpu' tier should be migrated to 'local' on load."""
        config = {
            "description": {
                "model_tier": "cpu",
                "model_cpu": "vikhyatk/moondream2",
            }
        }
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.description_model_tier == "local"

    def test_tier_migration_gpu_to_local(self, tmp_path):
        """Legacy 'gpu' tier should be migrated to 'local' on load."""
        config = {
            "description": {
                "model_tier": "gpu",
            }
        }
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.description_model_tier == "local"

    def test_describe_time_estimate_updated(self):
        """Local describe time should reflect Qwen3-VL speeds."""
        from core.cost_estimates import TIME_PER_CLIP
        time_local = TIME_PER_CLIP["describe"]["local"]
        assert time_local <= 2.0, (
            f"Describe time should be <=2.0s (Qwen3-VL), got {time_local}"
        )

    def test_video_capable_model_includes_qwen(self):
        from core.analysis.description import is_video_capable_model
        assert is_video_capable_model("qwen3-vl-4b")

    def test_model_local_setting_roundtrip(self, tmp_path):
        s = Settings()
        s.description_model_local = "custom-local-model"
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(_settings_to_json(s)))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.description_model_local == "custom-local-model"


# --- P2.3: PaddleOCR PP-OCRv5 for text extraction ---

class TestPaddleOCR:
    """Verify PaddleOCR replaces Tesseract for text extraction."""

    def test_tesseract_alias_exists(self):
        """is_tesseract_available should still exist as a legacy alias."""
        from core.analysis.ocr import is_tesseract_available
        assert callable(is_tesseract_available)

    def test_settings_method_default(self):
        settings = Settings()
        assert settings.text_extraction_method == "hybrid"

    def test_settings_method_migration_tesseract_to_paddleocr(self, tmp_path):
        """Legacy 'tesseract' method should be migrated to 'paddleocr'."""
        config = {
            "text_extraction": {
                "method": "tesseract",
            }
        }
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.text_extraction_method == "paddleocr"

    def test_settings_method_hybrid_preserved(self, tmp_path):
        """'hybrid' method should not be migrated."""
        config = {
            "text_extraction": {
                "method": "hybrid",
            }
        }
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        loaded = Settings()
        _load_from_json(config_path, loaded)
        assert loaded.text_extraction_method == "hybrid"

    def test_cost_estimate_extract_text_has_local(self):
        from core.cost_estimates import TIME_PER_CLIP
        assert "local" in TIME_PER_CLIP["extract_text"]
