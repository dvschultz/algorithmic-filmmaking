"""Tests for StaccatoDialog generation wiring."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.analysis.audio import AudioAnalysis
from models.clip import Clip, Source

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _DummySignal:
    def connect(self, *args, **kwargs):
        return None


def _make_clip_and_source():
    source = Source(
        id="src-1",
        file_path=Path("/test/video.mp4"),
        duration_seconds=60.0,
        fps=24.0,
        width=1920,
        height=1080,
    )
    clip = Clip(
        id="clip-1",
        source_id=source.id,
        start_frame=0,
        end_frame=48,
        description="clip",
    )
    clip.embedding = [1.0, 0.0]
    return clip, source


def test_generate_uses_preview_filtered_markers(qapp, monkeypatch):
    from ui.dialogs.staccato_dialog import StaccatoDialog

    clip, source = _make_clip_and_source()
    dialog = StaccatoDialog(clips=[(clip, source)])
    dialog._audio_analysis = AudioAnalysis(
        beat_times=[0.5, 1.0, 1.5],
        onset_times=[0.5, 1.0, 1.5],
        onset_strengths=[0.95, 0.4, 0.92],
        duration_seconds=2.0,
    )
    dialog._audio_samples = np.zeros(32, dtype=np.float32)
    dialog._strategy_combo.setCurrentText("Onsets")
    dialog._sensitivity_slider.setValue(1)  # threshold 0.9 -> keep 0.5 and 1.5

    captured = {}

    class FakeWorker:
        def __init__(self, clips, audio_analysis, strategy, cut_times=None, parent=None, *, project=None, music_path=None):
            captured["clips"] = clips
            captured["audio_analysis"] = audio_analysis
            captured["strategy"] = strategy
            captured["cut_times"] = cut_times
            captured["project"] = project
            self.progress_update = _DummySignal()
            self.progress_message = _DummySignal()
            self.finished_sequence = _DummySignal()
            self.error = _DummySignal()

        def start(self):
            captured["started"] = True

    monkeypatch.setattr("ui.dialogs.staccato_dialog.StaccatoGenerateWorker", FakeWorker)

    dialog._on_generate()

    assert captured["strategy"] == "onsets"
    assert captured["cut_times"] == [0.5, 1.5]
    assert captured["started"] is True
    assert captured["project"] is dialog._project


def test_audio_analysis_worker_receives_onset_profile_config(qapp, monkeypatch):
    from ui.dialogs.staccato_dialog import StaccatoDialog

    clip, source = _make_clip_and_source()
    dialog = StaccatoDialog(clips=[(clip, source)])
    dialog._music_path = Path("/test/drums.wav")
    dialog._advanced_toggle.setChecked(True)
    dialog._onset_profile_combo.setCurrentIndex(
        dialog._onset_profile_combo.findData("drums")
    )
    dialog._sensitivity_slider.setValue(7)
    dialog._min_gap_combo.setCurrentIndex(1)  # 60 ms
    dialog._timing_combo.setCurrentIndex(1)  # Transient Start
    dialog._resolution_combo.setCurrentIndex(1)  # High Precision

    captured = {}

    class FakeAnalyzeWorker:
        def __init__(
            self,
            music_path,
            stem_name=None,
            stems_cache_dir=None,
            onset_config=None,
            parent=None,
        ):
            captured["music_path"] = music_path
            captured["stem_name"] = stem_name
            captured["onset_config"] = onset_config
            self.audio_ready = _DummySignal()
            self.error = _DummySignal()
            self.progress_message = _DummySignal()

        def isRunning(self):
            return False

        def start(self):
            captured["started"] = True

    monkeypatch.setattr("ui.dialogs.staccato_dialog.StaccatoAnalyzeWorker", FakeAnalyzeWorker)

    dialog._analyze_audio()

    config = captured["onset_config"]
    assert captured["started"] is True
    assert config.profile == "drums"
    assert config.hop_length == 256
    assert config.wait_seconds == 0.06
    assert config.backtrack is True
    assert config.superflux is True
    assert config.delta < 0.04


def test_default_onset_config_does_not_use_hidden_advanced_controls(qapp):
    from ui.dialogs.staccato_dialog import StaccatoDialog

    clip, source = _make_clip_and_source()
    dialog = StaccatoDialog(clips=[(clip, source)])

    config = dialog._build_onset_config()

    assert dialog._advanced_toggle.isChecked() is False
    assert config.profile == "balanced"
    assert config.hop_length == 512
    assert config.backtrack is False
    assert config.superflux is False


def test_declining_stem_dependency_prompt_keeps_balanced_profile(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from ui.dialogs.staccato_dialog import StaccatoDialog

    clip, source = _make_clip_and_source()
    dialog = StaccatoDialog(clips=[(clip, source)])

    monkeypatch.setattr(
        "core.feature_registry.check_feature_ready",
        lambda feature, **_kwargs: (False, ["demucs"]),
    )
    monkeypatch.setattr(
        "ui.dialogs.staccato_dialog.QMessageBox.question",
        lambda *args, **kwargs: QMessageBox.No,
    )

    dialog._on_stem_toggled(True)

    assert dialog._stem_checkbox.isChecked() is False
    assert dialog._stem_combo.isVisible() is False
    assert dialog._onset_profile_combo.currentData() == "balanced"


def test_onset_control_changes_are_reanalyzed_when_switching_back_to_onsets(qapp):
    from ui.dialogs.staccato_dialog import StaccatoDialog

    clip, source = _make_clip_and_source()
    dialog = StaccatoDialog(clips=[(clip, source)])
    dialog._music_path = Path("/test/drums.wav")
    dialog._audio_analysis = AudioAnalysis(
        beat_times=[0.5, 1.0],
        onset_times=[0.25, 0.75],
        onset_strengths=[1.0, 0.8],
        duration_seconds=1.0,
    )
    dialog._audio_samples = np.zeros(16, dtype=np.float32)

    starts = []
    dialog._detection_change_timer = SimpleNamespace(
        start=lambda: starts.append(True),
        stop=lambda: None,
    )

    dialog._strategy_combo.setCurrentText("Beats")
    dialog._on_detection_controls_changed()

    assert dialog._onset_analysis_dirty is True
    assert starts == []

    dialog._strategy_combo.setCurrentText("Onsets")

    assert starts == [True]


def test_drums_profile_auto_switch_does_not_schedule_duplicate_reanalysis(
    qapp, monkeypatch
):
    from ui.dialogs.staccato_dialog import StaccatoDialog

    clip, source = _make_clip_and_source()
    dialog = StaccatoDialog(clips=[(clip, source)])
    dialog._music_path = Path("/test/drums.wav")
    dialog._stem_checkbox.blockSignals(True)
    dialog._stem_checkbox.setChecked(True)
    dialog._stem_checkbox.blockSignals(False)
    dialog._stem_combo.setCurrentText("Drums")

    starts = []
    analyzes = []
    dialog._detection_change_timer = SimpleNamespace(
        start=lambda: starts.append(True),
        stop=lambda: None,
    )
    monkeypatch.setattr(dialog, "_analyze_audio", lambda: analyzes.append(True))

    dialog._on_stem_changed("Drums")

    assert dialog._onset_profile_combo.currentData() == "drums"
    assert starts == []
    assert analyzes == [True]


def test_generate_worker_runs_the_registry_and_keeps_the_recipe(qapp, monkeypatch):
    """The real worker projects a registry run back to the dialog shape and stores the recipe."""
    from core.analysis.audio import AudioAnalysis
    from models.clip import Clip, Source
    from ui.dialogs.staccato_dialog import StaccatoGenerateWorker

    source = Source(id="s", file_path=Path("/tmp/v.mp4"), fps=24.0, duration_seconds=10)
    clips = [
        (Clip(id=f"c{i}", source_id="s", start_frame=i * 24, end_frame=(i + 1) * 24, embedding=[1.0 if j == i else 0.0 for j in range(4)]), source)
        for i in range(3)
    ]
    analysis = AudioAnalysis(
        tempo_bpm=120.0, beat_times=[0.0, 1.0, 2.0], onset_times=[0.0, 1.0, 2.0],
        onset_strengths=[1.0, 0.5, 0.2], downbeat_times=[0.0], duration_seconds=3.0,
    )
    worker = StaccatoGenerateWorker(clips, analysis, "beats", parent=None, project=None, music_path=Path("/tmp/song.wav"))
    monkeypatch.setattr(worker, "_auto_compute_embeddings", lambda: None)
    delivered = []
    worker.finished_sequence.connect(delivered.append)
    worker.run()
    assert delivered, "worker did not emit a sequence"
    result = delivered[0]
    assert worker.recipe is not None and worker.recipe.algorithm == "staccato"
    assert Path(worker.recipe.parameters["music_path"]) == Path("/tmp/song.wav")
    assert [c.id for c, _, _ in result] == [s["clip_id"] for s in worker.recipe.provider_outputs["slots"]]
    assert result.debug.total_slots == len(result)
