"""Tests for the clip count estimation heuristic in the intention import dialog."""

from types import SimpleNamespace

from ui.dialogs.intention_import_dialog import IntentionImportDialog


def test_clip_count_combines_probed_duration_and_defaults():
    dialog = SimpleNamespace(
        _local_paths=["known.mp4", "pending.mp4"],
        _durations={"known.mp4": 60},
        _urls=["https://example.org/video"],
    )
    assert IntentionImportDialog._estimate_clip_count(dialog) == 12 + 60 + 60


def test_clip_count_heuristic_short_video():
    dialog = SimpleNamespace(_local_paths=["clip.mp4"], _durations={"clip.mp4": 1}, _urls=[])
    assert IntentionImportDialog._estimate_clip_count(dialog) == 1
