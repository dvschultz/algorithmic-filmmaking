"""Combined analysis replies and transcription queues share run ownership."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication

from core.project import Project
from core.settings import Settings
from core.operations.transcription import TranscriptionOutcome
from models.clip import Source, Clip
from ui.main_window import MainWindow
from ui.workers.clip_analysis import ClipAnalysisController
from ui.workers.transcription_worker import TranscriptionWorker
from ui.workers.gui_tool_reply import GuiToolReply
from ui.workers.gui_tool_mailbox import GuiToolMailbox


@pytest.mark.parametrize("surface", ["combined", "standalone"])
@pytest.mark.parametrize("mode", ["success", "cancel", "expired", "path"])
def test_pipeline_request_and_thread_lifetimes(tmp_path, mode, surface):
    app = QApplication.instance() or QApplication([])
    directory = tmp_path
    standalone = surface == "standalone"
    window = QObject()
    window.project = project = Project.new()
    window.settings = Settings()
    window.settings.transcription_backend = "faster-whisper"
    for i in range(2):
        source = Source(file_path=directory / f"{i}.mp4", fps=30)
        source.file_path.write_bytes(b"video")
        project.add_source(source)
        project.add_clips([Clip(source_id=source.id, start_frame=0, end_frame=30)])
    mailbox = GuiToolMailbox()
    window._chat_worker = SimpleNamespace(
        _stop_requested=False, is_gui_tool_pending=mailbox.is_pending, set_gui_tool_result=mailbox.submit
    )
    reply = GuiToolReply.capture(window, "analyze_all_live", mailbox.begin("analyze_all_live"))
    window._dispatch_gui_reply = reply
    window._pending_agent_tool_call_id = "unrelated"
    window._gui_state = Mock()
    window.analyze_tab = Mock()
    window.progress_bar = Mock()
    window.status_bar = Mock()
    window.collect_tab = Mock()
    window._update_chat_project_state = Mock()
    window._build_agent_analysis_result = lambda clips, ops, message, extra: dict(
        extra, clip_ids=[c.id for c in clips]
    )
    reports = []
    started = []
    entered = threading.Event()
    release = threading.Event()

    def run(self):
        started.append(tuple(t.clip_id for t in self.tasks))
        self.status.emit("Preparing transcription model")
        self.result = tuple(TranscriptionOutcome(t.clip_id, "succeeded", ()) for t in self.tasks)
        self.transcription_completed.emit()
        if len(started) == 1:
            entered.set()
            assert release.wait(10)

    controller = ClipAnalysisController(window, project.clips, ["transcribe"], standalone=standalone)
    if hasattr(controller, "status"):
        controller.status.connect(
            lambda owner, message: MainWindow._on_clip_analysis_status(window, owner, message)
        )
    controller.completed.connect(lambda owner, result: reports.append(result))
    if not standalone:
        controller.completed.connect(
            lambda owner, result: MainWindow._on_clip_analysis_finished(window, owner, result)
        )
    with patch.object(TranscriptionWorker, "run", run):
        controller.start()
        first = controller.workers["transcribe"]
        try:
            assert entered.wait(5)
            # Drain queued follow-up callbacks while the native thread is held.
            for _ in range(10):
                app.processEvents()
            assert len(started) == 1 and not reports
            window.status_bar.showMessage.assert_any_call("Preparing transcription model")
            assert all(c.transcript is None for c in project.clips)
            if mode == "cancel":
                controller.cancel()
            if mode == "expired":
                assert mailbox.wait(0) is None
            if mode == "path":
                project.path = directory / "other.json"
        finally:
            release.set()
            assert first.wait(5000)
        deadline = time.monotonic() + 5
        while not reports and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.002)
        assert len(reports) == 1 and not controller.workers
        window.analyze_tab.set_analyzing.assert_called_once_with(False)
        if mode == "success":
            assert len(started) == 2 and all(c.transcript == [] for c in project.clips)
            assert all(s.has_analysis for s in project.sources)
            result = mailbox.wait(0)
            assert result["tool_call_id"] == reply.token and result["name"] == reply.name
            assert result["result"]["success"] is True
            assert result["result"]["clip_ids"] == [c.id for c in project.clips]
            if not standalone:
                assert result["result"]["shot_type_summary"] == {}
            assert result["result"]["transcribed_count"] == 0
            assert result["result"]["clip_count"] == 2
        else:
            assert len(started) == 1 and all(c.transcript is None for c in project.clips)
            assert reports[0]["cancelled"]
            if mode == "expired":
                assert mailbox.wait(0) is None
        assert window._pending_agent_tool_call_id == "unrelated"
