from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from PySide6.QtCore import (
    QEventLoop,
    QItemSelectionModel,
    QPoint,
    QSettings,
    Qt,
    QTimer,
)
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import (
    QApplication,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QToolButton,
)

from logqbit import catalog as catalog_module
from logqbit.catalog import (
    LOGFOLDER_SID_COLUMN,
    LogCatalog,
    LogRecord,
    MergeRecordsError,
    MergeRecordsResult,
)
from logqbit.gui.browser.window.navigation import COL_ID, COL_ROWS
from logqbit.gui.browser.window import merge as merge_module
from logqbit.gui.browser.window.merge import MergeDialog
from logqbit.gui.browser.detail.view import RecordDetailWindow
from logqbit.gui.browser.window.view import LogBrowserWindow
from logqbit.gui.browser.window.records import _validated_log_id
from logqbit.logfolder import LogFolder
from logqbit.metadata import LogMetadata


def _create_application() -> QApplication:
    app = QApplication.instance()
    assert app is not None
    return app


def scan_catalog(directory: Path) -> list[LogRecord]:
    return LogCatalog(directory).refresh()


class TestBrowserWindow:
    def test_window_title_includes_parent_directory(
        self,
        sample_logfolder: Path,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        try:
            assert window.windowTitle() == (
                f"{sample_logfolder.parent.name} / {sample_logfolder.name}"
                " - LogQbit Browser"
            )
        finally:
            window.close()

    def test_log_list_resizes_id_column_after_initial_load(
        self,
        tmp_path: Path,
    ) -> None:
        app = _create_application()
        record_path = tmp_path / "1000"
        record_path.mkdir()
        LogMetadata(record_path / "metadata.json", title="four-digit ID", create=True)

        window = LogBrowserWindow(tmp_path)
        window.show()
        try:
            QTest.qWait(100)
            app.processEvents()

            header = window.navigation.log_table.horizontalHeader()
            assert header.resizeContentsPrecision() == -1
            assert header.sectionResizeMode(COL_ID) == QHeaderView.Interactive
            assert window.navigation.log_table.columnWidth(COL_ID) >= (
                window.navigation.log_table.fontMetrics().horizontalAdvance("1000")
            )
        finally:
            window.close()

    def test_make_note_creates_metadata_only_and_selects_it(
        self,
        sample_logfolder: Path,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        try:
            assert window._actions.create_note("0.5", "Remember this")

            note_path = sample_logfolder / "0.5"
            assert sorted(path.name for path in note_path.iterdir()) == [
                "metadata.json"
            ]
            assert LogMetadata(note_path / "metadata.json", create=False).title == (
                "Remember this"
            )
            assert window.navigation._selected_record is not None
            assert window.navigation._selected_record.path == note_path
        finally:
            window.close()

    def test_make_note_does_not_replace_existing_directory(
        self,
        sample_logfolder: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        existing_path = sample_logfolder / "reserved"
        existing_path.mkdir()
        marker = existing_path / "keep.txt"
        marker.write_text("keep", encoding="utf-8")
        warnings: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            lambda _parent, _title, message: warnings.append(message),
        )
        window = LogBrowserWindow(sample_logfolder)
        try:
            assert not window._actions.create_note("reserved", "note")
            assert marker.read_text(encoding="utf-8") == "keep"
            assert warnings
        finally:
            window.close()

    def test_change_id_preserves_selection_and_updates_detail_window(
        self,
        sample_logfolder: Path,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        record = window.navigation._selected_record
        assert record is not None
        detail_window = RecordDetailWindow(record)
        window._detail_windows.append(detail_window)
        try:
            old_path = record.path
            new_path = old_path.parent / "0.5"

            assert window._actions.rename_record_id(record, "0.5")

            assert not old_path.exists()
            assert new_path.is_dir()
            assert window.navigation._selected_record is not None
            assert window.navigation._selected_record.path == new_path
            assert detail_window.detail_view.current_record is not None
            assert detail_window.detail_view.current_record.path == new_path
        finally:
            detail_window.close()
            window.close()

    @pytest.mark.parametrize("value", ["", ".", "..", "a/b", "a\\b", "CON"])
    def test_log_id_validation_rejects_unsafe_directory_names(self, value: str) -> None:
        with pytest.raises(ValueError):
            _validated_log_id(value)

    def test_browser_window_detail_shortcuts(self, sample_logfolder: Path) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_logfolder)
        window.show()
        app.processEvents()
        try:
            assert window.detail_view.current_record is not None

            window.detail_view.const_tab.yaml_view.setFocus()
            QTest.keyClick(window.detail_view.const_tab.yaml_view, Qt.Key_Right)
            app.processEvents()
            assert window.detail_view.current_tab_index() == 1

            window.detail_view.data_view_manager.data_table.setFocus()
            QTest.keyClick(window.detail_view.data_view_manager.data_table, Qt.Key_Left)
            app.processEvents()
            assert window.detail_view.current_tab_index() == 0
        finally:
            window.close()

    def test_directory_switch_reuses_cached_catalog(
        self,
        sample_logfolder: Path,
        tmp_path: Path,
    ) -> None:
        other_directory = tmp_path / "other"
        with LogFolder.new(other_directory, title="other") as log:
            log.add_row(x=1)

        window = LogBrowserWindow(sample_logfolder)
        try:
            window.navigation.set_directory(other_directory)

            assert window.navigation.table_model.rowCount() == 1
            assert other_directory in window.navigation._catalog_cache
            assert (
                window.navigation.table_model.get_record(0).path.parent
                == other_directory
            )

            cached_catalog = window.navigation._catalog
            window.navigation.set_directory(sample_logfolder)
            window.navigation.set_directory(other_directory)

            assert window.navigation._catalog is cached_catalog
        finally:
            window.close()

    def test_log_selection_debounces_detail_load(
        self,
        sample_records: list[LogRecord],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_records[0].path.parent)
        loaded_records: list[LogRecord] = []
        window.navigation.display_record.connect(loaded_records.append)
        try:
            selection_model = window.navigation.log_table.selectionModel()
            for row in (1, 2):
                selection_model.select(
                    window.navigation.table_proxy.index(row, 0),
                    QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
                )
            app.processEvents()

            assert loaded_records == []

            timeout_spy = QSignalSpy(window.navigation._detail_load_timer.timeout)
            assert timeout_spy.wait(1000)

            assert [record.path for record in loaded_records] == [
                sample_records[2].path
            ]
        finally:
            window.close()

    def test_pinned_record_button_selects_and_loads_record(
        self,
        sample_records: list[LogRecord],
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_records[0].path.parent)
        target = sample_records[1]
        window.show()
        try:
            assert not window.navigation.pin_bar.isVisible()
            window.navigation.pin_record(target)
            app.processEvents()

            assert window.navigation._pinned_record_names == [target.path.name]
            assert window.navigation.pin_bar.isVisible()
            buttons = window.navigation._pin_button_container.findChildren(QToolButton)
            pin_button = next(button for button in buttons if button.text() == "#1")
            assert (
                window.navigation.pin_bar.height() == window.fontMetrics().height() + 4
            )
            assert pin_button.isVisible()
            assert pin_button.width() > 0
            pin_button.click()

            assert window.navigation._selected_record is not None
            assert window.navigation._selected_record.path == target.path
            assert window.detail_view.current_record is not None
            assert window.detail_view.current_record.path == target.path

            window._actions.shortcut_pin_record()
            assert window.navigation._pinned_record_names == []
            assert not window.navigation.pin_bar.isVisible()
        finally:
            window.close()

    def test_browser_f5_runs_manual_refresh(
        self,
        sample_logfolder: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        calls: list[tuple[str, bool | None]] = []
        monkeypatch.setattr(
            window.navigation,
            "refresh_logs",
            lambda: calls.append(("logs", None)),
        )
        monkeypatch.setattr(
            window.detail_view,
            "refresh_current_record",
            lambda *, force=False: calls.append(("detail", force)),
        )
        refresh_action = next(
            action
            for action in window._shortcuts
            if action.shortcut() == QKeySequence(Qt.Key_F5)
        )

        refresh_action.trigger()

        assert calls == [("logs", None), ("detail", True)]
        window.close()

    def test_header_menu_owns_list_filters_and_record_shortcuts(
        self,
        sample_records: list[LogRecord],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = LogBrowserWindow(sample_records[0].path.parent)
        refreshed: list[None] = []
        changed_ids: list[LogRecord] = []
        made_notes: list[None] = []
        monkeypatch.setattr(
            window.navigation, "refresh_logs", lambda: refreshed.append(None)
        )
        monkeypatch.setattr(
            window._actions,
            "change_record_id",
            lambda record: changed_ids.append(record),
        )
        monkeypatch.setattr(
            window._actions,
            "make_note",
            lambda: made_notes.append(None),
        )
        window.navigation.log_table.selectRow(0)

        menu = window.navigation.create_header_context_menu()
        actions = {action.text(): action for action in menu.actions()}
        assert "About" in actions
        about_requests: list[None] = []
        window.navigation.about_requested.disconnect()
        window.navigation.about_requested.connect(lambda: about_requests.append(None))
        actions["Show Trashed Items"].trigger()
        actions["Show Starred Items Only"].trigger()
        actions["About"].trigger()
        change_id_shortcut = next(
            action
            for action in window._shortcuts
            if action.shortcut() == QKeySequence(Qt.Key_F3)
        )
        make_note_shortcut = next(
            action
            for action in window._shortcuts
            if action.shortcut() == QKeySequence(QKeySequence.New)
        )

        change_id_shortcut.trigger()
        make_note_shortcut.trigger()

        assert window.navigation._show_trash is False
        assert window.navigation._show_starred_only is True
        assert refreshed == [None, None]
        assert about_requests == [None]
        assert [record.path for record in changed_ids] == [sample_records[0].path]
        assert made_notes == [None]
        window.close()

    def test_directory_menu_can_clear_missing_recent_folders(
        self,
        sample_logfolder: Path,
        tmp_path: Path,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        window.settings_manager._settings = QSettings(
            str(tmp_path / "browser-settings.ini"),
            QSettings.IniFormat,
        )
        window.settings_manager.save_recent_directories(
            [sample_logfolder, tmp_path / "other", tmp_path / "missing"]
        )
        (tmp_path / "other").mkdir()
        window._rebuild_directory_menu()

        clear_action = next(
            action
            for action in window._directory_menu.actions()
            if action.text() == "🧹Cleanup"
        )
        assert clear_action.isEnabled()

        clear_action.trigger()

        assert window.settings_manager.load_recent_directories() == [
            sample_logfolder,
            tmp_path / "other",
        ]
        window.close()

    def test_directory_menu_lists_and_switches_to_siblings(
        self, tmp_path: Path
    ) -> None:
        current = tmp_path / "current"
        current.mkdir()
        for index in range(12):
            (tmp_path / f"folder-{index:02}").mkdir()
        (tmp_path / ".hidden").mkdir()
        (tmp_path / "a-file").touch()
        window = LogBrowserWindow(current)
        try:
            window.settings_manager.save_recent_directories([current])
            window._rebuild_directory_menu()
            actions = window._directory_menu.actions()
            section = next(
                i
                for i, action in enumerate(actions)
                if action.text() == "Sibling Folders"
            )
            open_other = next(
                i
                for i, action in enumerate(actions)
                if action.text() == "📂Open other folder..."
            )
            assert [action.text() for action in actions[section + 1 : open_other]] == [
                f"./folder-{index:02}" for index in range(10)
            ]
            actions[section + 1].trigger()
            assert window.navigation.base_dir == tmp_path / "folder-00"
        finally:
            window.close()

    def test_directory_menu_refreshes_siblings_when_opened(
        self, tmp_path: Path
    ) -> None:
        current = tmp_path / "current"
        current.mkdir()
        window = LogBrowserWindow(current)
        try:
            (tmp_path / "new-folder").mkdir()
            window._directory_menu.aboutToShow.emit()
            assert "./new-folder" in [
                action.text() for action in window._directory_menu.actions()
            ]
        finally:
            window.close()

    def test_open_other_folder_starts_from_current_parent(
        self, sample_logfolder: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        try:
            requested_paths: list[str] = []
            monkeypatch.setattr(
                "logqbit.gui.browser.window.view.QFileDialog.getExistingDirectory",
                lambda _parent, _title, path: requested_paths.append(path) or "",
            )

            window._open_directory_dialog()

            assert requested_paths == [str(sample_logfolder.parent)]
        finally:
            window.close()

    def test_top_bar_only_offers_custom_about_menu(
        self, sample_logfolder: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        from logqbit.gui.browser.startup import _browser_window_icon

        window.setWindowIcon(_browser_window_icon())
        shown: list[QMessageBox] = []
        monkeypatch.setattr(
            QMessageBox,
            "exec",
            lambda dialog: shown.append(dialog),
        )
        try:
            assert window.directory_label.contextMenuPolicy() == Qt.CustomContextMenu
            assert window.directory_label.wordWrap()
            assert (
                window.directory_label.sizePolicy().horizontalPolicy()
                == QSizePolicy.Expanding
            )
            assert window.directory_label.alignment() == (
                Qt.AlignLeft | Qt.AlignVCenter
            )

            window.show_about_dialog()

            assert shown and shown[0].parent() is window
            message_label = shown[0].findChild(QLabel, "qt_msgbox_label")
            assert message_label is not None
            message_label.ensurePolished()
            assert not message_label.font().bold()
            assert "<b>LogQbit</b>" in shown[0].text()
            assert not shown[0].iconPixmap().isNull()
            # QMessageBox suppresses the configured window title on macOS.
            assert "https://github.com/Qiujv/logqbit" in shown[0].text()
            assert "https://qiujv.github.io/logqbit/" in shown[0].text()
            assert shown[0].textInteractionFlags() & Qt.TextSelectableByMouse
            assert shown[0].textInteractionFlags() & Qt.TextSelectableByKeyboard
        finally:
            window.close()

    def test_directory_context_menu_copies_full_path(
        self, sample_logfolder: Path
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_logfolder)

        action_names = []

        def trigger_first_action():
            menu = app.activePopupWidget()
            action = menu.actions()[0]
            action_names.append(action.text())
            action.trigger()
            menu.close()

        try:
            app.clipboard().clear()
            QTimer.singleShot(0, trigger_first_action)
            window._show_top_bar_context_menu(QPoint())
            assert action_names == ["Copy Directory"]
            assert app.clipboard().text() == sample_logfolder.as_posix()
        finally:
            window.close()

    def test_browser_can_show_starred_records_only(
        self,
        sample_records: list[LogRecord],
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_records[0].path.parent)
        app.processEvents()
        try:
            assert window.navigation.table_model.rowCount() == 3

            window.navigation.toggle_show_starred_only()

            assert window.navigation.table_model.rowCount() == 1
            record = window.navigation.table_model.get_record(0)
            assert record is not None
            assert record.star > 0

            window.navigation.toggle_show_starred_only()
            assert window.navigation.table_model.rowCount() == 3
        finally:
            window.close()

    def test_append_opens_persistent_dialog_for_sole_sid_record(
        self,
        sample_records: list[LogRecord],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = LogBrowserWindow(sample_records[0].path.parent)
        shown: list[tuple[list[LogRecord], LogRecord | None]] = []
        monkeypatch.setattr(
            window._actions,
            "_show_merge_dialog",
            lambda records, target=None: shown.append((records, target)),
        )
        try:
            aggregate = sample_records[0]
            dataframe = aggregate.read_dataframe()
            assert dataframe is not None
            dataframe[LOGFOLDER_SID_COLUMN] = "aggregate"
            dataframe.to_feather(aggregate.data_path)
            aggregate.refresh()
            window._actions.append_into_existing_record([sample_records[1], aggregate])

            assert len(shown) == 1
            assert [record.path for record in shown[0][0]] == [
                sample_records[1].path,
                aggregate.path,
            ]
            assert shown[0][1] is aggregate
        finally:
            window.close()

    def test_merge_dialog_summary_lists_folders_and_write_button_up_front(
        self,
        sample_records: list[LogRecord],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = LogBrowserWindow(sample_records[0].path.parent)
        prepared = SimpleNamespace(
            is_noop=False,
            target=sample_records[0],
            row_count=2,
            appended_records=1,
            skipped_records=0,
            staging_path=None,
            discard=lambda: None,
        )
        monkeypatch.setattr(
            merge_module.PreparedMerge,
            "for_append",
            classmethod(lambda _cls, _records: prepared),
        )
        analysis_loop = QEventLoop()
        dialog = MergeDialog(
            window,
            sample_records[:2],
            sample_records[0].path.parent,
            target=sample_records[0],
        )
        dialog.analysis_finished.connect(lambda _succeeded: analysis_loop.quit())
        QTimer.singleShot(3000, analysis_loop.quit)
        try:
            assert dialog._summary_label.text() == (
                "Appending 1 folder into #0:\n#0: a, b, 1 rows\n#1: x, y, 1 rows"
            )
            assert dialog._write_button.text() == "Write File"
            assert not dialog._write_button.isEnabled()

            analysis_loop.exec()

            assert dialog._write_button.isEnabled()
            assert dialog._write_button.isDefault()
        finally:
            dialog.close()
            window.close()

    def test_merge_dialog_prepares_and_writes_in_one_window(
        self,
        sample_logfolder: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        refreshes: list[bool] = []
        monkeypatch.setattr(
            window.navigation, "refresh_logs", lambda: refreshes.append(True)
        )

        prepared = SimpleNamespace(
            is_noop=False,
            target=None,
            row_count=12,
            appended_records=2,
            skipped_records=0,
            staging_path=None,
            discard=lambda: None,
        )
        published: list[object] = []
        records = scan_catalog(sample_logfolder)

        def prepare(selected, destination, **kwargs):
            assert selected == records
            assert destination == sample_logfolder
            assert kwargs == {"folder_id": None, "title": records[0].title}
            return prepared

        def publish():
            published.append(prepared)
            return MergeRecordsResult(
                path=sample_logfolder / "3",
                row_count=12,
                appended_records=2,
                skipped_records=0,
                created=True,
            )

        prepared.publish = publish
        monkeypatch.setattr(
            merge_module.PreparedMerge,
            "for_new_folder",
            classmethod(
                lambda _cls, selected, destination, **kwargs: prepare(
                    selected,
                    destination,
                    **kwargs,
                )
            ),
        )

        analysis_loop = QEventLoop()
        analyzed: list[bool] = []
        completed: list[bool] = []
        dialog = MergeDialog(
            window,
            records,
            sample_logfolder,
        )
        dialog.files_written.connect(window.navigation.refresh_logs)
        dialog.analysis_finished.connect(
            lambda succeeded: (analyzed.append(succeeded), analysis_loop.quit())
        )
        dialog.merge_finished.connect(completed.append)
        QTimer.singleShot(3000, analysis_loop.quit)
        try:
            assert "#0: x, y, z, 3 rows" in dialog._summary_label.text()
            assert dialog._write_button.text() == "Write File"
            assert not dialog._write_button.isEnabled()

            analysis_loop.exec()

            assert analyzed == [True]
            assert published == []
            assert dialog._write_button.isEnabled()
            assert dialog._write_button.isDefault()
            assert dialog._status_label.text() == "Ready to merge."

            dialog._write_button.click()

            assert completed == [True]
            assert published == [prepared]
            assert refreshes == [True]
            assert dialog._status_label.text() == "Merge complete."
            assert dialog._detail_label.text() == (
                f"12 rows written to:\n{sample_logfolder / '3'}"
            )
            assert dialog._write_button.isHidden()
            assert dialog._cancel_button.text() == "Close"
            assert dialog._cancel_button.isEnabled()
        finally:
            dialog.close()
            window.close()

    def test_merge_dialog_passes_custom_new_folder_id_and_title(
        self,
        sample_logfolder: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        records = scan_catalog(sample_logfolder)
        prepared = SimpleNamespace(
            is_noop=False,
            target=None,
            row_count=12,
            appended_records=2,
            skipped_records=0,
            staging_path=None,
            discard=lambda: None,
        )
        received: list[tuple[str | None, str | None]] = []

        def prepare(_selected, _destination, *, folder_id, title):
            received.append((folder_id, title))
            return prepared

        monkeypatch.setattr(
            merge_module.PreparedMerge,
            "for_new_folder",
            classmethod(
                lambda _cls, selected, destination, **kwargs: prepare(
                    selected,
                    destination,
                    **kwargs,
                )
            ),
        )
        dialog = MergeDialog(window, records, sample_logfolder)
        try:
            assert dialog._new_folder_id_edit.text() == ""
            assert dialog._new_folder_title_edit.text() == records[0].title

            dialog._new_folder_id_edit.setText("combined-run")
            dialog._new_folder_title_edit.setText("Combined run")
            dialog._analysis_timer.stop()
            dialog._start_analysis()

            assert received == [("combined-run", "Combined run")]
            assert dialog._write_button.isEnabled()
        finally:
            dialog.close()
            window.close()

    def test_merge_dialog_keeps_validation_failure_in_same_window(
        self,
        sample_logfolder: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        records = scan_catalog(sample_logfolder)
        target = records[0]

        def prepare_append(selected):
            assert selected == records
            raise MergeRecordsError(
                "The selected records need at least two common data columns."
            )

        prepared = SimpleNamespace(
            is_noop=False,
            target=None,
            row_count=3,
            appended_records=1,
            skipped_records=0,
            staging_path=None,
            discard=lambda: None,
        )

        def prepare_new(selected, destination, **kwargs):
            assert selected == records
            assert destination == sample_logfolder
            assert kwargs == {"folder_id": None, "title": records[0].title}
            return prepared

        monkeypatch.setattr(
            merge_module.PreparedMerge,
            "for_append",
            classmethod(lambda _cls, selected: prepare_append(selected)),
        )
        monkeypatch.setattr(
            merge_module.PreparedMerge,
            "for_new_folder",
            classmethod(
                lambda _cls, selected, destination, **kwargs: prepare_new(
                    selected,
                    destination,
                    **kwargs,
                )
            ),
        )

        loop = QEventLoop()
        analyzed: list[bool] = []
        dialog = MergeDialog(
            window,
            records,
            sample_logfolder,
            target=target,
        )
        dialog.analysis_finished.connect(
            lambda succeeded: (analyzed.append(succeeded), loop.quit())
        )
        QTimer.singleShot(3000, loop.quit)
        try:
            loop.exec()

            assert analyzed == [False]
            assert dialog._status_label.text() == "Fail to merge."
            assert dialog._detail_label.text() == (
                "The selected records need at least two common data columns."
            )
            assert not dialog._try_new_button.isHidden()
            assert dialog._cancel_button.text() == "Close"

            dialog._try_new_button.click()

            assert dialog._target is None
            assert "into a new folder" in dialog._summary_label.text()
            assert dialog._status_label.text() == "Ready to merge."
            assert dialog._write_button.isEnabled()
        finally:
            dialog.close()
            window.close()

    def test_merge_dialog_displays_noop_without_enabling_write_back(
        self,
        sample_logfolder: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        window = LogBrowserWindow(sample_logfolder)
        records = scan_catalog(sample_logfolder)
        target = records[0]
        prepared = SimpleNamespace(
            is_noop=True,
            target=target,
            row_count=20,
            appended_records=0,
            skipped_records=2,
            staging_path=None,
            discard=lambda: None,
        )
        monkeypatch.setattr(
            merge_module.PreparedMerge,
            "for_append",
            classmethod(lambda _cls, _records: prepared),
        )
        loop = QEventLoop()
        analyzed: list[bool] = []
        dialog = MergeDialog(
            window,
            records,
            sample_logfolder,
            target=target,
        )
        dialog.analysis_finished.connect(
            lambda succeeded: (analyzed.append(succeeded), loop.quit())
        )
        QTimer.singleShot(3000, loop.quit)
        try:
            assert dialog._write_button.text() == "Write File"
            assert not dialog._write_button.isEnabled()

            loop.exec()

            assert analyzed == [True]
            assert not dialog._write_button.isEnabled()
            assert dialog._status_label.text() == "No merge needed."
            assert (
                "already contains all selected sources" in dialog._detail_label.text()
            )
            assert dialog._cancel_button.text() == "Close"
        finally:
            dialog.close()
            window.close()

    def test_copy_logfolders_shortcut_and_menu(
        self, sample_records, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_records[0].path.parent)
        window.show()
        app.processEvents()
        table = window.navigation.log_table
        shortcut = window.copy_logfolders_shortcut
        try:
            assert shortcut.parent() is table
            assert shortcut.context() == Qt.WidgetWithChildrenShortcut
            assert shortcut.key() == QKeySequence(QKeySequence.Copy)
            table.clearSelection()
            app.clipboard().setText("unchanged")
            table.setFocus()
            QTest.keySequence(table, QKeySequence(QKeySequence.Copy))
            assert app.clipboard().text() == "unchanged"

            menu_states = []

            class TestMenu(QMenu):
                def exec(self, _position):
                    action = next(
                        a
                        for a in self.actions()
                        if a.text() == "Copy LogFolder (Ctrl+C)"
                    )
                    menu_states.append(action.isEnabled())
                    return action if action.isEnabled() else None

            monkeypatch.setattr("logqbit.gui.browser.window.records.QMenu", TestMenu)
            window._actions.open_table_context_menu(QPoint())
            assert menu_states == [False]

            table.selectRow(0)
            window.activateWindow()
            table.setFocus()
            app.processEvents()
            QTest.keySequence(table, QKeySequence(QKeySequence.Copy))
            assert [
                Path(url.toLocalFile()) for url in app.clipboard().mimeData().urls()
            ] == [window.navigation.selected_records()[0].path.resolve()]

            table.selectionModel().select(
                window.navigation.table_proxy.index(1, 0),
                QItemSelectionModel.Select | QItemSelectionModel.Rows,
            )
            expected = {
                record.path.resolve() for record in window.navigation.selected_records()
            }
            assert len(expected) == 2
            QTest.keySequence(table, QKeySequence(QKeySequence.Copy))
            assert {
                Path(url.toLocalFile()) for url in app.clipboard().mimeData().urls()
            } == expected

            app.clipboard().clear()
            window._actions.open_table_context_menu(QPoint())
            assert menu_states == [False, True]
            assert {
                Path(url.toLocalFile()) for url in app.clipboard().mimeData().urls()
            } == expected
        finally:
            window.close()

    def test_open_explorer_shortcut_is_scoped_to_log_table(
        self,
        sample_logfolder: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_logfolder)
        window.show()
        app.processEvents()
        try:
            assert set(window.open_explorer_shortcut.keys()) == {
                QKeySequence("Ctrl+Return"),
                QKeySequence("Ctrl+Enter"),
            }
            assert (
                window.open_explorer_shortcut.context() == Qt.WidgetWithChildrenShortcut
            )
            assert window.open_explorer_shortcut.parent() is window.navigation.log_table

            opened: list[tuple[Path, bool]] = []
            monkeypatch.setattr(
                window._actions,
                "open_path_in_explorer",
                lambda path, select=False: opened.append((path, select)),
            )
            window.detail_view.const_tab.yaml_view.setFocus()
            QTest.keyClick(
                window.detail_view.const_tab.yaml_view,
                Qt.Key_Return,
                Qt.ControlModifier,
            )
            assert not opened

            window.navigation.log_table.setFocus()
            QTest.keyClick(
                window.navigation.log_table, Qt.Key_Return, Qt.ControlModifier
            )
            assert opened == [(window.navigation._selected_record.path, False)]
        finally:
            window.close()

    def test_manual_refresh_updates_catalog_summary_and_detail(
        self, sample_logfolder: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_logfolder)
        app.processEvents()
        try:
            record = window.navigation._selected_record
            assert record is not None
            assert record.data_path.exists()
            pd.DataFrame({"x": range(10), "y": range(10)}).to_feather(record.data_path)

            inspect_count = 0
            read_count = 0
            original_dataset = catalog_module.pyarrow.dataset.dataset
            original_read_feather = catalog_module.pd.read_feather

            def count_dataset(*args, **kwargs):
                nonlocal inspect_count
                inspect_count += 1
                return original_dataset(*args, **kwargs)

            def count_read_feather(*args, **kwargs):
                nonlocal read_count
                read_count += 1
                return original_read_feather(*args, **kwargs)

            monkeypatch.setattr(
                catalog_module.pyarrow.dataset, "dataset", count_dataset
            )
            monkeypatch.setattr(catalog_module.pd, "read_feather", count_read_feather)

            window._on_refresh_clicked()

            assert inspect_count == 1
            assert read_count == 1
            assert record.row_count == 10
            assert window.navigation._selected_record is not None
            assert window.navigation._selected_record is record
            assert window.navigation._selected_record.row_count == 10
        finally:
            window.close()

    def test_detail_data_refresh_updates_log_list_rows(
        self, sample_logfolder: Path
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_logfolder)
        app.processEvents()
        try:
            record = window.navigation._selected_record
            assert record is not None
            pd.DataFrame({"x": range(9), "y": range(9)}).to_feather(record.data_path)

            window.detail_view.refresh_current_record()

            refreshed = window.navigation._selected_record
            assert refreshed is not None
            assert refreshed is window.detail_view.current_record
            assert refreshed.row_count == 9
            source_row = next(
                row
                for row in range(window.navigation.table_model.rowCount())
                if window.navigation.table_model.get_record(row) is refreshed
            )
            assert (
                window.navigation.table_model.data(
                    window.navigation.table_model.index(source_row, COL_ROWS),
                    Qt.DisplayRole,
                )
                == "9"
            )

            dataframe = window.detail_view._data_cache.dataframe
            window.navigation.refresh_logs()

            assert (
                window.navigation._selected_record is window.detail_view.current_record
            )
            assert window.navigation._selected_record.row_count == 9
            assert window.detail_view._data_cache.dataframe is dataframe
        finally:
            window.close()

    def test_browser_window_watch_toggle_controls_watcher(
        self, sample_logfolder: Path
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_logfolder)
        window.show()
        app.processEvents()
        try:
            record = window.detail_view.current_record
            assert record is not None
            assert str(record.path) in set(
                window.detail_view._detail_watcher.directories()
            )

            window.detail_view.set_watch_enabled(False)
            app.processEvents()
            assert not window.detail_view._detail_watcher.directories()
            assert not window.detail_view._detail_watcher.files()

            window.detail_view.set_watch_enabled(True)
            app.processEvents()
            assert str(record.path) in set(
                window.detail_view._detail_watcher.directories()
            )
        finally:
            window.close()

    def test_browser_window_log_table_focus_can_switch_detail_tabs(
        self, sample_logfolder: Path
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_logfolder)
        window.show()
        app.processEvents()
        try:
            window.navigation.log_table.setFocus()
            QTest.keyClick(window.navigation.log_table, Qt.Key_Right)
            app.processEvents()
            assert window.detail_view.current_tab_index() == 1

            QTest.keyClick(window.navigation.log_table, Qt.Key_Left)
            app.processEvents()
            assert window.detail_view.current_tab_index() == 0
        finally:
            window.close()

    def test_path_labels_can_copy_and_switch_detail_tabs(
        self, sample_records: list[LogRecord]
    ) -> None:
        app = _create_application()
        window = LogBrowserWindow(sample_records[0].path.parent)
        window.show()
        app.processEvents()
        try:
            for label, key, expected_tab in (
                (window.directory_label, Qt.Key_Right, 1),
                (window.detail_view.detail_label, Qt.Key_Left, 0),
            ):
                QTest.mouseClick(label, Qt.LeftButton)
                app.processEvents()
                assert app.focusWidget() is label
                label.setSelection(0, len(label.text()))
                app.clipboard().clear()
                QTest.keySequence(label, QKeySequence(QKeySequence.Copy))
                assert app.clipboard().text() == label.text()
                QTest.keyClick(label, key)
                app.processEvents()
                assert window.detail_view.current_tab_index() == expected_tab
        finally:
            window.close()


@pytest.mark.parametrize("operation", ["star", "trash"])
def test_batch_record_actions_update_every_selected_record(sample_records, operation):
    window = LogBrowserWindow(sample_records[0].path.parent)
    try:
        changed = QSignalSpy(window._actions.records_changed)
        if operation == "star":
            window._actions.set_records_star_count(iter(sample_records), 3)
            assert [record.star for record in sample_records] == [3, 3, 3]
        else:
            window._actions.set_records_trash(iter(sample_records), True)
            assert all(record.trash for record in sample_records)
        assert changed.count() == 1
    finally:
        window.close()


def test_directory_switch_cancels_pending_detail_load(sample_records, tmp_path):
    other = tmp_path / "other"
    with LogFolder.new(other, title="other") as log:
        log.add_row(x=1, y=2)
    window = LogBrowserWindow(sample_records[0].path.parent)
    try:
        navigation = window.navigation
        loaded = []
        navigation.display_record.connect(loaded.append)
        navigation.log_table.selectRow(1)
        assert navigation._detail_load_timer.isActive()
        navigation.set_directory(other)
        QTest.qWait(150)
        assert len(loaded) == 1
        assert loaded[0].path.parent == other
        assert window.detail_view.current_record is navigation.selected_record
    finally:
        window.close()


def test_merge_file_notifications_debounce_list_refresh(sample_records, monkeypatch):
    from logqbit.gui.browser.window import records as records_module
    from PySide6.QtCore import QObject, Signal

    class FakeMergeDialog(QObject):
        files_written = Signal()

        def __init__(self, parent, records, directory, *, target):
            super().__init__(parent)

        def exec(self):
            self.files_written.emit()
            self.files_written.emit()

    window = LogBrowserWindow(sample_records[0].path.parent)
    refreshes = []
    monkeypatch.setattr(records_module, "MergeDialog", FakeMergeDialog)
    monkeypatch.setattr(
        window.navigation, "refresh_logs", lambda: refreshes.append(True)
    )
    try:
        window._actions.merge_into_new_logfolder(sample_records)
        assert refreshes == []
        QTest.qWait(300)
        assert refreshes == [True]
    finally:
        window.close()


def test_multi_selection_snapshot_and_return_to_single(tmp_path):
    for index in range(2):
        with LogFolder.new(tmp_path, title=f"record {index}") as log:
            log.add_row(x=1.0, signal=float(index))
            log.add_row(x=2.0, signal=float(index + 1))
            log.meta.plot_axes = ["x"]
            log.meta.plot_fields = ["signal"]
    window = LogBrowserWindow(tmp_path)
    try:
        detail = window.detail_view
        detail.set_current_tab(2)
        navigation = window.navigation
        model = navigation.log_table.selectionModel()
        ready = QSignalSpy(detail._snapshots.ready)
        model.select(
            navigation.table_proxy.index(1, 0),
            QItemSelectionModel.Select | QItemSelectionModel.Rows,
        )
        for _ in range(100):
            QTest.qWait(50)
            if ready.count():
                break
        assert ready.count(), (
            navigation.selected_records(),
            detail._selected_records,
            detail.plot_view._comparison,
            detail._snapshots.active,
            detail.plot_view.plot_status_label.text(),
        )
        assert len(detail.plot_view.plot_widget.getPlotItem().listDataItems()) == 2
        assert "2 selected" in detail.detail_id_label.text()
        assert detail.plot_view._comparison
        assert not detail.plot_view.tag_bar.save_enabled
        record = navigation.selected_records()[1]
        frame = pd.read_feather(record.data_path)
        frame["signal"] = [10.0, 11.0]
        frame.to_feather(record.data_path)
        assert detail._snapshots.cache[record.path].frame["signal"].iloc[0] != 10.0
        previous_count = ready.count()
        window._on_refresh_clicked()
        for _ in range(100):
            QTest.qWait(50)
            if ready.count() > previous_count:
                break
        assert ready.count() > previous_count
        assert detail._snapshots.cache[record.path].frame["signal"].iloc[0] == 10.0
        navigation.refresh_logs()
        assert len(navigation.selected_records()) == 2
        model.select(
            navigation.table_proxy.index(1, 0),
            QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
        )
        QTest.qWait(200)
        assert not detail.plot_view._comparison
        assert detail.plot_view.tag_bar.save_enabled
        assert len(detail._snapshots.cache) == 0
    finally:
        window.close()
