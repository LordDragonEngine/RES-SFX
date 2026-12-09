"""
sfx_browser.py — Part 2: Dark-Mode Desktop Sound Effects Browser & Auditioning App

Features:
- Pixabay-style instant FTS5 search across filenames, AI descriptions, and tags
- Category sidebar + clickable tag chips + inline custom tag editor (saves to SQLite)
- High-DPI QPainter waveform display with click/drag scrubbing & live playhead
- Low-latency `sounddevice` audio engine with Play/Pause (Spacebar) & Loop toggle
- Native OS Drag-and-Drop (`QDrag` + `QUrl.fromLocalFile`) into DaVinci Resolve,
  Premiere Pro, Reaper, or Windows Explorer
- Portable relative-path resolution against `<library_root>/sfx_library.db`

Usage:
    python sfx_browser.py
    python sfx_browser.py "D:/SFX_Library"
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from PySide6.QtCore import (
    QMimeData,
    QPoint,
    QSettings,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDrag,
    QFont,
    QKeySequence,
    QPainter,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from database import DB_FILENAME, SFXDatabase, SoundRecord


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #121418;
    color: #E4E7EC;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}
QLineEdit {
    background-color: #1C2026;
    border: 1px solid #2C323D;
    border-radius: 8px;
    padding: 8px 12px;
    color: #F3F4F6;
    selection-background-color: #3B82F6;
}
QLineEdit:focus {
    border: 1px solid #3B82F6;
}
QPushButton {
    background-color: #1E232B;
    border: 1px solid #2E3540;
    border-radius: 6px;
    padding: 6px 14px;
    color: #E4E7EC;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #282F3A;
    border-color: #3E4756;
}
QPushButton:pressed {
    background-color: #171B21;
}
QPushButton:checked {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}
QPushButton#PlayBtn {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
    min-width: 84px;
}
QPushButton#PlayBtn:hover {
    background-color: #1D4ED8;
}
QListWidget {
    background-color: #16191F;
    border: 1px solid #242933;
    border-radius: 8px;
    padding: 4px;
    outline: none;
}
QListWidget::item {
    padding: 7px 10px;
    border-radius: 6px;
    margin: 1px 0;
}
QListWidget::item:selected {
    background-color: #2563EB;
    color: #FFFFFF;
}
QListWidget::item:hover:!selected {
    background-color: #1F242D;
}
QTableWidget {
    background-color: #16191F;
    alternate-background-color: #191D24;
    border: 1px solid #242933;
    border-radius: 8px;
    gridline-color: #20252E;
    selection-background-color: #1E3A5F;
    selection-color: #FFFFFF;
    outline: none;
}
QTableWidget::item {
    padding: 6px 8px;
}
QHeaderView::section {
    background-color: #1A1E25;
    color: #9CA3AF;
    border: none;
    border-bottom: 1px solid #2A303C;
    padding: 8px;
    font-weight: 600;
    text-align: left;
}
QFrame#Panel {
    background-color: #16191F;
    border: 1px solid #242933;
    border-radius: 10px;
}
QLabel#Muted {
    color: #9CA3AF;
    font-size: 12px;
}
"""


class AudioEngine:
    """
    Thread-safe, low-latency audio playback engine using `sounddevice.OutputStream`.
    Loads audio into memory so files on disk/NAS are never locked during drag-and-drop.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream: Optional[sd.OutputStream] = None
        self._audio: Optional[np.ndarray] = None  # shape: (frames, channels), float32
        self._sample_rate: int = 48000
        self._channels: int = 2
        self._frame_pos: int = 0
        self._is_playing: bool = False
        self._loop: bool = False

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing

    @property
    def loop(self) -> bool:
        with self._lock:
            return self._loop

    @loop.setter
    def loop(self, enabled: bool) -> None:
        with self._lock:
            self._loop = enabled

    @property
    def total_frames(self) -> int:
        with self._lock:
            return 0 if self._audio is None else int(self._audio.shape[0])

    @property
    def progress(self) -> float:
        with self._lock:
            if self._audio is None or self._audio.shape[0] == 0:
                return 0.0
            return min(1.0, max(0.0, self._frame_pos / self._audio.shape[0]))

    @property
    def position_seconds(self) -> float:
        with self._lock:
            if self._sample_rate <= 0:
                return 0.0
            return self._frame_pos / self._sample_rate

    @property
    def duration_seconds(self) -> float:
        with self._lock:
            if self._audio is None or self._sample_rate <= 0:
                return 0.0
            return self._audio.shape[0] / self._sample_rate

    def load_file(self, file_path: Path, autoplay: bool = False) -> Optional[np.ndarray]:
        """Load a `.wav` file into memory and configure the output stream."""
        data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
        channels = int(data.shape[1])

        self._close_stream()
        with self._lock:
            self._audio = data
            self._sample_rate = int(sr)
            self._channels = channels
            self._frame_pos = 0
            self._is_playing = autoplay

        self._stream = sd.OutputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="float32",
            callback=self._callback,
            blocksize=1024,
        )
        self._stream.start()
        return data

    def _callback(self, outdata: np.ndarray, frames: int, _time, _status) -> None:
        with self._lock:
            if not self._is_playing or self._audio is None or self._audio.shape[0] == 0:
                outdata.fill(0)
                return

            total = self._audio.shape[0]
            remaining = total - self._frame_pos

            if remaining >= frames:
                outdata[:] = self._audio[self._frame_pos : self._frame_pos + frames]
                self._frame_pos += frames
            else:
                if remaining > 0:
                    outdata[:remaining] = self._audio[self._frame_pos : total]
                if self._loop:
                    wrap = frames - remaining
                    # Handle files shorter than one callback block
                    pos = 0
                    while wrap > 0:
                        chunk = min(wrap, total)
                        outdata[frames - wrap : frames - wrap + chunk] = self._audio[:chunk]
                        wrap -= chunk
                        pos = chunk
                    self._frame_pos = pos
                else:
                    outdata[remaining:] = 0
                    self._frame_pos = 0
                    self._is_playing = False

    def toggle_play(self) -> bool:
        """Toggle play/pause and return the new playing state."""
        with self._lock:
            if self._audio is None:
                return False
            if self._frame_pos >= self._audio.shape[0]:
                self._frame_pos = 0
            self._is_playing = not self._is_playing
            return self._is_playing

    def stop(self) -> None:
        with self._lock:
            self._is_playing = False
            self._frame_pos = 0

    def seek_ratio(self, ratio: float) -> None:
        """Seek playback to a normalized `[0.0, 1.0]` position."""
        with self._lock:
            if self._audio is None or self._audio.shape[0] == 0:
                return
            clamped = min(1.0, max(0.0, ratio))
            self._frame_pos = int(clamped * (self._audio.shape[0] - 1))

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def close(self) -> None:
        self.stop()
        self._close_stream()


class WaveformWidget(QWidget):
    """
    Static peak-envelope waveform preview with click/drag scrubbing and playhead line.
    """

    seekRequested = Signal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(92)
        self.setMaximumHeight(130)
        self.setCursor(Qt.PointingHandCursor)
        self._peaks_min: Optional[np.ndarray] = None
        self._peaks_max: Optional[np.ndarray] = None
        self._progress: float = 0.0
        self._dragging_scrub: bool = False
        self._cached_width: int = 0
        self._mono_audio: Optional[np.ndarray] = None

    def set_audio(self, audio: Optional[np.ndarray]) -> None:
        """Store mono-mixed audio array and compute waveform envelope."""
        if audio is None or audio.size == 0:
            self._mono_audio = None
            self._peaks_min = None
            self._peaks_max = None
        else:
            self._mono_audio = np.mean(audio, axis=1) if audio.ndim == 2 else audio
            self._recompute_peaks(max(200, self.width()))
        self._progress = 0.0
        self.update()

    def set_progress(self, progress: float) -> None:
        self._progress = min(1.0, max(0.0, progress))
        self.update()

    def _recompute_peaks(self, bins: int) -> None:
        if self._mono_audio is None or self._mono_audio.size == 0:
            return
        bins = max(1, bins)
        n = self._mono_audio.size
        if n <= bins:
            self._peaks_min = self._mono_audio
            self._peaks_max = self._mono_audio
        else:
            step = n // bins
            trimmed = self._mono_audio[: step * bins].reshape(bins, step)
            self._peaks_min = trimmed.min(axis=1)
            self._peaks_max = trimmed.max(axis=1)
        self._cached_width = bins

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._mono_audio is not None and abs(self.width() - self._cached_width) > 8:
            self._recompute_peaks(max(100, self.width()))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._mono_audio is not None:
            self._dragging_scrub = True
            self._emit_seek(event.position().x())

    def mouseMoveEvent(self, event) -> None:
        if self._dragging_scrub and self._mono_audio is not None:
            self._emit_seek(event.position().x())

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging_scrub = False

    def _emit_seek(self, x: float) -> None:
        w = max(1, self.width())
        ratio = min(1.0, max(0.0, x / w))
        self.seekRequested.emit(ratio)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)

        w = self.width()
        h = self.height()
        mid_y = h / 2.0

        # Background
        painter.fillRect(0, 0, w, h, QColor("#101318"))

        # Center baseline
        painter.setPen(QPen(QColor("#232834"), 1))
        painter.drawLine(0, int(mid_y), w, int(mid_y))

        if self._peaks_min is None or self._peaks_max is None:
            painter.setPen(QColor("#6B7280"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Select a sound to preview waveform")
            return

        bins = len(self._peaks_max)
        playhead_x = int(self._progress * w)

        played_pen = QPen(QColor("#3B82F6"), 1)
        unplayed_pen = QPen(QColor("#4B5563"), 1)

        amp = (h / 2.0) - 6.0
        for x in range(w):
            idx = min(bins - 1, int(x * bins / max(1, w)))
            y_top = int(mid_y - self._peaks_max[idx] * amp)
            y_bot = int(mid_y - self._peaks_min[idx] * amp)
            if y_top == y_bot:
                y_bot += 1
            painter.setPen(played_pen if x <= playhead_x else unplayed_pen)
            painter.drawLine(x, y_top, x, y_bot)

        # Playhead cursor
        painter.setPen(QPen(QColor("#F59E0B"), 2))
        painter.drawLine(playhead_x, 2, playhead_x, h - 2)


class DragHandleLabel(QLabel):
    """Draggable pill allowing drag-and-drop of the currently loaded sound into a DAW/NLE."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("⠿ Drag to Timeline", parent)
        self._file_path: Optional[Path] = None
        self._drag_start: Optional[QPoint] = None
        self.setCursor(Qt.OpenHandCursor)
        self.setStyleSheet(
            "QLabel { background-color: #1E293B; border: 1px dashed #3B82F6; "
            "border-radius: 6px; padding: 5px 10px; color: #93C5FD; font-weight: 600; }"
        )

    def set_file_path(self, path: Optional[Path]) -> None:
        self._file_path = path
        self.setEnabled(path is not None and path.exists())

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_start = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:
        if (
            self._drag_start is not None
            and (event.buttons() & Qt.LeftButton)
            and self._file_path is not None
            and self._file_path.exists()
        ):
            if (event.position().toPoint() - self._drag_start).manhattanLength() >= QApplication.startDragDistance():
                drag = QDrag(self)
                mime = QMimeData()
                mime.setUrls([QUrl.fromLocalFile(str(self._file_path))])
                drag.setMimeData(mime)
                drag.exec(Qt.CopyAction)
                self._drag_start = None


class DraggableSoundTable(QTableWidget):
    """
    Results table supporting native OS file drag-and-drop (`QUrl.fromLocalFile`)
    directly into DaVinci Resolve, Premiere Pro, Reaper, or Explorer.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)
        self._drag_start_pos: Optional[QPoint] = None
        self._path_resolver = None

    def set_path_resolver(self, resolver) -> None:
        self._path_resolver = resolver

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_start_pos = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if (
            self._drag_start_pos is not None
            and (event.buttons() & Qt.LeftButton)
            and (event.position().toPoint() - self._drag_start_pos).manhattanLength()
            >= QApplication.startDragDistance()
        ):
            row = self.currentRow()
            if row >= 0 and self._path_resolver is not None:
                abs_path: Optional[Path] = self._path_resolver(row)
                if abs_path is not None and abs_path.exists():
                    drag = QDrag(self)
                    mime = QMimeData()
                    mime.setUrls([QUrl.fromLocalFile(str(abs_path))])
                    drag.setMimeData(mime)
                    drag.exec(Qt.CopyAction)
                    self._drag_start_pos = None
                    return
        super().mouseMoveEvent(event)


class SFXBrowserWindow(QMainWindow):
    """Main dark-mode desktop Sound Effects Browser window."""

    def __init__(self, initial_library: Optional[Path] = None) -> None:
        super().__init__()
        self.setWindowTitle("AI Sound Effects Browser")
        self.resize(1240, 780)

        self.settings = QSettings("AISFXManager", "SFXBrowser")
        self.db: Optional[SFXDatabase] = None
        self.library_root: Optional[Path] = None
        self.current_records: List[SoundRecord] = []
        self.selected_record: Optional[SoundRecord] = None
        self.active_category: str = "All"
        self.active_tag_filter: Optional[str] = None

        self.audio_engine = AudioEngine()
        self._playhead_timer = QTimer(self)
        self._playhead_timer.setInterval(30)
        self._playhead_timer.timeout.connect(self._update_playhead)

        self._build_ui()
        self._setup_shortcuts()

        # Resolve initial library path (CLI arg -> QSettings)
        lib_to_open = initial_library
        if lib_to_open is None:
            saved = self.settings.value("last_library_dir", "")
            if saved:
                lib_to_open = Path(str(saved))

        if lib_to_open is not None and (lib_to_open / DB_FILENAME).exists():
            self.open_library(lib_to_open)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        # --- Top Bar: Library Selector + Search Bar ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        self.open_lib_btn = QPushButton("Open Library...")
        self.open_lib_btn.clicked.connect(self._choose_library_dialog)
        top_bar.addWidget(self.open_lib_btn)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(
            "Search sounds instantly (e.g. metal crash, footsteps, laser, rain)..."
        )
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._refresh_results)
        top_bar.addWidget(self.search_input, stretch=1)

        self.lib_status_lbl = QLabel("No library loaded")
        self.lib_status_lbl.setObjectName("Muted")
        top_bar.addWidget(self.lib_status_lbl)

        root_layout.addLayout(top_bar)

        # --- Tag Filter Chips Bar ---
        self.tag_bar_layout = QHBoxLayout()
        self.tag_bar_layout.setSpacing(6)
        tag_label = QLabel("Quick Tags:")
        tag_label.setObjectName("Muted")
        self.tag_bar_layout.addWidget(tag_label)
        self.tag_chips_container = QHBoxLayout()
        self.tag_chips_container.setSpacing(6)
        self.tag_bar_layout.addLayout(self.tag_chips_container)
        self.tag_bar_layout.addStretch(1)
        root_layout.addLayout(self.tag_bar_layout)

        # --- Main Splitter: Categories Sidebar + Results Table ---
        splitter = QSplitter(Qt.Horizontal)

        sidebar_frame = QFrame()
        sidebar_frame.setObjectName("Panel")
        sidebar_layout = QVBoxLayout(sidebar_frame)
        sidebar_layout.setContentsMargins(8, 8, 8, 8)
        cat_header = QLabel("Categories")
        cat_header.setFont(QFont("Segoe UI", 11, QFont.Bold))
        sidebar_layout.addWidget(cat_header)

        self.category_list = QListWidget()
        self.category_list.setMinimumWidth(190)
        self.category_list.currentItemChanged.connect(self._on_category_changed)
        sidebar_layout.addWidget(self.category_list)
        splitter.addWidget(sidebar_frame)

        # Results table
        self.table = DraggableSoundTable()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            ["Filename", "Category", "Duration", "Format", "Tags"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.set_path_resolver(self._resolve_row_path)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.doubleClicked.connect(lambda: self._play_selected(force_play=True))
        splitter.addWidget(self.table)

        splitter.setSizes([210, 990])
        root_layout.addWidget(splitter, stretch=1)

        # --- Bottom Auditioning & Tag Editor Panel ---
        bottom_panel = QFrame()
        bottom_panel.setObjectName("Panel")
        bottom_layout = QVBoxLayout(bottom_panel)
        bottom_layout.setContentsMargins(12, 10, 12, 12)
        bottom_layout.setSpacing(8)

        # Controls row
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)

        self.play_btn = QPushButton("Play")
        self.play_btn.setObjectName("PlayBtn")
        self.play_btn.clicked.connect(self._toggle_play)
        ctrl_row.addWidget(self.play_btn)

        self.loop_btn = QPushButton("Loop")
        self.loop_btn.setCheckable(True)
        self.loop_btn.toggled.connect(self._on_loop_toggled)
        ctrl_row.addWidget(self.loop_btn)

        self.time_lbl = QLabel("00:00.0 / 00:00.0")
        self.time_lbl.setObjectName("Muted")
        ctrl_row.addWidget(self.time_lbl)

        self.selected_title_lbl = QLabel("No sound selected")
        self.selected_title_lbl.setFont(QFont("Segoe UI", 10, QFont.DemiBold))
        ctrl_row.addWidget(self.selected_title_lbl, stretch=1)

        self.drag_handle = DragHandleLabel()
        self.drag_handle.set_file_path(None)
        ctrl_row.addWidget(self.drag_handle)

        bottom_layout.addLayout(ctrl_row)

        # Waveform preview
        self.waveform = WaveformWidget()
        self.waveform.seekRequested.connect(self._on_waveform_seek)
        bottom_layout.addWidget(self.waveform)

        # Inline Custom Tag Editor
        tag_edit_row = QHBoxLayout()
        tag_edit_row.setSpacing(8)
        tag_edit_lbl = QLabel("Tags:")
        tag_edit_lbl.setObjectName("Muted")
        tag_edit_row.addWidget(tag_edit_lbl)

        self.tags_edit = QLineEdit()
        self.tags_edit.setPlaceholderText("Comma-separated tags (e.g. metal, crash, trailer, custom_tag)")
        self.tags_edit.returnPressed.connect(self._save_custom_tags)
        tag_edit_row.addWidget(self.tags_edit, stretch=1)

        self.save_tags_btn = QPushButton("Save Tags")
        self.save_tags_btn.clicked.connect(self._save_custom_tags)
        tag_edit_row.addWidget(self.save_tags_btn)

        bottom_layout.addLayout(tag_edit_row)
        root_layout.addWidget(bottom_panel)

    def _setup_shortcuts(self) -> None:
        space_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        space_shortcut.activated.connect(self._on_spacebar)

    def _on_spacebar(self) -> None:
        # Let Spacebar type normally when editing text fields
        focused = QApplication.focusWidget()
        if isinstance(focused, QLineEdit):
            return
        self._toggle_play()

    def _choose_library_dialog(self) -> None:
        start_dir = str(self.library_root) if self.library_root else ""
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Sound Effects Library Folder (containing sfx_library.db)", start_dir
        )
        if not chosen:
            return
        lib_path = Path(chosen)
        if not (lib_path / DB_FILENAME).exists():
            QMessageBox.warning(
                self,
                "Database Not Found",
                f"Could not find '{DB_FILENAME}' in:\n{lib_path}\n\n"
                "Run ingest.py targeting this folder first.",
            )
            return
        self.open_library(lib_path)

    def open_library(self, library_root: Path) -> None:
        if self.db is not None:
            self.db.close()
        self.audio_engine.stop()
        self.library_root = library_root.resolve()
        self.db = SFXDatabase(self.library_root)
        self.settings.setValue("last_library_dir", str(self.library_root))

        total = self.db.total_count()
        self.lib_status_lbl.setText(f"{self.library_root}  •  {total} sounds")
        self.active_category = "All"
        self.active_tag_filter = None

        self._populate_categories()
        self._populate_tag_chips()
        self._refresh_results()

    def _populate_categories(self) -> None:
        self.category_list.blockSignals(True)
        self.category_list.clear()
        if self.db is None:
            self.category_list.blockSignals(False)
            return

        total = self.db.total_count()
        all_item = QListWidgetItem(f"All ({total})")
        all_item.setData(Qt.UserRole, "All")
        self.category_list.addItem(all_item)

        for cat, cnt in self.db.get_categories():
            item = QListWidgetItem(f"{cat} ({cnt})")
            item.setData(Qt.UserRole, cat)
            self.category_list.addItem(item)

        self.category_list.setCurrentRow(0)
        self.category_list.blockSignals(False)

    def _populate_tag_chips(self) -> None:
        while self.tag_chips_container.count():
            child = self.tag_chips_container.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        if self.db is None:
            return

        for tag, _cnt in self.db.get_popular_tags(limit=12):
            btn = QPushButton(f"#{tag}")
            btn.setCheckable(True)
            btn.setChecked(self.active_tag_filter == tag)
            btn.setStyleSheet("padding: 3px 9px; font-size: 11px; border-radius: 12px;")
            btn.clicked.connect(lambda checked, t=tag: self._on_tag_chip_clicked(t, checked))
            self.tag_chips_container.addWidget(btn)

    def _on_tag_chip_clicked(self, tag: str, checked: bool) -> None:
        self.active_tag_filter = tag if checked else None
        self._populate_tag_chips()
        self._refresh_results()

    def _on_category_changed(self, current: Optional[QListWidgetItem], _prev) -> None:
        if current is None:
            return
        self.active_category = current.data(Qt.UserRole) or "All"
        self._refresh_results()

    def _refresh_results(self) -> None:
        if self.db is None:
            return
        query = self.search_input.text()
        self.current_records = self.db.search(
            query=query,
            category=self.active_category,
            tag_filter=self.active_tag_filter,
        )

        self.table.setRowCount(len(self.current_records))
        for row_idx, rec in enumerate(self.current_records):
            self.table.setItem(row_idx, 0, QTableWidgetItem(rec.filename))
            self.table.setItem(row_idx, 1, QTableWidgetItem(rec.category))
            self.table.setItem(row_idx, 2, QTableWidgetItem(f"{rec.duration_sec:.2f}s"))
            fmt = f"{rec.sample_rate // 1000}kHz / {rec.bit_depth}b / {rec.channels}ch"
            self.table.setItem(row_idx, 3, QTableWidgetItem(fmt))
            self.table.setItem(row_idx, 4, QTableWidgetItem(rec.tags))

    def _resolve_row_path(self, row: int) -> Optional[Path]:
        if self.library_root is None or row < 0 or row >= len(self.current_records):
            return None
        return self.current_records[row].resolve_path(self.library_root)

    def _on_row_selected(self) -> None:
        self._play_selected(force_play=False)

    def _play_selected(self, force_play: bool = True) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.current_records) or self.library_root is None:
            return

        rec = self.current_records[row]
        self.selected_record = rec
        abs_path = rec.resolve_path(self.library_root)

        self.selected_title_lbl.setText(f"{rec.filename}  —  {rec.ai_description}")
        self.tags_edit.setText(rec.tags)
        self.drag_handle.set_file_path(abs_path)

        if not abs_path.exists():
            self.waveform.set_audio(None)
            self.time_lbl.setText("File missing on disk")
            return

        try:
            audio = self.audio_engine.load_file(abs_path, autoplay=force_play)
            self.waveform.set_audio(audio)
            if force_play:
                self._playhead_timer.start()
                self.play_btn.setText("Pause")
            else:
                self._playhead_timer.stop()
                self.play_btn.setText("Play")
            self._update_time_label()
        except Exception as exc:
            QMessageBox.warning(self, "Audio Load Error", f"Failed to load:\n{abs_path}\n\n{exc}")

    def _toggle_play(self) -> None:
        if self.selected_record is None and self.table.rowCount() > 0:
            self.table.selectRow(0)
        playing = self.audio_engine.toggle_play()
        self.play_btn.setText("Pause" if playing else "Play")
        if playing:
            self._playhead_timer.start()
        else:
            self._playhead_timer.stop()
        self._update_playhead()

    def _on_loop_toggled(self, checked: bool) -> None:
        self.audio_engine.loop = checked

    def _on_waveform_seek(self, ratio: float) -> None:
        self.audio_engine.seek_ratio(ratio)
        self.waveform.set_progress(ratio)
        self._update_time_label()

    def _update_playhead(self) -> None:
        self.waveform.set_progress(self.audio_engine.progress)
        self._update_time_label()
        if not self.audio_engine.is_playing and self.play_btn.text() != "Play":
            self.play_btn.setText("Play")
            self._playhead_timer.stop()

    def _update_time_label(self) -> None:
        pos = self.audio_engine.position_seconds
        dur = self.audio_engine.duration_seconds
        self.time_lbl.setText(f"{pos:05.2f}s / {dur:05.2f}s")

    def _save_custom_tags(self) -> None:
        if self.db is None or self.selected_record is None:
            return
        new_tags = self.tags_edit.text().strip()
        self.db.update_tags(self.selected_record.id, new_tags)
        self._populate_tag_chips()
        selected_id = self.selected_record.id
        self._refresh_results()
        # Re-select the updated row
        for idx, rec in enumerate(self.current_records):
            if rec.id == selected_id:
                self.table.selectRow(idx)
                break

    def closeEvent(self, event) -> None:
        self._playhead_timer.stop()
        self.audio_engine.close()
        if self.db is not None:
            self.db.close()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    initial_lib = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    win = SFXBrowserWindow(initial_library=initial_lib)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
