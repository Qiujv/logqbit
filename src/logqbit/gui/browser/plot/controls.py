"""Plot widget for stored log records."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QPalette,
)
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QFrame,
    QPushButton,
    QAbstractItemView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    pass

from logqbit.catalog import resolve_plot_columns


class _CompactTagDelegate(QStyledItemDelegate):
    """Tighten tag padding while retaining the active native Qt style."""

    def __init__(self, horizontal_padding: int, parent: QWidget) -> None:
        super().__init__(parent)
        self._horizontal_padding = horizontal_padding

    def paint(self, painter, option, index) -> None:
        display_option = QStyleOptionViewItem(option)
        self.initStyleOption(display_option, index)
        text = display_option.text
        display_option.text = ""
        style = (
            display_option.widget.style()
            if display_option.widget
            else QApplication.style()
        )
        style.drawControl(
            QStyle.CE_ItemViewItem,
            display_option,
            painter,
            display_option.widget,
        )

        color_role = (
            QPalette.HighlightedText
            if display_option.state & QStyle.State_Selected
            else QPalette.Text
        )
        painter.save()
        painter.setPen(display_option.palette.color(color_role))
        painter.drawText(
            display_option.rect.adjusted(
                self._horizontal_padding,
                0,
                -self._horizontal_padding,
                0,
            ),
            Qt.AlignCenter,
            text,
        )
        painter.restore()

    def sizeHint(self, option, index):  # noqa: N802
        display_option = QStyleOptionViewItem(option)
        self.initStyleOption(display_option, index)
        text_width = display_option.fontMetrics.horizontalAdvance(display_option.text)
        if display_option.text != TagBar._SEP:
            text_width = max(
                text_width,
                display_option.fontMetrics.horizontalAdvance("00"),
            )
        size = super().sizeHint(option, index)
        size.setWidth(text_width + self._horizontal_padding * 2)
        return size


# Keep TagBar sizing in a delegate, rather than a stylesheet, so native palettes
# remain responsive to light and dark theme changes.


class _TagListWidget(QListWidget):
    """Support a larger drop target for an empty axes section."""

    empty_axes_drop = Signal(object)

    def dropEvent(self, event) -> None:  # noqa: N802
        first = self.item(0)
        current = self.currentItem()
        if (
            event.source() is self
            and first is not None
            and first.text() == TagBar._SEP
            and current is not None
            and current.text() != TagBar._SEP
            and self.visualItemRect(first).contains(event.position().toPoint())
        ):
            self.empty_axes_drop.emit(current)
            event.setDropAction(Qt.CopyAction)
            event.accept()
            return
        super().dropEvent(event)

    def startDrag(self, supported_actions) -> None:  # noqa: N802
        try:
            super().startDrag(supported_actions)
        finally:
            self.clearSelection()


class _RoleList(QListWidget):
    """Native list with role-aware moves between the popup lists."""

    def __init__(self, role, panel):
        super().__init__(panel)
        self.role = role
        self.panel = panel
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setTextElideMode(Qt.ElideRight)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(role != "cols")
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.itemClicked.connect(self._clicked)

    def _clicked(self, item):
        self.panel.move_column(
            item.text(), self.role, "fields" if self.role == "cols" else "cols"
        )

    def dragEnterEvent(self, event):  # noqa: N802
        if isinstance(event.source(), _RoleList) and event.source().panel is self.panel:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):  # noqa: N802
        if isinstance(event.source(), _RoleList) and event.source().panel is self.panel:
            super().dragMoveEvent(event)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):  # noqa: N802
        source = event.source()
        if not isinstance(source, _RoleList) or source.panel is not self.panel:
            event.ignore()
            return
        item = source.currentItem()
        if item is None:
            event.ignore()
            return
        point = event.position().toPoint()
        target = self.itemAt(point)
        index = self.row(target) if target else self.count()
        if target and point.y() > self.visualItemRect(target).center().y():
            index += 1
        self.panel.move_column(item.text(), source.role, self.role, index)
        event.setDropAction(Qt.CopyAction)
        event.accept()


class _ColumnsPopup(QFrame):
    def __init__(self, owner):
        super().__init__(owner, Qt.Popup)
        self.owner = owner
        self.setFrameShape(QFrame.StyledPanel)
        self.setWindowOpacity(0.96)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(3)
        outer.addLayout(row)
        self.lists = {}
        for role in ("cols", "axes", "fields", "groupby"):
            column = QVBoxLayout()
            column.setSpacing(2)
            header = QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 0)
            header.addWidget(QLabel(role))
            if role == "groupby":
                header.addStretch()
                self.close_button = QToolButton()
                self.close_button.setArrowType(Qt.UpArrow)
                self.close_button.setFixedSize(owner.columns_button.size())
                self.close_button.setToolTip("Close plot column settings")
                self.close_button.clicked.connect(self.close)
                header.addWidget(self.close_button)
            column.addLayout(header)
            widget = _RoleList(role, self)
            self.lists[role] = widget
            column.addWidget(widget)
            row.addLayout(column, 1)
        self.save_button = QPushButton("Save")
        self.save_button.clicked.connect(owner.save_clicked.emit)
        outer.addWidget(self.save_button, alignment=Qt.AlignRight)

    def refresh(self):
        owner = self.owner
        roles = {"axes": owner.axes, "fields": owner.fields, "groupby": owner.groupby}
        used = set(sum(roles.values(), []))
        roles["cols"] = [name for name in owner._columns if name not in used]
        for role, widget in self.lists.items():
            widget.clear()
            for name in roles[role]:
                item = QListWidgetItem(name)
                item.setToolTip(name)
                widget.addItem(item)
        max_count = max((widget.count() for widget in self.lists.values()), default=0)
        sample = next(iter(self.lists.values()))
        row_height = max(sample.sizeHintForRow(0), sample.fontMetrics().height() + 4)
        list_height = min(190, max(2, max_count) * row_height + sample.frameWidth() * 2)
        for widget in self.lists.values():
            widget.setFixedHeight(list_height)
        self.save_button.setEnabled(owner.save_enabled)
        self.save_button.setToolTip(
            ""
            if owner.save_enabled
            else "Plot settings are temporary for multiple records"
        )

    def move_column(self, name, source, target, index=None):
        roles = {
            "axes": self.owner.axes,
            "fields": self.owner.fields,
            "groupby": self.owner.groupby,
        }
        if source == target == "cols":
            return
        if source != "cols":
            old_index = roles[source].index(name)
            roles[source].remove(name)
            if source == target and index is not None and old_index < index:
                index -= 1
        if target != "cols":
            values = roles[target]
            values.insert(len(values) if index is None else index, name)
        self.owner._apply_roles(roles["axes"], roles["fields"], roles["groupby"])

    def hideEvent(self, event):  # noqa: N802
        super().hideEvent(event)
        self.owner._list.show()
        self.owner._label.show()


class TagBar(QWidget):
    """Assign columns to plot roles by dragging between sections."""

    changed = Signal()
    save_clicked = Signal()

    _SEP = "|"
    _GRAY = QColor("#888888")
    _ITEM_SPACING = 2
    _ITEM_HORIZONTAL_PADDING = 2

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(self._ITEM_SPACING)
        self._label = QLabel("axes | fields:")
        layout.addWidget(self._label)

        self._list = _TagListWidget()
        self._list.setFlow(QListView.LeftToRight)
        self._list.setWrapping(False)
        self._list.setSpacing(self._ITEM_SPACING)
        self._list.setItemDelegate(
            _CompactTagDelegate(self._ITEM_HORIZONTAL_PADDING, self._list)
        )
        self._list.setDragDropMode(QListWidget.InternalMove)
        self._list.setDefaultDropAction(Qt.MoveAction)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list.setToolTip("Click to toggle field. Drag to reorder.")
        row_height = self._list.fontMetrics().height() + 4
        self._list.setFixedHeight(row_height + self._list.frameWidth() * 2)
        self._list.installEventFilter(self)
        self._list.setContextMenuPolicy(Qt.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._show_context_menu)
        self._list.itemClicked.connect(self._toggle_item_role)
        self._list.empty_axes_drop.connect(self._move_to_empty_axes)

        model = self._list.model()
        model.rowsInserted.connect(lambda *_: self._on_model_changed())
        model.rowsRemoved.connect(lambda *_: self._on_model_changed())
        model.rowsMoved.connect(lambda *_: self._on_model_changed())
        model.layoutChanged.connect(lambda: self._on_model_changed())

        self.save_enabled = True
        self._loading = False
        self._columns: tuple[str, ...] = ()
        self._groupby: list[str] = []
        layout.addWidget(self._list)
        for widget in (self._label, self._list):
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
        self.columns_button = QToolButton()
        self.columns_button.setArrowType(Qt.DownArrow)
        self.columns_button.setFixedSize(22, row_height + self._list.frameWidth() * 2)
        self.columns_button.setToolTip("Configure plot columns")
        self.columns_button.clicked.connect(self._show_columns)
        layout.addWidget(self.columns_button)
        self._popup = _ColumnsPopup(self)

    def _show_columns(self):
        self._popup.refresh()
        plot_view = self.parentWidget() or self
        position = plot_view.mapToGlobal(self.mapTo(plot_view, self.rect().topLeft()))
        position.setX(plot_view.mapToGlobal(plot_view.rect().topLeft()).x())
        self._popup.setFixedWidth(plot_view.width())
        self._popup.adjustSize()
        screen = QApplication.screenAt(position) or QApplication.primaryScreen()
        if screen:
            area = screen.availableGeometry()
            self._popup.setFixedWidth(min(plot_view.width(), area.width()))
            self._popup.adjustSize()
            position.setX(
                max(
                    area.left(),
                    min(position.x(), area.right() - self._popup.width() + 1),
                )
            )
            position.setY(
                max(
                    area.top(),
                    min(position.y(), area.bottom() - self._popup.height() + 1),
                )
            )
        self._label.hide()
        self._list.hide()
        self._popup.move(position)
        self._popup.show()

    def _apply_roles(self, axes, fields, groupby):
        self._groupby = list(groupby)
        used = set(axes) | set(fields) | set(groupby)
        ignored = [name for name in self._columns if name not in used]
        from logqbit.catalog import PlotColumns

        self._loading = True
        try:
            self._set_list_columns(
                PlotColumns(tuple(axes), tuple(fields), tuple(groupby), tuple(ignored))
            )
        finally:
            self._loading = False
        self._popup.refresh()
        self.changed.emit()

    def _on_model_changed(self) -> None:
        if self._loading:
            return
        self._list.clearSelection()
        axes, fields, _ = self._split()
        self._groupby = [
            name for name in self._groupby if name not in axes and name not in fields
        ]
        if self._popup.isVisible():
            self._popup.refresh()
        self._update_item_colors()
        self.changed.emit()

    def _move_to_empty_axes(self, item: QListWidgetItem) -> None:
        self._loading = True
        try:
            item = self._list.takeItem(self._list.row(item))
            self._list.insertItem(0, item)
        finally:
            self._loading = False
        self._on_model_changed()

    def _show_context_menu(self, pos) -> None:
        menu = QMenu(self)
        action = menu.addAction("Save", self.save_clicked.emit)
        action.setEnabled(self.save_enabled)
        if not self.save_enabled:
            action.setToolTip("Plot settings are temporary for multiple records")
        menu.exec(self._list.mapToGlobal(pos))

    def _toggle_item_role(self, item: QListWidgetItem) -> None:
        item_index = self._list.row(item)
        separators = [
            index
            for index in range(self._list.count())
            if self._list.item(index).text() == self._SEP
        ]
        if item.text() == self._SEP or len(separators) < 2:
            self._list.clearSelection()
            return
        if item_index < separators[0]:
            self._list.clearSelection()
            return

        was_field = separators[0] < item_index < separators[1]
        self._loading = True
        try:
            item = self._list.takeItem(item_index)
            separator_indices = [
                index
                for index in range(self._list.count())
                if self._list.item(index).text() == self._SEP
            ]
            second_separator = separator_indices[1]
            self._list.insertItem(
                second_separator + 1 if was_field else second_separator,
                item,
            )
        finally:
            self._loading = False
        self._list.clearSelection()
        self._on_model_changed()

    def eventFilter(self, obj, event):
        if obj is self._list and event.type() == QEvent.Wheel:
            bar = self._list.horizontalScrollBar()
            bar.setValue(bar.value() - event.angleDelta().y() // 2)
            return True
        return super().eventFilter(obj, event)

    def _make_sep(self) -> QListWidgetItem:
        item = QListWidgetItem(self._SEP)
        item.setForeground(self._GRAY)
        return item

    def _make_tag_item(self, name: str) -> QListWidgetItem:
        return QListWidgetItem(name)

    def _update_item_colors(self) -> None:
        separator_count = 0
        for index in range(self._list.count()):
            item = self._list.item(index)
            if item.text() == self._SEP:
                separator_count += 1
            elif separator_count >= 2:
                item.setForeground(self._GRAY)
            else:
                item.setData(Qt.ForegroundRole, None)

    def set_columns(
        self,
        columns: Sequence[str],
        plot_axes: Sequence[str],
        plot_fields: Sequence[str],
        plot_groupby: Sequence[str],
    ) -> None:
        resolved = resolve_plot_columns(
            columns,
            plot_axes,
            plot_fields,
            plot_groupby,
        )

        self._loading = True
        try:
            self._columns = tuple(dict.fromkeys(str(column) for column in columns))
            self._groupby = list(resolved.groupby)
            self._set_list_columns(resolved)
        finally:
            self._loading = False

    def _set_list_columns(self, resolved) -> None:
        self._list.clear()
        for name in resolved.axes:
            self._list.addItem(self._make_tag_item(name))
        self._list.addItem(self._make_sep())
        for name in resolved.fields:
            self._list.addItem(self._make_tag_item(name))
        self._list.addItem(self._make_sep())
        for name in resolved.ignored:
            item = self._make_tag_item(name)
            item.setForeground(self._GRAY)
            self._list.addItem(item)

    def _split(self) -> tuple[list[str], list[str], list[str]]:
        sections: list[list[str]] = []
        current: list[str] = []
        for index in range(self._list.count()):
            text = self._list.item(index).text()
            if text == self._SEP:
                sections.append(current)
                current = []
            else:
                current.append(text)
        sections.append(current)
        while len(sections) < 3:
            sections.append([])
        return sections[0], sections[1], sections[2]

    @property
    def axes(self) -> list[str]:
        return self._split()[0]

    @property
    def fields(self) -> list[str]:
        return self._split()[1]

    @property
    def groupby(self) -> list[str]:
        return list(self._groupby)
