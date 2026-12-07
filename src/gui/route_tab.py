from concurrent.futures import CancelledError
from typing import cast

from ok import Icon, TaskDisabledException
from ok.core.events import communicate
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.inputs import ComboBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.tasks.tasks_page import start_pending, start_task, stop_task
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QEvent, QObject, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLineEdit, QListWidget

from src.data.game_map import map_catalog
from src.interaction.mouse import active_and_send_mouse_delta
from src.route.base_scheduler import RoutePause
from src.route.registry import route_labels
from src.route.store import DisconnectedSegment, route_store
from src.route.task import RecordingControl, TaskEventBus
from src.tasks.onetime.run_route_task import RunRouteTask


class _RouteSignals(QObject):
    progress = Signal(str, str)
    finished = Signal(object, object)


class _NewRouteDialog(Dialog):
    def __init__(self, page):
        super().__init__(page, page.tr("新建路线"), page.tr("请先在游戏中站到起始传送点旁。"),
                         ok_text=page.tr("创建路线"), cancel_text=page.tr("取消"))
        self.name_edit = QLineEdit()
        self.name_edit.setAccessibleName(page.tr("路线名称"))
        self.body.addWidget(Label(page.tr("路线名称")))
        self.body.addWidget(self.name_edit)
        self.route_type = ComboBox()
        self.route_type.setAccessibleName(page.tr("路线类型"))
        for key, spec in page.route_task.new_route_types.items():
            self.route_type.addItem(page.tr(spec["name"]), key)
        self.body.addWidget(Label(page.tr("路线类型")))
        self.body.addWidget(self.route_type)
        self.ok_button.setEnabled(False)
        self.name_edit.textChanged.connect(lambda: self.ok_button.setEnabled(self.validate()))
        self.name_edit.returnPressed.connect(self.accept)

    def validate(self):
        return bool(self.name_edit.text().strip() and self.route_type.currentData())


class RouteTab(CustomTab):
    name = "路线管理"
    icon = Icon.GAME
    add_after_default_tabs = False

    def __init__(self, store=route_store):
        super().__init__()
        self.store = store
        self.route = self.job = self.control = None
        self.type_labels = {}
        self.phase = "idle"
        self.signals = _RouteSignals()
        self.signals.progress.connect(self._progress)
        self.signals.finished.connect(self._finished)
        row = QHBoxLayout()
        row.addWidget(Label(self.tr("路线"), "subtitle"))
        self.routes = ComboBox()
        self.routes.setAccessibleName(self.tr("路线"))
        self.routes.currentIndexChanged.connect(self._select)
        row.addWidget(self.routes, 1)
        self.new = Button(self.tr("新建路线"))
        self.new.clicked.connect(self._new)
        row.addWidget(self.new)
        self.share = Button(self.tr("分享"))
        self.share.clicked.connect(self._share)
        row.addWidget(self.share)
        self.run_button = Button(self.tr("运行路线"), variant="primary")
        self.run_button.setToolTip(self.tr("仅运行所选路线一次。多路线和循环请在「运行路线」任务中设置。"))
        self.run_button.clicked.connect(self._run_route)
        row.addWidget(self.run_button)
        self.addLayout(row)
        details = QHBoxLayout()
        self.route_type = ComboBox()
        self.route_type.setAccessibleName(self.tr("路线类型"))
        self.route_type.activated.connect(self._change_type)
        details.addWidget(self.route_type)
        self.origin = Label("", "secondary", word_wrap=True)
        self.origin.setTextFormat(Qt.TextFormat.PlainText)
        details.addWidget(self.origin, 1)
        self.addLayout(details)
        self.config_error = Label("", "secondary", word_wrap=True)
        self.config_error.setTextFormat(Qt.TextFormat.PlainText)
        self.config_error.hide()
        self.add_widget(self.config_error)
        self.add_widget(Label(self.tr("站在起始传送点或上一点，点击「录制下一段」。保存时的角色坐标就是新终点。"),
                              "secondary", word_wrap=True))
        self.segments = QListWidget()
        self.segments.setAccessibleName(self.tr("途径点"))
        self.segments.currentRowChanged.connect(self._buttons)
        self.add_widget(self.segments)
        line = QHBoxLayout()
        self.append = Button(self.tr("录制下一段"))
        self.redo = Button(self.tr("重录所选段"))
        self.preview = Button(self.tr("回放所选段"))
        self.append.clicked.connect(lambda: self.route is not None and self._record(len(self.route.points)))
        self.redo.clicked.connect(lambda: self._record(self.segments.currentRow()))
        self.preview.clicked.connect(self._preview)
        for button in (self.append, self.redo, self.preview):
            line.addWidget(button)
        line.addStretch()
        self.open_folder = Button(self.tr("打开路线目录"))
        self.open_folder.clicked.connect(self._open_folder)
        line.addWidget(self.open_folder)
        self.delete = Button(self.tr("删除路线"))
        self.delete.clicked.connect(self._delete_route)
        line.addWidget(self.delete)
        self.addLayout(line)
        self.add_widget(Label(self.tr("录制、回放和运行会执行路线目录中的 meta.py，请仅使用可信路线。"),
                              "secondary", word_wrap=True))
        controls = QHBoxLayout()
        self.save = Button(self.tr("结束并保存"), variant="primary")
        self.cancel = Button(self.tr("取消"))
        self.save.clicked.connect(self._save_recording)
        self.cancel.clicked.connect(self._cancel)
        for button in (self.save, self.cancel):
            controls.addWidget(button)
        controls.addStretch()
        self.addLayout(controls)
        self.message = Label("", "secondary", word_wrap=True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.add_widget(self.message)
        self.vBoxLayout.addStretch()
        self._buttons()

    @property
    def route_task(self):
        return self.get_task(RunRouteTask) if self.executor else None

    def _busy(self, task):
        executor = self.executor
        return task is not None and (
            task.enabled or (executor is not None and executor.current_task is task) or start_pending(task)
        )

    def _running_selection(self, task):
        if not self.route or not self._busy(task):
            return False
        queue = task.config.get(task.route_config_key)
        key = task.running_route_key or task.single_route_key or (queue and queue[0])
        return key == self.route.directory.name

    def _refresh(self, selected=None, index=None):
        selected = selected or self.routes.currentData()
        self.routes.blockSignals(True)
        try:
            self.routes.clear()
            for key in self.store.folders():
                try:
                    route = self.store.load(key)
                    self.routes.addItem(route.name, key)
                except (OSError, ValueError, KeyError) as exc:
                    self.message.setText(str(exc))
            if self.routes.count():
                self.routes.setCurrentIndex(max(0, self.routes.findData(selected)))
        finally:
            self.routes.blockSignals(False)
        self._select()
        if index is not None and 0 <= index < self.segments.count():
            self.segments.setCurrentRow(index)

    def showEvent(self, event):
        super().showEvent(event)
        cast(TaskEventBus, communicate).task.connect(self._buttons)
        if self.job is None:
            self._refresh()

    def hideEvent(self, event):
        cast(TaskEventBus, communicate).task.disconnect(self._buttons)
        super().hideEvent(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        # Returning from an external editor should pick up new types and syntax fixes.
        if (event.type() == QEvent.Type.ActivationChange and self.isVisible() and self.isActiveWindow()
                and self.route and self.phase == "idle"):
            self._show_types()
            self._buttons()

    def _show_types(self):
        self.type_labels = {}
        self.config_error.hide()
        self.origin.clear()
        self.route_type.clear()
        self.route_type.hide()
        route = self.route
        if not route:
            return
        try:
            self.type_labels = route_labels(route)
        except (OSError, ValueError, SyntaxError) as exc:
            self.config_error.setText(self.tr("无法加载 {path}。请检查路线配置。{error}").format(
                path=route.meta_file, error=exc))
            self.config_error.show()

        waypoint = map_catalog()[route.area_id].waypoint(route.waypoint_id)
        x, z = route.origin
        label = self.tr("初始传送点 · {name}").format(name=self.tr(waypoint.name))
        name = self.type_labels.get(route.type_id)
        if name and len(self.type_labels) == 1:
            label = f"{self.tr(name)} · {label}"
        elif self.type_labels:
            for type_id, entry in self.type_labels.items():
                self.route_type.addItem(self.tr(entry), type_id)
            self.route_type.setCurrentIndex(self.route_type.findData(route.type_id))
            self.route_type.show()
            if not name:
                kind = self.tr("暂不支持此路线类型（{type}）").format(type=route.type_id)
                label = f"{kind} · {label}"
        self.origin.setText(f"{label} ({x:.1f}, {z:.1f})")

    def _select(self):
        self.route = None
        self.segments.clear()
        key = self.routes.currentData()
        if key:
            try:
                self.route = route = self.store.load(key)
                for number, point in enumerate(route.points, 1):
                    x, z = point.xz
                    self.segments.addItem(self.tr("途径点 {number}（{x:.1f}, {z:.1f}）")
                                          .format(number=number, x=x, z=z))
            except (OSError, ValueError, KeyError) as exc:
                self.message.setText(str(exc))
        self._show_types()
        if self.segments.count():
            self.segments.setCurrentRow(self.segments.count()-1)
        self._buttons()

    def _change_type(self, index):
        type_id = self.route_type.itemData(index)
        if not self.route or type_id == self.route.type_id:
            return
        if self.phase != "idle" or self._busy(self.route_task) or type_id not in self.type_labels:
            self.route_type.setCurrentIndex(self.route_type.findData(self.route.type_id))
            return
        try:
            self.route = self.store.set_type(self.route, type_id)
            self.message.setText(self.tr("已保存路线。"))
            self._show_types()
            self._buttons()
        except (OSError, ValueError, KeyError) as exc:
            self.message.setText(str(exc))
            self._refresh(index=self.segments.currentRow())

    def _buttons(self, *_):
        idle = self.phase == "idle"
        task = self.route_task
        busy = self._busy(task)
        running = self._running_selection(task)
        available = idle and not busy and task is not None
        editable = available and self.route is not None and self.route.type_id in self.type_labels
        selected = self.segments.currentRow() >= 0
        self.new.setEnabled(available and bool(task.new_route_types))
        self.share.setEnabled(idle and not busy and self.route is not None)
        self.route_type.setEnabled(available and bool(self.type_labels))
        self.open_folder.setEnabled(self.route is not None)
        self.run_button.setText(self.tr("停止路线") if running else self.tr("运行路线"))
        self.run_button.setEnabled((idle and running) or (editable and bool(self.route.points)))
        self.delete.setEnabled(idle and not busy and self.route is not None)
        self.routes.setEnabled(idle)
        self.segments.setEnabled(idle)
        self.append.setEnabled(editable)
        self.redo.setEnabled(editable and selected)
        self.preview.setEnabled(editable and selected)
        self.save.setVisible(self.phase == "recording")
        self.cancel.setVisible(not idle)

    def _share(self):
        from src.gui.workshop_tab import share_work

        if self.route is None:
            return
        share_work(self, self.route.directory, "route")

    def _run_route(self):
        task = self.route_task
        executor = self.executor
        if not task or not executor or not self.route or not self.route.points or self.job is not None:
            return
        key = self.route.directory.name
        # The scheduler finishes any in-progress trigger check before starting the route.
        if self._running_selection(task):
            stop_task(task)
        elif (self._busy(task) or executor.current_job or executor.exclusive_owner
              or executor.current_task in executor.onetime_tasks):
            self.message.setText(self.tr("请先停止正在运行的任务。"))
        elif self.route.type_id in self.type_labels:
            self.message.clear()
            task.single_route_key = key

            # Launch can be cancelled or fail while this tab is hidden. Drop the
            # override before the next ordinary start, even if run() was never called.
            def clear_request(changed):
                if changed is not task:
                    return
                if not task.single_route_key or (not task.enabled and not start_pending(task)):
                    task.single_route_key = None
                    cast(TaskEventBus, communicate).task.disconnect(clear_request)

            cast(TaskEventBus, communicate).task.connect(clear_request)
            try:
                start_task(task, self)
            finally:
                clear_request(task)
        self._buttons()

    def _open_folder(self):
        if self.route:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.route.directory.resolve())))

    def _delete_route(self):
        route = self.route
        if route is None or self.job is not None:
            return
        key = route.directory.name
        dialog = Dialog(self, self.tr("删除路线"), self.tr("将「{name}」和已录制的全部路段移到回收站？").format(name=route.name),
                        ok_text=self.tr("删除路线"), cancel_text=self.tr("取消"), danger=True)
        try:
            if not dialog.exec():
                return
        finally:
            dialog.deleteLater()
        task = self.route_task
        if self._busy(task):
            self.message.setText(self.tr("请先停止正在运行的任务。"))
            return
        try:
            self.store.delete(key)
            if task:
                queue = task.config.get(task.route_config_key, [])
                if key in queue:
                    task.config[task.route_config_key] = [item for item in queue if item != key]
        except (OSError, ValueError) as exc:
            self.message.setText(self.tr("删除路线失败。{error}").format(error=exc))
            return
        self._refresh()
        self.message.setText(self.tr("已将「{name}」移到回收站。").format(name=route.name))

    @Slot(str, str)
    def _progress(self, phase, text):
        self.phase = phase
        self.message.setText(text)
        self._buttons()

    def _return_to_editor(self):
        window = self.window()
        bring_to_front = getattr(window, "bring_to_front", None)
        if self.isVisible() and callable(bring_to_front) and self.executor:
            game = getattr(self.executor.device_manager, "hwnd_window", None)
            if game and game.is_foreground():
                bring_to_front()
                if game.is_foreground() and not active_and_send_mouse_delta(int(window.winId()), only_activate=True):
                    QApplication.alert(window)

    def _launch(self, action, text):
        if self.job is not None:
            return
        if self.executor is None or getattr(self.executor.device_manager, "capture_method", None) is None:
            self.message.setText(self.tr("请先连接游戏窗口，再截图。"))
            return
        task = self.route_task
        if task is None:
            return
        if self._busy(task) or self.executor.current_task or self.executor.current_job or self.executor.exclusive_owner:
            self.message.setText(self.tr("请先停止正在运行的任务。"))
            return
        control = self.control = RecordingControl()
        signals = self.signals
        self.destroyed.connect(control.cancel.set)

        def work():
            return action(task, control)

        try:
            self._progress("working", text)
            self.job = self.executor.submit(work, name="Route editor")
            self.job.future.add_done_callback(lambda f: RouteTab._done(f, signals))
        except Exception as exc:
            self._finished(None, exc)

    @staticmethod
    def _done(future, signals):
        try:
            result = future.result()
        except Exception as exc:
            signals.finished.emit(None, exc)
        else:
            signals.finished.emit(result, None)

    @Slot(object, object)
    def _finished(self, result, error):
        if self.control:
            self.destroyed.disconnect(self.control.cancel.set)
        self.job = self.control = None
        if isinstance(error, RoutePause):
            text = str(error)
        elif isinstance(error, (TaskDisabledException, CancelledError)):
            text = self.tr("已取消。")
        elif isinstance(error, DisconnectedSegment):
            text = self.tr("新终点离下一段起点太远，已保留原路段。请在下一段起点附近结束录制。")
        elif error:
            text = str(error)
        elif result and not result.points:
            text = self.tr("路线已创建，可点击「录制下一段」。")
        elif result:
            text = self.tr("已保存路线。")
        else:
            text = self.tr("已到达本段终点。")
        self._progress("idle", text)
        index = self.segments.currentRow()
        if result and self.route and len(result.points) > len(self.route.points):
            index = len(result.points)-1
        self._refresh(result.directory.name if result else None, index)
        if not isinstance(error, RoutePause):
            self._return_to_editor()

    def _new(self):
        dialog = _NewRouteDialog(self)
        try:
            if not dialog.exec():
                return
            name = dialog.name_edit.text().strip()
            type_id = dialog.route_type.currentData()
        finally:
            dialog.deleteLater()
        self._launch(lambda task, control: task.create_route(name, type_id, self.store, control=control),
                     self.tr("正在读取初始传送点…"))

    def _record(self, index):
        route = self.route
        self._launch(lambda task, control: task.edit_segment(route, index, control, self.signals.progress.emit, self.store),
                     self.tr("正在确认录制起点…"))

    def _preview(self):
        index, route = self.segments.currentRow(), self.route
        self._launch(lambda task, control: task.preview_segment(route, index, control=control),
                     self.tr("正在确认起点并回放…"))

    def _save_recording(self):
        if self.control is not None:
            self.control.save.set()
        self.save.hide()

    def _cancel(self):
        if self.job and self.control:
            self.control.cancel.set()
            self.job.cancel()
