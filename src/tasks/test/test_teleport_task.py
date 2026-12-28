from src.core.base_game_task import BaseGameTask
from src.core.base_mixin.map_mixin import MapLocalizationError, MapLockedError, MapUnavailableError, WaypointLockedError
from src.data.game_map import map_catalog
from src.gui.grouped_dropdown_editor import GroupedDropDownEditor
from src.icons import Icons


class TestTeleportTask(BaseGameTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "传送测试"
        self.description = "选择一个传送点，传送后显示实际地图、坐标和朝向。"
        self.icon = Icons.Test
        self.visible = self.debug

        self._destinations = {}
        groups = {}
        for area in map_catalog().values():
            for point in area.waypoints:
                key = f"{area.id}/{point.id}"
                self._destinations[key] = (area, point)
                groups.setdefault(area.name, []).append(key)

        self.default_config = {"目标传送点": next(iter(self._destinations), "")}
        self.config_type = {
            "目标传送点": {
                "type": "drop_down",
                "options": list(self._destinations),
                "editor_factory": GroupedDropDownEditor.from_form,
                "option_groups": groups,
                "option_labels": {key: point.name for key, (_, point) in self._destinations.items()},
            }
        }

    def run(self):
        destination = self._destinations.get(str(self.config.get("目标传送点", "")))
        if destination is None:
            raise ValueError(self.tr("请重新选择有效的目标传送点。"))

        area, point = destination
        name = self.tr(point.name)
        self.info_set("目标传送点", name)
        try:
            position = self.teleport_to(area.id, point.id)
        except MapLockedError as exc:
            raise MapLockedError(self.tr("地图「{area}」尚未解锁。").format(area=self.tr(area.name))) from exc
        except WaypointLockedError as exc:
            raise WaypointLockedError(self.tr("传送点「{point}」未解锁或仅支持追踪。").format(point=name)) from exc
        except MapLocalizationError as exc:
            raise MapLocalizationError(self.tr("无法确认地图或玩家位置。")) from exc
        except MapUnavailableError as exc:
            raise MapUnavailableError(self.tr("未能确认传送到「{point}」。").format(point=name)) from exc

        self.log_info(
            self.tr("已传送至「{point}」。当前地图为{area}，X={x:.2f}，Z={z:.2f}，朝向{heading:.0f}°。").format(
                point=name, area=self.tr(position.map_name), x=position.x, z=position.z, heading=position.heading_deg
            ),
            notify=True,
        )
