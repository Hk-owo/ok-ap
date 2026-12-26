"""One immutable GUI snapshot per update. Only the executor writes the track and report."""

import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.core.user_data import REPORTS_DIR
from src.data.game_map import map_catalog
from src.data.map_images import cached_map
from src.patrol.store import Patrol
from src.workshop.store import atomic_write

DONE = "#40e39c"
CURRENT = "#ffad39"
PENDING = "#c9e2ff"
DISABLED_LINE = "#6e8296"
DISABLED_DOT = "#9bb0c4"
PLAYER = "#12dfff"
SHINY = "#ffe04d"
SIGHTING = "#ff94da"
INK = "#112234"


@dataclass(frozen=True)
class Discovery:
    xz: tuple[float, float]
    source: str
    segment: int
    seconds: float
    area_id: int | None = None
    subroute: int = 0
    bearing: float | None = None  # Clockwise from map north at the original sighting.


@dataclass(frozen=True)
class Progress:
    plan: Patrol
    state: str
    segment: int | None
    completed: frozenset[int]
    position: tuple[float, float] | None
    discoveries: tuple[Discovery, ...]
    remaining: float | None
    report: Path | None = None
    error: str = ""
    subroute: int | None = None
    started: datetime | None = None
    finished: datetime | None = None
    disabled_subroutes: frozenset[int] = frozenset()
    blocked_segments: tuple[tuple[int, str], ...] = ()

    @property
    def active_subroute(self):
        if self.subroute is not None and 0 <= self.subroute < len(self.plan.subroutes):
            return self.subroute
        if self.segment is not None and 0 <= self.segment < len(self.plan.points):
            return self.plan.subroute_of(self.segment)[0]
        return None

    def position_on(self, area_id):
        return player_position(self.plan, self, area_id)


def _marker_offset(x, y):
    # Detector coordinates are the right ear in a 960x540 view. The HUD registration
    # uses a 137px square centered at (145,123) in a 1920x1080 client.
    return 2 * (x - 2.6) - 145, 2 * (y + 1.3) - 123


def marker_bearing(x, y):
    dx, dy = _marker_offset(x, y)
    return math.degrees(math.atan2(dx, -dy)) % 360


def marker_position(locator, x, y):
    dx, dy = _marker_offset(x, y)
    # Distant badges stay pinned at the rim. On a flight past one target the
    # rounded ear coordinates give radii of 65 to 69 px even as the player moves.
    # Leave room for box jitter and refine the sighting only once it moves inward.
    if math.hypot(dx, dy) >= 63 or not locator.scale:
        return locator.position, "sighting"
    projection = locator.area.projection
    px, py = projection.world_to_pixel(*locator.position)
    scale = locator.scale / locator.ratio
    x, y = px + dx * scale, py + dy * scale
    if not (0 <= x < projection.width and 0 <= y < projection.height):
        return locator.position, "sighting"
    return projection.pixel_to_world(x, y), "minimap"


class Discoveries:
    def __init__(self):
        self.items = []
        self.last_seen = {}
        self.last_bearing = {}

    def add(self, xz, source, segment, seconds, *, area_id=None, subroute=0, bearing=None, matched=None):
        """Each view may match a discovery once per scan. Both views can share it."""
        nearest = None
        for index, item in enumerate(self.items):
            if item.area_id != area_id or (matched is not None and index in matched):
                continue
            distance = math.dist(item.xz, xz)
            recent = seconds - self.last_seen[index] < 4
            if item.source == source == "minimap":
                match = distance <= 7
            elif item.source == source:
                match = distance <= 10 or recent
            else:
                match = recent and distance < 65
            if not match:
                continue
            # Two pins can share a player position and later move within the
            # same 7 m radius. Follow their directions through both transitions.
            angle = math.inf
            if bearing is not None and index in self.last_bearing:
                angle = abs(math.remainder(bearing - self.last_bearing[index], 360))
            rank = (angle, distance)
            if nearest is None or rank < nearest[0]:
                nearest = rank, index
        index = len(self.items) if nearest is None else nearest[1]
        if matched is not None:
            matched.add(index)
        if bearing is not None:
            self.last_bearing[index] = bearing
        self.last_seen[index] = seconds
        found = Discovery(
            tuple(xz), source, segment, round(seconds, 2), area_id, subroute, bearing if source == "sighting" else None
        )
        if nearest is None:
            self.items.append(found)
            return found
        if source == "minimap" and self.items[index].source == "sighting":
            self.items[index] = found
            return found
        return None


def discovery_markers(discoveries, area_id):
    """Show all report numbers when several sightings share the player's position."""
    markers = {}
    for number, item in enumerate(discoveries, 1):
        if item.area_id in (None, area_id):
            markers.setdefault((item.xz, item.source), []).append(number)
    return markers


def terrain(area):
    with Image.open(area.reference) as reference:
        return ImageOps.colorize(reference.convert("L"), "#142d40", "#e7e8bb", "#587d6a")


def player_position(plan, progress, area_id):
    """Resolve the player's map from the run, independently of the editor selection."""
    if not progress or progress.position is None:
        return None
    sub_index = progress.active_subroute or 0
    return progress.position if plan.subroutes[sub_index].area_id == area_id else None


def area_map_image(plan, area_id, *, progress=None, tracks=(), size=(1920, 1080)):
    """Render all subroutes, tracks and discoveries belonging to one map area."""
    area = map_catalog()[area_id]
    projection = area.projection
    discoveries = progress.discoveries if progress else ()
    area_subs = []
    offset = 0
    for sub_index, sub in enumerate(plan.subroutes):
        if sub.area_id == area_id:
            area_subs.append((sub_index, offset, sub))
        offset += len(sub.points)
    area_tracks = [pts for a_id, pts in tracks if a_id == area_id and pts]
    area_discoveries = discovery_markers(discoveries, area_id)
    extent = [
        *(pt for _, _, sub in area_subs for pt in sub.path),
        *(pt for pts in area_tracks for pt in pts),
        *(xz for xz, _ in area_discoveries),
    ]
    position = player_position(plan, progress, area_id)
    if position is not None:
        extent.append(position)
    xs, ys = zip(*(projection.world_to_pixel(*p) for p in extent), strict=True)
    width, height = size
    margin_x = min(140, max(48, width // 6))
    margin_y = min(140, max(48, height // 5))
    scale = max(
        (max(xs) - min(xs)) / max(1, width - margin_x),
        (max(ys) - min(ys)) / max(1, height - margin_y),
        45 * projection.scale / height,
    )
    left = (min(xs) + max(xs) - width * scale) / 2
    top = (min(ys) + max(ys) - height * scale) / 2

    def screen(xz):
        x, y = projection.world_to_pixel(*xz)
        return round((x - left) / scale), round((y - top) / scale)

    base = cached_map(area) or terrain(area)
    sx, sy = base.width / projection.width, base.height / projection.height
    image = base.transform(
        size,
        Image.Transform.AFFINE,
        (sx * scale, 0, sx * left, 0, sy * scale, sy * top),
        Image.Resampling.BICUBIC,
        fillcolor=INK,
    )
    draw = ImageDraw.Draw(image)
    k = max(0.55, min(1.0, width / 1920, height / 1080))
    font = ImageFont.load_default(size=max(12, round(22 * k)))
    outline_w = max(5, round(10 * k))
    line_w = max(3, round(6 * k))
    dot_r = max(11, round(18 * k))
    track_w = max(2, round(3 * k))
    multi = len(plan.subroutes) > 1
    for sub_index, base_offset, sub in area_subs:
        coords = list(map(screen, sub.path))
        sub_disabled = bool(progress and sub_index in progress.disabled_subroutes)
        for local_i, end in enumerate(coords[1:]):
            global_i = base_offset + local_i
            color = DISABLED_LINE if sub_disabled else PENDING
            if progress:
                if global_i in progress.completed:
                    color = DONE
                elif global_i == progress.segment:
                    color = CURRENT
            draw.line([coords[local_i], end], INK, width=outline_w)
            draw.line([coords[local_i], end], color, width=line_w)
    for pts in area_tracks:
        if len(pts) > 1:
            draw.line(list(map(screen, pts)), PLAYER, width=track_w)
    for sub_index, base_offset, sub in area_subs:
        coords = list(map(screen, sub.path))
        start_label = f"S{sub_index + 1}" if multi else "S"
        disabled_in_report = bool(progress and sub_index in progress.disabled_subroutes)
        draw.circle(coords[0], dot_r, fill=DISABLED_DOT if disabled_in_report else DONE, outline=INK, width=2)
        draw.text(coords[0], start_label, font=font, anchor="mm", fill=INK)
        for local_i, xy in enumerate(coords[1:]):
            draw.circle(xy, dot_r, fill=DISABLED_DOT if disabled_in_report else "white", outline=INK, width=2)
            draw.text(xy, str(base_offset + local_i + 1), font=font, anchor="mm", fill=INK)
    if position is not None:
        draw.circle(screen(position), max(5, round(8 * k)), fill=PLAYER, outline=INK, width=2)
    outer_r, inner_r = max(12, round(21 * k)), max(6, round(10 * k))
    label_offset = max(11, round(18 * k))
    for (xz, source), numbers in area_discoveries.items():
        x, y = screen(xz)
        color = SHINY if source == "minimap" else SIGHTING
        star = []
        for j in range(10):
            radius = outer_r if j % 2 == 0 else inner_r
            star.append((x + math.sin(j * math.pi / 5) * radius, y - math.cos(j * math.pi / 5) * radius))
        draw.polygon(star, fill=color, outline=INK, width=2)
        label = ", ".join(map(str, numbers))
        draw.text((x + label_offset, y - label_offset), label, font=font, fill=color, stroke_width=3, stroke_fill=INK)
    return image


def map_image(plan, *, progress=None, track=(), tracks=None, size=(1920, 1080)):
    """Fit the plan, actual flight and numbered discoveries in one portable map."""
    all_tracks = list(tracks) if tracks is not None else ([(plan.area_id, list(track))] if track else [])
    areas = plan.areas
    if len(areas) == 1:
        return area_map_image(plan, areas[0], progress=progress, tracks=all_tracks, size=size)
    cols = math.ceil(math.sqrt(len(areas)))
    rows = math.ceil(len(areas) / cols)
    gap = 4
    width, height = size
    tile_w = (width - gap * (cols - 1)) // cols
    tile_h = (height - gap * (rows - 1)) // rows
    canvas = Image.new("RGB", size, INK)
    for index, area_id in enumerate(areas):
        row, col = divmod(index, cols)
        tile = area_map_image(plan, area_id, progress=progress, tracks=all_tracks, size=(tile_w, tile_h))
        canvas.paste(tile, (col * (tile_w + gap), row * (tile_h + gap)))
    return canvas


def save_report(progress, started, seconds, track, *, tracks=None, root=REPORTS_DIR / "patrol", finished=None):
    folder = root / f"{started:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    all_tracks = list(tracks) if tracks is not None else ([(progress.plan.area_id, list(track))] if track else [])
    finished = datetime.now().astimezone() if finished is None else finished
    doc = {
        "patrol": progress.plan.document(),
        "started": started.isoformat(),
        "finished": finished.isoformat(),
        "active_seconds": round(seconds, 2),
        "status": progress.state,
        "error": progress.error,
        "position": progress.position,
        "completed_segments": [i + 1 for i in sorted(progress.completed)],
        "current_segment": None if progress.segment is None else progress.segment + 1,
        "subroute": None if progress.subroute is None else progress.subroute + 1,
        "discoveries": [asdict(d) for d in progress.discoveries],
        "track": track,
        "map": "map.png",
    }
    if tracks is not None and len(progress.plan.subroutes) > 1:
        doc["tracks"] = [{"area": area_id, "points": pts} for area_id, pts in all_tracks]
    if progress.disabled_subroutes:
        doc["disabled_subroutes"] = [i + 1 for i in sorted(progress.disabled_subroutes)]
    if progress.blocked_segments:
        doc["blocked_segments"] = [{"segment": i + 1, "message": msg} for i, msg in progress.blocked_segments]
    output = BytesIO()
    map_image(progress.plan, progress=progress, tracks=all_tracks).save(output, format="PNG")
    atomic_write(folder / "map.png", output.getvalue())
    if len(progress.plan.areas) > 1:
        maps = {}
        for area_id in progress.plan.areas:
            name = f"map_{area_id}.png"
            buf = BytesIO()
            area_map_image(progress.plan, area_id, progress=progress, tracks=all_tracks).save(buf, format="PNG")
            atomic_write(folder / name, buf.getvalue())
            maps[str(area_id)] = name
        doc["maps"] = maps
    atomic_write(folder / "report.json", json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False).encode())
    return folder


REPORT_STATES = frozenset(("starting", "running", "completed", "yielded", "stopped", "failed"))


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _report_time(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Invalid patrol report time")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Invalid patrol report time") from exc


def _report_discovery(row, plan):
    if not isinstance(row, dict) or not _finite(row.get("seconds")) or row["seconds"] < 0:
        raise ValueError("Invalid patrol report discovery")
    xz = row.get("xz")
    source = row.get("source")
    segment = row.get("segment")
    area_id = row.get("area_id")
    subroute = row.get("subroute", 0)
    bearing = row.get("bearing")
    if (
        not isinstance(xz, (list, tuple))
        or len(xz) != 2
        or not all(_finite(v) for v in xz)
        or source not in ("minimap", "sighting")
        or type(segment) is not int
        or not 0 <= segment <= len(plan.points)
        or (area_id is not None and (type(area_id) is not int or area_id not in map_catalog()))
        or type(subroute) is not int
        or not 0 <= subroute <= len(plan.subroutes)
        or (bearing is not None and not _finite(bearing))
    ):
        raise ValueError("Invalid patrol report discovery")
    return Discovery(tuple(xz), source, segment, row["seconds"], area_id, subroute, bearing)


def load_report(folder):
    """Rebuild the display snapshot from one saved report without resuming it."""
    folder = Path(folder)
    doc = json.loads((folder / "report.json").read_bytes())
    if not isinstance(doc, dict):
        raise ValueError("Invalid patrol report")
    plan = Patrol.parse(folder, json.dumps(doc.get("patrol"), ensure_ascii=False))
    state = doc.get("status")
    error = doc.get("error", "")
    if state not in REPORT_STATES or not isinstance(error, str):
        raise ValueError("Invalid patrol report state")
    segment = doc.get("current_segment")
    if segment is not None:
        if type(segment) is not int or not 1 <= segment <= len(plan.points):
            raise ValueError("Invalid patrol report segment")
        segment -= 1
    completed = doc.get("completed_segments", [])
    if not isinstance(completed, list) or not all(type(i) is int and 1 <= i <= len(plan.points) for i in completed):
        raise ValueError("Invalid patrol report completed segments")
    position = doc.get("position")
    if position is not None:
        if not isinstance(position, (list, tuple)) or len(position) != 2 or not all(_finite(v) for v in position):
            raise ValueError("Invalid patrol report position")
        position = tuple(position)
    rows = doc.get("discoveries", [])
    if not isinstance(rows, list):
        raise ValueError("Invalid patrol report discoveries")
    discoveries = tuple(_report_discovery(row, plan) for row in rows)
    subroute = doc.get("subroute")
    if subroute is None:
        point_index = segment
        if point_index is None and completed:
            point_index = max(completed) - 1
        if point_index is not None:
            subroute = plan.subroute_of(point_index)[0] + 1
    if subroute is not None and (type(subroute) is not int or not 1 <= subroute <= len(plan.subroutes)):
        raise ValueError("Invalid patrol report subroute")
    raw_disabled = doc.get("disabled_subroutes", [])
    if not isinstance(raw_disabled, list) or not all(
        type(i) is int and 1 <= i <= len(plan.subroutes) for i in raw_disabled
    ):
        raise ValueError("Invalid patrol report disabled subroutes")
    blocked = doc.get("blocked_segments", [])
    if not isinstance(blocked, list) or not all(
        isinstance(row, dict)
        and type(row.get("segment")) is int
        and 1 <= row["segment"] <= len(plan.points)
        and isinstance(row.get("message"), str)
        for row in blocked
    ):
        raise ValueError("Invalid patrol report blocked segments")
    return Progress(
        plan,
        state,
        segment,
        frozenset(i - 1 for i in completed),
        position,
        discoveries,
        None,
        folder,
        error,
        None if subroute is None else subroute - 1,
        _report_time(doc.get("started")),
        _report_time(doc.get("finished")),
        frozenset(i - 1 for i in raw_disabled),
        tuple((row["segment"] - 1, row["message"]) for row in blocked),
    )


@lru_cache(maxsize=512)
def _cached_report(folder, modified_ns, size):
    """Cache display snapshots, never tracks. File changes invalidate the entry."""
    return load_report(folder)


def _report_order(report, folder, stat):
    started = report.started
    if started is None:
        try:
            started = datetime.strptime(folder.name[:15], "%Y%m%d-%H%M%S")
        except ValueError:
            started = report.finished or datetime.fromtimestamp(stat.st_mtime, UTC)
    return started.astimezone(UTC), (report.finished or started).astimezone(UTC), stat.st_mtime_ns


def latest_report(plan, root=None):
    """Return the newest saved report whose plan still matches, or None."""
    root = Path(root) if root is not None else REPORTS_DIR / "patrol"
    try:
        folders = list(root.iterdir())
    except OSError:
        return None
    latest = order = None
    for folder in folders:
        try:
            stat = (folder / "report.json").stat()
            report = _cached_report(folder.absolute(), stat.st_mtime_ns, stat.st_size)
            if replace(report.plan, directory=plan.directory) != plan:
                continue
            rank = _report_order(report, folder, stat)
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            continue
        if order is None or rank > order:
            latest = replace(report, plan=plan, report=folder)
            order = rank
    return latest
