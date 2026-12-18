"""Select the planned ingredients and observe new production slots without collecting them."""

from dataclasses import dataclass, replace

from src.data.feature_list import FeatureList
from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES, output_ids
from src.home.planner import PARTICLES, Batch
from src.home.production import (
    QUEUE_CAPACITY,
    QUEUE_SLOT_CENTERS,
    ProductionPanel,
    apply_material_choice,
    open_material_picker,
)
from src.home.reading import HomeReadError, ratio, recognize
from src.image.home_items import detail_area, item_score, reference_frame
from src.image.home_recipes import ingredient_grade, material_choice_info, product_grade

MATERIAL_CENTERS = ((1298, 361), (1349, 466), (1492, 495), (1612, 484))


@dataclass(frozen=True, slots=True)
class Running:
    batch: Batch
    slot: int
    started: float


class Workshop:
    def __init__(self, panel: ProductionPanel):
        self.panel = panel
        self.task = panel.task
        self.building = panel.building

    def _picker(self, recipe, index=0):
        return open_material_picker(self.panel, recipe, MATERIAL_CENTERS[index])

    def _select(self, x, recipe, icon=None):
        def valid(frame, column):
            return icon is None or item_score(detail_area(frame, (column, 420, 102)), icon) >= 0.62

        return apply_material_choice(self.panel, recipe, x, valid=valid)

    @staticmethod
    def _wood_matches(frame, item):
        return item_score(detail_area(frame, (1298, 361, 66)), BACKPACK_ITEMS[item].icon) > 0.65

    def _choose_wood(self, frame, job):
        item = job.inputs[0][0]
        if self._wood_matches(frame, item):
            return
        picker = self._picker(job.recipe)
        for x in (879, 1027):
            if item_score(detail_area(picker, (x, 420, 102)), BACKPACK_ITEMS[item].icon) >= 0.7:
                self._select(x, job.recipe, BACKPACK_ITEMS[item].icon)
                return
        raise HomeReadError(f"Wood option not found: {item}")

    def _particle_page(self, frame, columns):
        image = reference_frame(frame)
        amounts = recognize(self.task, [image[477:502, x - 51 : x + 51] for x in columns])
        result = []
        for x, text in zip(columns, amounts, strict=True):
            pair = ratio(text)
            if not pair or not pair[0].isdecimal() or pair[1] != 1:
                raise HomeReadError(f"Unreadable particle count: {text!r}")
            result.append((int(pair[0]), x))
        return result

    @staticmethod
    def _options_aligned(frame, columns):
        # 数量条两侧是纸面。检查五张完整卡片，避免把弹窗淡入或滑动中的图标变化当作到达末页。
        band = reference_frame(frame)[478:482, :, :3]
        return all(
            band[:, x - 48 : x + 48].mean() < 160
            and band[:, x - 69 : x - 63].mean() > 175
            and band[:, x + 63 : x + 69].mean() > 175
            for x in columns
        )

    def _read_options(self, *, last=False, particles=True):
        columns = (692, 840, 987, 1134, 1282) if last else (625, 772, 920, 1068, 1215)
        retry_at = 0.0
        aligned_since = None
        error = None
        for frame in self.task.loop(8, raise_if_time_out=False):
            if frame is None or self.task.is_loading_screen(frame) or not material_choice_info(frame):
                aligned_since = None
                continue
            now = self.task.active_time()
            if self._options_aligned(frame, columns):
                if aligned_since is None:
                    aligned_since = now
                if now - aligned_since < 0.15:
                    continue
                if not particles:
                    return frame
                try:
                    return self._particle_page(frame, columns)
                except HomeReadError as exc:
                    error = exc
                    continue
            aligned_since = None
            if last and now >= retry_at and self._options_aligned(frame, (625, 772, 920, 1068, 1215)):
                self.task.swipe(
                    round(0.626 * self.task.width),
                    round(0.407 * self.task.height),
                    round(0.274 * self.task.width),
                    round(0.407 * self.task.height),
                    duration=0.45,
                    after_sleep=0,
                )
                retry_at = self.task.active_time() + 0.6
        if error is not None:
            raise error
        raise HomeReadError("Material list did not settle on the expected page")

    def _particle_options(self, recipe, required):
        self._picker(recipe)
        try:
            first = self._read_options()
            if max(first)[0] >= required:
                return first, []
            last = self._read_options(last=True)
            if first[-1][0] != last[0][0]:
                raise HomeReadError("Particle list did not reach its end")
            return first, last[1:]
        except HomeReadError as exc:
            try:
                apply_material_choice(self.panel, recipe)
            except HomeReadError as cleanup:
                exc.add_note(f"Closing material picker failed: {cleanup}")
            raise

    def particle_stock(self, recipe, required):
        self.panel.open_recipe(self.panel.next_frame(), recipe)
        first, last = self._particle_options(recipe, required)
        apply_material_choice(self.panel, recipe)
        return sum(q for q, _ in first + last)

    def _choose_particles(self, job):
        first, last = self._particle_options(job.recipe, job.quantity)
        quantity, x = max(first + last)
        if last and (quantity, x) in first:
            apply_material_choice(self.panel, job.recipe)
            self._picker(job.recipe)
        if not quantity:
            raise HomeReadError("No elemental particles left")
        self._select(x, job.recipe)
        return min(job.quantity, quantity)

    def _choose_grade(self, job, grade, priority, ingredients):
        if priority:
            self.panel.refresh_quality(job.recipe, priority, force=True)
            return
        frame = self.panel.refresh_quality(job.recipe, "low" if grade <= 2 else "high")
        for index, expected in ingredients:
            if ingredient_grade(frame, index) == expected:
                continue
            picker = self._picker(job.recipe, index)
            x = 953 + (expected - 3) * 148
            icon = BACKPACK_ITEMS[job.inputs[index][0]].icon
            if item_score(detail_area(picker, (x, 420, 102)), icon) < 0.62:
                raise HomeReadError("Cannot identify the requested food ingredient")
            frame = self._select(x, job.recipe, icon)
            if ingredient_grade(frame, index) != expected:
                raise HomeReadError("Could not verify selected ingredient grade")

    def _choose_herb(self, index, key, recipe):
        picker = self._picker(recipe, index)
        for page, columns in enumerate(((625, 772, 920, 1068, 1215), (692, 840, 987, 1134, 1282))):
            if page:
                picker = self._read_options(last=True, particles=False)
            for x in columns:
                if item_score(detail_area(picker, (x, 420, 102)), BACKPACK_ITEMS[key].icon) >= 0.7:
                    self._select(x, recipe, BACKPACK_ITEMS[key].icon)
                    return
        raise HomeReadError(f"Herb not found: {key}")

    def enqueue(self, job: Batch, before_start=None) -> Running | None:
        """Only start after verifying the planned ingredients and free slots."""
        frame, free = self.panel.read_queue("free production slots")
        if not free:
            return None
        frame = self.panel.open_recipe(frame, job.recipe)
        priority = FOOD_PRIORITIES.get(job.item)
        grade = BACKPACK_ITEMS[job.item].grade if not priority and len(job.recipe.products) > 1 else 0
        ingredients = [
            (i, BACKPACK_ITEMS[job.inputs[i][0]].grade)
            for i, slot in enumerate(job.recipe.ingredients)
            if slot.affects_quality
        ]
        herbs = [
            key
            for slot, (key, _) in zip(job.recipe.ingredients, job.inputs, strict=True)
            if slot.material_group and key != PARTICLES and len(slot.options) > 2
        ]
        quantity = job.quantity
        if job.item == 350006:
            self._choose_wood(frame, job)
        elif any(key == PARTICLES for key, _ in job.inputs):
            quantity = self._choose_particles(job)
        elif grade or priority:
            self._choose_grade(job, grade, priority, ingredients)
        for index, key in enumerate(herbs):
            self._choose_herb(index, key, job.recipe)

        def selection_ok(current):
            if any(ingredient_grade(current, i) != g for i, g in ingredients):
                return False
            if priority:
                control = self.panel._quality_control(current)
                return bool(control and control[0] == priority and product_grade(current))
            if grade:
                return product_grade(current) == grade and self.panel.no_upgrade_chance(current)
            if job.item == 350006:
                return self._wood_matches(current, job.inputs[0][0])
            return all(
                item_score(detail_area(current, (*MATERIAL_CENTERS[index], 66)), BACKPACK_ITEMS[key].icon) > 0.65
                for index, key in enumerate(herbs)
            )

        started = self.panel.start_batch(
            job.recipe,
            quantity,
            selection_ok=selection_ok,
            expected_free=free,
            before_start=before_start,
        )
        self.task.log_info(f"Queued {self.building}: {job.recipe.name} × {started.quantity}")
        return Running(replace(job, quantity=started.quantity), started.slot, started.started)

    def matches_slots(self, rows: list[Running]) -> bool:
        """Disambiguate buildings of the same type without collecting or starting anything."""
        frame, free = self.panel.read_queue("production slots on return")
        if any(row.slot >= QUEUE_CAPACITY - free for row in rows):
            return False
        for row in rows:
            quantity = self.panel.slot_quantity(frame, row.slot)
            if quantity is None:
                # An unreadable occupied slot could be a second match.
                raise HomeReadError(f"Cannot read {self.building} slot {row.slot + 1}")
            if quantity != row.batch.quantity:
                return False
            # The icon sits below the count's baseline on the tilted queue panel.
            y = round(1080 * QUEUE_SLOT_CENTERS[row.slot]) + 17
            area = detail_area(frame, (250 + 3 * row.slot, y, 80))
            if item_score(area, BACKPACK_ITEMS[output_ids(row.batch.item)[0]].icon) < 0.70:
                return False
        return True

    def remaining(self, running: Running) -> int:
        """Observe only. A ready slot calls for a refresh, never an inventory credit."""
        index = running.slot
        y = QUEUE_SLOT_CENTERS[index]
        total = running.batch.quantity
        area = self.task.box_of_screen(0.210, y - 0.05, 0.248, y + 0.04)
        for frame in self.task.loop(8, raise_if_time_out=False):
            if frame is None or not self.panel.on_building(frame):
                continue
            value = self.panel.slot_progress(frame, index)
            if value and value[1] == total and value[0].isdecimal() and int(value[0]) < value[1]:
                return value[1] - int(value[0])
            if self.task.find_one(FeatureList.home_hatch_collect, box=area, frame=frame):
                qty = self.panel.slot_quantity(frame, index)
                if qty == total:
                    return 0
            # Empty slots cannot identify a completed batch. Keep its recovery evidence.
            self.task.sleep(0.12)
        raise HomeReadError(f"Cannot verify {self.building} slot {index + 1}")
