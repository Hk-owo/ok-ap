"""Select the planned ingredients and verify production starts and free slots."""

from dataclasses import dataclass, replace

from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES
from src.data.home_tabs import PARTICLES
from src.home.planner import Batch
from src.home.production import (
    QUEUE_CAPACITY,
    InsufficientMaterials,
    ProductionPanel,
    apply_material_choice,
    open_material_picker,
)
from src.home.reading import HomeReadError, ratio, recognize
from src.image.home_forge import picker_option_has_red_count
from src.image.home_items import detail_area, item_score, reference_frame
from src.image.home_recipes import has_red_ingredient_count, ingredient_grade, material_choice_info, product_grade
from src.image.stability import hamming_distance, perceptual_hash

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

    def _choose_wood(self, frame, job, item=None):
        recipe = job.recipe if isinstance(job, Batch) else job
        target = job.inputs[0][0] if item is None else item
        if self._wood_matches(frame, target):
            return frame
        picker = self._picker(recipe)
        for x in (879, 1027):
            if item_score(detail_area(picker, (x, 420, 102)), BACKPACK_ITEMS[target].icon) >= 0.7:
                return self._select(x, recipe, BACKPACK_ITEMS[target].icon)
        raise HomeReadError(f"Wood option not found: {target}")

    def _auto_choose_wood(self, frame, recipe):
        """For unconstrained direct runs, keep panel default wood or switch to a non-red wood option."""
        if not has_red_ingredient_count(frame):
            return frame
        picker = self._picker(recipe)
        for x in (879, 1027):
            if not picker_option_has_red_count(picker, x):
                return apply_material_choice(
                    self.panel, recipe, x, valid=lambda img, col: not picker_option_has_red_count(img, col)
                )
        apply_material_choice(self.panel, recipe)
        raise InsufficientMaterials(f"No wood available for {recipe.name}")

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

    def _particle_options(self, recipe, required):
        frame = self._picker(recipe)
        first = self._particle_page(frame, (625, 772, 920, 1068, 1215))
        if max(first)[0] >= required:
            return first, []
        # Wheel events don't move this horizontal list. One column overlaps.
        last = self._particle_page(self._scroll_options(frame), (692, 840, 987, 1134, 1282))
        if first[-1][0] != last[0][0]:
            raise HomeReadError("Particle list did not reach its end")
        return first, last[1:]

    def _scroll_options(self, first):
        def icons(frame):
            return perceptual_hash(reference_frame(frame)[380:462, 560:1330])

        baseline = icons(first)
        for frame in self.task.loop(5, raise_if_time_out=False):
            if frame is None or not material_choice_info(frame):
                continue
            if hamming_distance(baseline, icons(frame)) > 3:
                return frame
            self.task.swipe(
                round(0.626 * self.task.width),
                round(0.407 * self.task.height),
                round(0.274 * self.task.width),
                round(0.407 * self.task.height),
                450,
            )
            self.task.sleep(0.4)
        raise HomeReadError("Material list did not move")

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

    def _choose_grade(self, job, grade, priority, ingredients, *, auto_substitute: bool = False):
        if priority:
            self.panel.refresh_quality(job.recipe, priority, force=True)
            return
        frame = self.panel.refresh_quality(job.recipe, "low" if grade <= 2 else "high")
        for index, expected, item_id in ingredients:
            if ingredient_grade(frame, index) == expected:
                continue
            picker = self._picker(job.recipe, index)
            x = 953 + (expected - 3) * 148
            icon = BACKPACK_ITEMS[item_id].icon
            if item_score(detail_area(picker, (x, 420, 102)), icon) < 0.62:
                raise HomeReadError("Cannot identify the requested food ingredient")
            if auto_substitute and picker_option_has_red_count(picker, x):
                apply_material_choice(self.panel, job.recipe)
                raise InsufficientMaterials(f"Insufficient {expected}-star ingredient for {job.recipe.name}")
            frame = self._select(x, job.recipe, icon)
            if ingredient_grade(frame, index) != expected:
                raise HomeReadError("Could not verify selected ingredient grade")

    def _choose_herb(self, index, key, recipe):
        picker = self._picker(recipe, index)
        for page, columns in enumerate(((625, 772, 920, 1068, 1215), (692, 840, 987, 1134, 1282))):
            if page:
                picker = self._scroll_options(picker)
            for x in columns:
                if item_score(detail_area(picker, (x, 420, 102)), BACKPACK_ITEMS[key].icon) >= 0.7:
                    self._select(x, recipe, BACKPACK_ITEMS[key].icon)
                    return
        raise HomeReadError(f"Herb not found: {key}")

    def _auto_choose_herb(self, frame, index, recipe):
        """For unconstrained direct runs, keep panel default herb or switch to a non-red herb option."""
        if not has_red_ingredient_count(frame):
            return frame
        picker = self._picker(recipe, index)
        for page, columns in enumerate(((625, 772, 920, 1068, 1215), (692, 840, 987, 1134, 1282))):
            if page:
                picker = self._scroll_options(picker)
            for x in columns:
                if not picker_option_has_red_count(picker, x):
                    return apply_material_choice(
                        self.panel, recipe, x, valid=lambda img, col: not picker_option_has_red_count(img, col)
                    )
        apply_material_choice(self.panel, recipe)
        raise InsufficientMaterials(f"No herb available in slot {index + 1} for {recipe.name}")

    def enqueue(self, job: Batch, before_start=None, *, auto_substitute: bool = False) -> Running | None:
        """Only start after verifying the planned ingredients and free slots."""
        frame, free = self.panel.read_queue("free production slots")
        if not free:
            return None
        frame = self.panel.open_recipe(frame, job.recipe)
        priority = FOOD_PRIORITIES.get(job.item)
        grade = BACKPACK_ITEMS[job.item].grade if not priority and len(job.recipe.products) > 1 else 0
        planned_keys = {key for key, _ in job.inputs}
        ingredients: list[tuple[int, int, int]] = []
        for idx, slot in enumerate(job.recipe.ingredients):
            if slot.affects_quality:
                match = next((o.item.item_id for o in slot.options if o.item.item_id in planned_keys), None)
                if match is not None:
                    ingredients.append((idx, BACKPACK_ITEMS[match].grade, match))
                elif grade and not priority:
                    same_star = next((o.item.item_id for o in slot.options if o.grade == grade), None)
                    if same_star is not None:
                        ingredients.append((idx, grade, same_star))
        planned_wood = (
            next((o.item.item_id for o in job.recipe.ingredients[0].options if o.item.item_id in planned_keys), None)
            if job.item == 350006
            else None
        )
        uses_particles = any(key == PARTICLES for key, _ in job.inputs) or any(
            all(o.item.item_type == 10 for o in slot.options) for slot in job.recipe.ingredients
        )
        herb_slots = [
            slot
            for slot in job.recipe.ingredients
            if slot.material_group and len(slot.options) > 2 and not all(o.item.item_type == 10 for o in slot.options)
        ]
        planned_herbs: list[tuple[int, int]] = []
        auto_herb_slots: list[int] = []
        if len(job.inputs) == len(job.recipe.ingredients):
            ui_idx = 0
            for slot, (key, _) in zip(job.recipe.ingredients, job.inputs, strict=True):
                if slot.material_group and key != PARTICLES and len(slot.options) > 2:
                    planned_herbs.append((ui_idx, key))
                    ui_idx += 1
        else:
            remaining_planned = [key for key, _ in job.inputs]
            for ui_idx, slot in enumerate(herb_slots):
                option_ids = {o.item.item_id for o in slot.options}
                match_pos = next((i for i, k in enumerate(remaining_planned) if k in option_ids), None)
                if match_pos is not None:
                    planned_herbs.append((ui_idx, remaining_planned.pop(match_pos)))
                elif auto_substitute:
                    auto_herb_slots.append(ui_idx)

        quantity = job.quantity
        if job.item == 350006:
            if planned_wood is not None:
                frame = self._choose_wood(frame, job.recipe, planned_wood)
            elif auto_substitute:
                frame = self._auto_choose_wood(frame, job.recipe)
        elif uses_particles:
            quantity = self._choose_particles(job)
        elif grade or priority:
            self._choose_grade(job, grade, priority, ingredients, auto_substitute=auto_substitute)
        for index, key in planned_herbs:
            self._choose_herb(index, key, job.recipe)
        for index in auto_herb_slots:
            frame = self._auto_choose_herb(frame, index, job.recipe)

        def selection_ok(current):
            if any(ingredient_grade(current, i) != g for i, g, _ in ingredients):
                return False
            if priority:
                control = self.panel._quality_control(current)
                return bool(control and control[0] == priority and product_grade(current))
            if grade:
                return product_grade(current) == grade
            if job.item == 350006 and planned_wood is not None:
                return self._wood_matches(current, planned_wood)
            return all(
                item_score(detail_area(current, (*MATERIAL_CENTERS[index], 66)), BACKPACK_ITEMS[key].icon) > 0.65
                for index, key in planned_herbs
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

    def idle(self) -> bool:
        """Check for occupied slots only before spending more inputs on a shortfall."""
        _, free = self.panel.read_queue("idle production queue")
        return free == QUEUE_CAPACITY
