"""Exact integer production, board selection and capacity balance via HiGHS MILP."""

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from math import ceil, isfinite

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_array

from .limits import TimeLimit

_LEX_CHUNK = 16
_LP_FIRST_MIN_VARS = 64
_WIDE_MIP_MIN_REMAINING_MS = 30.0


def _budget_exhausted(limit: TimeLimit) -> bool:
    """Check external cancel and true wall time without cooperative gap extrapolation."""
    return limit.hard_reached()


@dataclass(frozen=True)
class BalanceGroup:
    # Groups are in consumer-before-supplier order. A target is a minimum
    # production count, independent of the balance of the same product.
    item: int | str
    target: int
    variants: tuple[Counter, ...]
    restricted: bool = False
    exclusive: tuple[frozenset, ...] = ()


@dataclass
class BalanceResult:
    counts: dict
    missing: Counter
    selected: tuple
    status: str
    baseline_verified: bool = False


def _split_components(groups):
    """Partition groups into disjoint connected components, preserving local order."""
    n = len(groups)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for idx, group in enumerate(groups):
        root = find(idx)
        keys = [group.item]
        for costs in group.variants:
            keys.extend(costs)
        for lock in group.exclusive:
            keys.extend(lock)
        for key in keys:
            other = owner.get(key)
            if other is None:
                owner[key] = root
            else:
                other_root = find(other)
                if other_root != root:
                    parent[other_root] = root
    buckets = defaultdict(list)
    for idx in range(n):
        buckets[find(idx)].append(idx)
    return sorted(buckets.values(), key=len)


class _BalanceMILP:
    """Linear integer formulation for a single balance component."""

    def __init__(
        self,
        groups: Sequence[BalanceGroup],
        stock: Mapping[int, int] | Mapping[str, int] | Mapping[int | str, int],
        *,
        cards: Sequence[tuple[int | str, int]] = (),
        licensed: bool = False,
        allow_shortage: bool = True,
        maximize_targets: bool = False,
        capacity_probe: tuple[int, int, int] | None = None,
        unavailable: Collection[int] = (),
        sinks: Collection[int] = (),
    ):
        self.groups = list(groups)
        self.stock = {k: int(v) for k, v in stock.items()}
        self.cards = list(cards)
        self.licensed = licensed
        self.allow_shortage = allow_shortage
        self.maximize_targets = maximize_targets
        self.capacity_probe = capacity_probe
        self.unavailable = set(unavailable)
        self.sinks = set(sinks)
        self.infeasible = False

        # Compute exact top-down demand upper bounds so every variable and big-M is tight.
        max_demand: Counter[tuple[int | str, bool]] = Counter()
        for k, q in self.cards:
            max_demand[k, not licensed] += q
        self.group_ub = [0] * len(self.groups)
        for p, g in enumerate(self.groups):
            base = g.target
            if capacity_probe is not None and p == capacity_probe[0]:
                base = capacity_probe[1] + capacity_probe[2]
            # A restricted group may also serve unrestricted consumers of the same item
            # through the combined dual-track balance constraint; the reverse is forbidden.
            demand_p = (
                max_demand[g.item, True] + max_demand[g.item, False] if g.restricted else max_demand[g.item, False]
            )
            ub_p = max(base, demand_p)
            self.group_ub[p] = ub_p
            if g.variants and p not in self.unavailable and ub_p:
                worst: Counter[int | str] = Counter()
                for costs in g.variants:
                    worst |= costs
                for k, v in worst.items():
                    max_demand[k, g.restricted] += v * ub_p
        self.max_demand = max_demand

        self.lb: list[int] = []
        self.ub: list[int] = []
        self.rows: list[tuple[dict[int, int], int | None, int | None]] = []

        self.x_cols: dict[tuple[int, int], int] = {}
        self.z_cols: list[int] = []
        self.y_cols: dict[int, int] = {}
        self.u_cols: dict[int, list[tuple[frozenset, int, list[int]]]] = {}
        self.s_cols: list[tuple[int | str, int]] = []
        self.n_col: int | None = None
        self.items: set[int | str] = set()

        self._build()

    def _add_var(self, lb: int, ub: int) -> int:
        if lb > ub:
            self.infeasible = True
            ub = lb
        idx = len(self.lb)
        self.lb.append(lb)
        self.ub.append(ub)
        return idx

    def _add_row(self, coeffs: Mapping[int, int], lower: int | None, upper: int | None) -> None:
        cleaned = {c: v for c, v in coeffs.items() if v}
        if not cleaned:
            if (lower is not None and lower > 0) or (upper is not None and upper < 0):
                self.infeasible = True
            return
        self.rows.append((cleaned, lower, upper))

    def _build(self) -> None:
        # 1. Decision variables: variant runs x[p, i], card selections z[c], target variables y[p], probe n.
        for p, g in enumerate(self.groups):
            for i in range(len(g.variants)):
                ub = 0 if p in self.unavailable else self.group_ub[p]
                self.x_cols[p, i] = self._add_var(0, ub)
            if self.maximize_targets and g.target > 0:
                ub_y = g.target if g.variants and p not in self.unavailable else 0
                self.y_cols[p] = self._add_var(0, ub_y)
        for _ in self.cards:
            self.z_cols.append(self._add_var(0, 1))
        if self.capacity_probe is not None:
            _, _, max_qty = self.capacity_probe
            self.n_col = self._add_var(0, max(0, max_qty))

        # 2. Exclusive drop-pool locks across equipment groups.
        elem_owners: dict[int | str, list[int]] = defaultdict(list)
        for p, g in enumerate(self.groups):
            if not g.exclusive:
                continue
            by_pool: dict[frozenset, list[int]] = {}
            for i, pool in enumerate(g.exclusive):
                by_pool.setdefault(pool, []).append(i)
            entries: list[tuple[frozenset, int, list[int]]] = []
            sum_u: dict[int, int] = {}
            is_probe = self.capacity_probe is not None and p == self.capacity_probe[0]
            cap_p = (
                self.capacity_probe[1] + self.capacity_probe[2]
                if is_probe and self.capacity_probe is not None
                else g.target
            )
            for pool, var_indices in by_pool.items():
                u_col = self._add_var(0, 0 if p in self.unavailable else 1)
                entries.append((pool, u_col, var_indices))
                sum_u[u_col] = 1
                link = {self.x_cols[p, i]: 1 for i in var_indices}
                if self.maximize_targets or is_probe:
                    link[u_col] = -cap_p
                    self._add_row(link, None, 0)
                else:
                    link[u_col] = -g.target
                    self._add_row(link, 0, 0)
            self.u_cols[p] = entries
            if sum_u:
                self._add_row(sum_u, None, 1)
                if not self.maximize_targets and not is_probe:
                    # Group p may be skipped only if every one of its candidate
                    # pools overlaps with an active pool from an earlier group.
                    for pool, _, _ in entries:
                        cover = dict(sum_u)
                        for elem in pool:
                            for earlier_u in elem_owners.get(elem, ()):
                                cover[earlier_u] = 1
                        self._add_row(cover, 1, None)
            for pool, u_col, _ in entries:
                for elem in pool:
                    elem_owners[elem].append(u_col)
            if is_probe and self.capacity_probe is not None and self.n_col is not None:
                eq = {self.x_cols[p, i]: 1 for i in range(len(g.variants))}
                eq[self.n_col] = -1
                self._add_row(eq, self.capacity_probe[1], self.capacity_probe[1])
            elif self.maximize_targets and p in self.y_cols:
                rel = {self.y_cols[p]: 1, **{self.x_cols[p, i]: -1 for i in range(len(g.variants))}}
                self._add_row(rel, None, 0)
        for owners in elem_owners.values():
            if len(owners) > 1:
                self._add_row(dict.fromkeys(owners, 1), None, 1)

        # 3. Collect per-item restricted / unrestricted consumers and producers.
        by_item: dict[int | str, dict[bool, int]] = defaultdict(dict)
        items_order: list[int | str] = []
        seen_items: set[int | str] = set()

        def register_item(k: int | str) -> None:
            if k not in seen_items:
                seen_items.add(k)
                items_order.append(k)

        need_r: dict[int | str, Counter[int]] = defaultdict(Counter)
        need_u: dict[int | str, Counter[int]] = defaultdict(Counter)
        for p, g in enumerate(self.groups):
            register_item(g.item)
            by_item[g.item][g.restricted] = p
            bucket = need_r if g.restricted else need_u
            for i, costs in enumerate(g.variants):
                col = self.x_cols[p, i]
                for k, v in costs.items():
                    register_item(k)
                    bucket[k][col] += v
        for c, (k, q) in enumerate(self.cards):
            register_item(k)
            bucket = need_u if self.licensed else need_r
            bucket[k][self.z_cols[c]] += q

        # 4. Target floor constraints for non-exclusive producer groups.
        for p, g in enumerate(self.groups):
            if g.exclusive or not g.variants:
                continue
            is_probe = self.capacity_probe is not None and p == self.capacity_probe[0]
            if self.maximize_targets:
                if p in self.y_cols:
                    rel = {self.y_cols[p]: 1, **{self.x_cols[p, i]: -1 for i in range(len(g.variants))}}
                    self._add_row(rel, None, 0)
            elif is_probe and self.capacity_probe is not None and self.n_col is not None:
                _, base_target, _ = self.capacity_probe
                floor_row = {self.n_col: 1, **{self.x_cols[p, i]: -1 for i in range(len(g.variants))}}
                self._add_row(floor_row, None, -base_target)
            elif g.target > 0:
                self._add_row({self.x_cols[p, i]: 1 for i in range(len(g.variants))}, g.target, None)

        # 5. Inventory conservation per item (single-track or dual-track).
        for k in items_order:
            self.items.add(k)
            p_r = by_item[k].get(True)
            p_u = by_item[k].get(False)
            has_prod_r = p_r is not None and bool(self.groups[p_r].variants) and p_r not in self.sinks
            has_prod_u = p_u is not None and bool(self.groups[p_u].variants) and p_u not in self.sinks
            init_k = self.stock.get(k, 0)
            nr = need_r.get(k, Counter())
            nu = need_u.get(k, Counter())
            dual = (p_r is not None and p_u is not None) or (bool(nr) and has_prod_u)

            if not dual:
                p_only = p_r if p_r is not None else p_u
                has_prod = has_prod_r or has_prod_u
                combined = nr + nu
                if has_prod and p_only is not None:
                    row = Counter(combined)
                    for i in range(len(self.groups[p_only].variants)):
                        row[self.x_cols[p_only, i]] -= 1
                    self._add_row(row, None, init_k)
                else:
                    target_k = self.groups[p_only].target if p_only is not None else 0
                    if self.allow_shortage:
                        s_ub = max(target_k, self.max_demand[k, True] + self.max_demand[k, False])
                        s_col = self._add_var(target_k if not self.maximize_targets else 0, s_ub)
                        self.s_cols.append((k, s_col))
                        row = Counter(combined)
                        row[s_col] -= 1
                        self._add_row(row, None, init_k)
                    else:
                        if target_k > 0 and not self.maximize_targets:
                            self.infeasible = True
                        self._add_row(combined, None, init_k)
                continue

            # Dual track: restricted settles before unrestricted; unrestricted kiln output never funds restricted.
            prod_r_cols = (
                [self.x_cols[p_r, i] for i in range(len(self.groups[p_r].variants))]
                if has_prod_r and p_r is not None
                else []
            )
            prod_u_cols = (
                [self.x_cols[p_u, i] for i in range(len(self.groups[p_u].variants))]
                if has_prod_u and p_u is not None
                else []
            )

            if not self.allow_shortage or has_prod_r:
                # Restricted cut.
                r_row = Counter(nr)
                for col in prod_r_cols:
                    r_row[col] -= 1
                self._add_row(r_row, None, init_k)
                if (
                    not self.allow_shortage
                    and p_r is not None
                    and not has_prod_r
                    and self.groups[p_r].target > 0
                    and not self.maximize_targets
                ):
                    self.infeasible = True
                # Combined cut.
                u_row = Counter(nr)
                u_row.update(nu)
                for col in prod_r_cols:
                    u_row[col] -= 1
                if has_prod_u:
                    for col in prod_u_cols:
                        u_row[col] -= 1
                    self._add_row(u_row, None, init_k)
                else:
                    target_u = self.groups[p_u].target if p_u is not None else 0
                    if self.allow_shortage:
                        s_ub = max(target_u, self.max_demand[k, True] + self.max_demand[k, False])
                        s_col = self._add_var(target_u if not self.maximize_targets else 0, s_ub)
                        self.s_cols.append((k, s_col))
                        u_row[s_col] -= 1
                        self._add_row(u_row, None, init_k)
                    else:
                        if target_u > 0 and not self.maximize_targets:
                            self.infeasible = True
                        self._add_row(u_row, None, init_k)
            else:
                # allow_shortage=True and restricted is a leaf (prod_r == 0):
                # Enforce exact surplus_r = max(0, init_k - need_r), s_r = max(0, need_r - init_k)
                # so restricted shortage can never leak into the unrestricted track.
                target_r = self.groups[p_r].target if p_r is not None else 0
                max_nr = max(target_r, self.max_demand[k, True])
                if target_r > 0 and not self.maximize_targets:
                    # An unproducible restricted target consumes the restricted pool
                    # completely (surplus_r == 0) and records at least target_r shortage.
                    s_r_col = self._add_var(target_r, max_nr)
                    self.s_cols.append((k, s_r_col))
                    r_ineq = Counter(nr)
                    r_ineq[s_r_col] -= 1
                    self._add_row(r_ineq, None, init_k)
                    surplus_col = None
                else:
                    surplus_col = self._add_var(0, max(0, init_k))
                    s_r_col = self._add_var(0, max_nr)
                    b_col = self._add_var(0, 1)
                    self.s_cols.append((k, s_r_col))

                    # need_r + surplus_r - s_r == init_k
                    eq = Counter(nr)
                    eq[surplus_col] += 1
                    eq[s_r_col] -= 1
                    self._add_row(eq, init_k, init_k)
                    # Complementarity: surplus_r <= init_k * b, s_r <= max_nr * (1 - b)
                    self._add_row({surplus_col: 1, b_col: -max(0, init_k)}, None, 0)
                    self._add_row({s_r_col: 1, b_col: max_nr}, None, max_nr)

                # Unrestricted balance uses only surplus_r.
                u_row = Counter(nu)
                if surplus_col is not None:
                    u_row[surplus_col] -= 1
                if has_prod_u and p_u is not None:
                    for col in prod_u_cols:
                        u_row[col] -= 1
                    self._add_row(u_row, None, 0)
                else:
                    target_u = self.groups[p_u].target if p_u is not None else 0
                    s_u_ub = max(target_u, self.max_demand[k, False])
                    s_u_col = self._add_var(target_u if not self.maximize_targets else 0, s_u_ub)
                    self.s_cols.append((k, s_u_col))
                    u_row[s_u_col] -= 1
                    self._add_row(u_row, None, 0)

    def _compile(self, extra_rows: Sequence[tuple[dict[int, int], int | None, int | None]] = ()):
        n_vars = len(self.lb)
        all_rows = [*self.rows, *extra_rows]
        r_idx: list[int] = []
        c_idx: list[int] = []
        vals: list[float] = []
        b_l: list[float] = []
        b_u: list[float] = []
        for row_id, (coeffs, lo, hi) in enumerate(all_rows):
            for col, val in coeffs.items():
                r_idx.append(row_id)
                c_idx.append(col)
                vals.append(float(val))
            b_l.append(-np.inf if lo is None else float(lo))
            b_u.append(np.inf if hi is None else float(hi))
        n_rows = len(all_rows)
        matrix = csc_array((vals, (r_idx, c_idx)), shape=(n_rows, n_vars)) if n_rows else csc_array((0, n_vars))
        return matrix, np.asarray(b_l, dtype=float), np.asarray(b_u, dtype=float), all_rows

    def _verify(self, x_int: list[int], all_rows: Sequence[tuple[dict[int, int], int | None, int | None]]) -> bool:
        for col, val in enumerate(x_int):
            if val < self.lb[col] or val > self.ub[col]:
                return False
        for coeffs, lo, hi in all_rows:
            total = sum(x_int[col] * coeff for col, coeff in coeffs.items())
            if (lo is not None and total < lo) or (hi is not None and total > hi):
                return False
        return True

    def solve(
        self,
        objective: np.ndarray,
        limit: TimeLimit,
        *,
        extra_rows: Sequence[tuple[dict[int, int], int | None, int | None]] = (),
        lb_override: Mapping[int, int] | None = None,
        ub_override: Mapping[int, int] | None = None,
        mip_min_remaining_ms: float = 0.0,
    ) -> tuple[int, list[int] | None, float | None]:
        """Run HiGHS MILP and return (status, verified_int_x, dual_bound)."""
        if self.infeasible:
            return 2, None, None
        if _budget_exhausted(limit):
            return 1, None, None
        n_vars = len(self.lb)
        if n_vars == 0:
            return 0, [], 0.0
        lb = list(self.lb)
        ub = list(self.ub)
        if lb_override:
            for col, val in lb_override.items():
                lb[col] = max(lb[col], val)
        if ub_override:
            for col, val in ub_override.items():
                ub[col] = min(ub[col], val)
        if any(lo > hi for lo, hi in zip(lb, ub, strict=True)):
            return 2, None, None

        matrix, b_l, b_u, all_rows = self._compile(extra_rows)
        bounds = Bounds(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float))
        constraints = LinearConstraint(matrix, b_l, b_u) if len(all_rows) else ()

        # For wide/large models, solve the LP relaxation first (~2-4 ms in C++ simplex).
        # An optimal LP solution that is already exact integer and passes integer verification
        # is mathematically proven globally optimal for the MILP without MIP root-heuristic overhead.
        if n_vars >= _LP_FIRST_MIN_VARS:
            lp_options: dict[str, object] = {"presolve": True}
            remaining = limit.remaining_ms()
            if remaining is not None:
                if remaining <= 0.1:
                    limit.mark_timeout()
                    return 1, None, None
                lp_options["time_limit"] = max(1e-4, remaining / 1000.0)
            res_lp = milp(
                objective,
                integrality=np.zeros(n_vars, dtype=int),
                bounds=bounds,
                constraints=constraints,
                options=lp_options,
            )
            limit.sync_clock()
            if res_lp.status == 1:
                limit.mark_timeout()
                return 1, None, None
            if res_lp.status == 2:
                return 2, None, None
            if res_lp.status == 0 and res_lp.x is not None:
                cand = [int(v) for v in np.rint(res_lp.x)]
                if (
                    float(np.max(np.abs(res_lp.x - cand))) <= 1e-7
                    and all(lb[i] <= cand[i] <= ub[i] for i in range(n_vars))
                    and self._verify(cand, all_rows)
                ):
                    lp_fun = float(res_lp.fun) if res_lp.fun is not None and isfinite(res_lp.fun) else None
                    return 0, cand, lp_fun

        if _budget_exhausted(limit):
            return 1, None, None
        options: dict[str, object] = {"mip_rel_gap": 0.0, "presolve": True}
        remaining = limit.remaining_ms()
        if remaining is not None:
            if remaining <= 0.1:
                limit.mark_timeout()
                return 1, None, None
            if mip_min_remaining_ms > 0.0 and remaining < mip_min_remaining_ms:
                return 1, None, None
            options["time_limit"] = max(1e-4, remaining / 1000.0)

        res = milp(
            objective,
            integrality=np.ones(n_vars, dtype=int),
            bounds=bounds,
            constraints=constraints,
            options=options,
        )
        limit.sync_clock()
        if res.status == 1:
            limit.mark_timeout()
        x_int: list[int] | None = None
        if res.x is not None:
            cand = [int(v) for v in np.rint(res.x)]
            if all(lb[i] <= cand[i] <= ub[i] for i in range(n_vars)) and self._verify(cand, all_rows):
                x_int = cand
        dual = float(res.mip_dual_bound) if res.mip_dual_bound is not None and isfinite(res.mip_dual_bound) else None
        return int(res.status), x_int, dual

    def extract(self, x_int: list[int], status: str, *, baseline_verified: bool = False) -> BalanceResult:
        counts = {(p, i): x_int[col] for (p, i), col in self.x_cols.items() if x_int[col] > 0}
        missing: Counter[int | str] = Counter()
        for k, col in self.s_cols:
            if x_int[col] > 0:
                missing[k] += x_int[col]
        selected = tuple(c for c, col in enumerate(self.z_cols) if x_int[col] > 0)
        return BalanceResult(counts, +missing, selected, status, baseline_verified=baseline_verified)

    def run_objective(self) -> np.ndarray:
        """Minimize total runs, breaking ties in favor of earlier catalog variants.

        A strictly concave log1p(i) tie-break ensures earlier catalog entries are
        preferred lexicographically over mixed-index pairs with the same index sum.
        """
        obj = np.zeros(len(self.lb), dtype=float)
        total_ub = sum(self.group_ub)
        max_variants = max((len(g.variants) for g in self.groups), default=1)
        scale = float(np.log1p(max_variants)) + 1.0
        eps = 0.5 / (max(1, total_ub) * scale)
        use_tiebreak = eps >= 1e-8
        for (_, i), col in self.x_cols.items():
            obj[col] = 1.0 + (float(np.log1p(i)) * eps if use_tiebreak else 0.0)
        return obj


def solve_balance(
    groups,
    stock,
    limit,
    *,
    cards=(),
    licensed=False,
    balance_only=True,
    exact_only=False,
    first_feasible=False,
    catalog=None,
):
    """Minimize deficits, then maximize whole selections in board order.

    Break ties by minimizing runs. Capacity probes may stop at the first exact fit.
    A restricted balance is settled before its unrestricted peer. Only surplus
    passes forward. Each production unit simultaneously satisfies a target
    floor and credits the shared product reservoir.
    """
    _ = catalog
    if not balance_only:
        raise ValueError("use solve for timed problems")
    if _budget_exhausted(limit):
        return None
    if not groups and not cards:
        return BalanceResult({}, Counter(), (), "optimal", baseline_verified=True)
    if len(groups) > 1 and not cards:
        components = _split_components(groups)
        if len(components) > 1:
            return _solve_components(
                groups,
                components,
                stock,
                limit,
                licensed=licensed,
                exact_only=exact_only,
                first_feasible=first_feasible,
            )
    return _solve_component(
        groups,
        stock,
        limit,
        cards=cards,
        licensed=licensed,
        exact_only=exact_only,
        first_feasible=first_feasible,
    )


def _better_balance(cand: BalanceResult, prev: BalanceResult) -> bool:
    """Return True when ``cand`` strictly improves on ``prev``."""
    cand_key = (cand.missing.total(), sum(cand.counts.values()))
    prev_key = (prev.missing.total(), sum(prev.counts.values()))
    if cand_key != prev_key:
        return cand_key < prev_key
    return cand.status == "optimal" and prev.status != "optimal"


def _solve_components(groups, components, stock, limit, *, licensed, exact_only, first_feasible):
    results: list[BalanceResult | None] = [None] * len(components)
    retry_indices: list[int] = []
    for idx, comp in enumerate(components):
        sub = [groups[i] for i in comp]
        comp_limit = limit
        left = len(components) - idx
        if left > 1 and limit.remaining_ms() is not None:
            comp_limit = limit.nested(share=1.0 / left)
        res = _solve_component(
            sub,
            stock,
            comp_limit,
            cards=(),
            licensed=licensed,
            exact_only=exact_only,
            first_feasible=first_feasible,
        )
        results[idx] = res
        if (
            comp_limit is not limit
            and comp_limit.local_timeout
            and (res is None or (res.status != "optimal" and bool(res.missing)))
        ):
            retry_indices.append(idx)
    for idx in retry_indices:
        if _budget_exhausted(limit):
            break
        prev = results[idx]
        sub = [groups[i] for i in components[idx]]
        retried = _solve_component(
            sub,
            stock,
            limit,
            cards=(),
            licensed=licensed,
            exact_only=exact_only,
            first_feasible=first_feasible,
        )
        if retried is None:
            continue
        if prev is None or _better_balance(retried, prev):
            results[idx] = retried
    counts = {}
    missing = Counter()
    statuses = []
    for comp, res in zip(components, results, strict=True):
        if res is None:
            return None
        for (pos, variant), qty in res.counts.items():
            counts[comp[pos], variant] = qty
        missing.update(res.missing)
        statuses.append(res.status)
    status = "optimal" if all(s == "optimal" for s in statuses) else "feasible"
    return BalanceResult(counts, missing, (), status)


def _solve_deterministic(groups, stock, *, exact_only):
    """Exact closed-form pass for single-track, single-variant DAGs with no choices."""
    pool = Counter(stock)
    need: Counter[int | str] = Counter()
    counts = {}
    missing: Counter[int | str] = Counter()
    for p, g in enumerate(groups):
        needed = need.pop(g.item, 0)
        amount = max(g.target, needed - pool[g.item])
        if not amount:
            pool[g.item] -= needed
            continue
        if not g.variants:
            if exact_only:
                return None
            pool[g.item] = 0
            missing[g.item] += amount
            continue
        counts[p, 0] = amount
        pool[g.item] += amount - needed
        for k, cost in g.variants[0].items():
            need[k] += cost * amount
    for k, qty in need.items():
        short = qty - pool[k]
        if short > 0:
            if exact_only:
                return None
            missing[k] += short
            pool[k] = 0
        else:
            pool[k] -= qty
    return BalanceResult(counts, +missing, (), "optimal", baseline_verified=True)


def _solve_component(groups, stock, limit, *, cards, licensed, exact_only, first_feasible):
    if _budget_exhausted(limit):
        return None
    if (
        not cards
        and len({g.restricted for g in groups}) <= 1
        and len({g.item for g in groups}) == len(groups)
        and all(len(g.variants) <= 1 and not g.exclusive for g in groups)
    ):
        order = {g.item: idx for idx, g in enumerate(groups)}
        if all(order.get(k, len(groups)) > p for p, g in enumerate(groups) for c in g.variants for k in c):
            return _solve_deterministic(groups, stock, exact_only=exact_only)
    model = _BalanceMILP(groups, stock, cards=cards, licensed=licensed, allow_shortage=not exact_only)
    if model.infeasible:
        return None
    n_vars = len(model.lb)

    # Case 1: exact zero-shortage fit (used by capacity probes and forging upgrades).
    if exact_only:
        obj = np.zeros(n_vars, dtype=float) if first_feasible else model.run_objective()
        status, x_int, _ = model.solve(obj, limit)
        if x_int is None:
            return None
        res_status = "optimal" if status == 0 and not first_feasible and not _budget_exhausted(limit) else "feasible"
        return model.extract(x_int, res_status, baseline_verified=True)

    extra_rows: list[tuple[dict[int, int], int | None, int | None]] = []

    # Case 2: board order selection — verify baseline shortage, maximize card count,
    # break ties in strict lexicographic board order, then minimize production runs.
    if cards:
        base_missing = 0
        base_exact = True
        if any(g.target for g in groups):
            zero_cards = dict.fromkeys(model.z_cols, 0)
            obj_miss = np.zeros(n_vars, dtype=float)
            for _, col in model.s_cols:
                obj_miss[col] = 1.0
            st_base, x_base, _ = model.solve(obj_miss, limit, extra_rows=extra_rows, ub_override=zero_cards)
            if x_base is None or st_base != 0 or _budget_exhausted(limit):
                return None
            base_missing = sum(x_base[col] for _, col in model.s_cols)
            base_exact = True

        if model.s_cols:
            extra_rows.append(({col: 1 for _, col in model.s_cols}, None, base_missing))

        # Step 2a: maximize total selected card count K.
        n_cards = len(cards)
        obj_count = np.zeros(n_vars, dtype=float)
        for z_col in model.z_cols:
            obj_count[z_col] = -1.0
        st_cnt, x_cnt, _ = model.solve(obj_count, limit, extra_rows=extra_rows)
        if x_cnt is None:
            return None
        best_x = x_cnt
        incumbent = model.extract(best_x, "feasible", baseline_verified=base_exact)
        if st_cnt != 0 or _budget_exhausted(limit):
            return incumbent

        k_opt = sum(best_x[z_col] for z_col in model.z_cols)
        if k_opt == 0 and not any(g.target for g in groups):
            return BalanceResult({}, Counter(), (), "optimal", baseline_verified=True)

        # Step 2b: lock sum(z) == K and enforce strict lexicographic board order in 16-card chunks.
        lb_fix: dict[int, int] = {}
        ub_fix: dict[int, int] = {}
        if 0 < k_opt < n_cards:
            extra_rows.append((dict.fromkeys(model.z_cols, 1), k_opt, k_opt))
            fixed_ones = 0
            for start in range(0, n_cards, _LEX_CHUNK):
                if fixed_ones == k_opt:
                    for c in range(start, n_cards):
                        ub_fix[model.z_cols[c]] = 0
                    break
                remaining_cards = n_cards - start
                if fixed_ones + remaining_cards == k_opt:
                    for c in range(start, n_cards):
                        lb_fix[model.z_cols[c]] = 1
                    break
                chunk = range(start, min(start + _LEX_CHUNK, n_cards))
                obj_lex = np.zeros(n_vars, dtype=float)
                chunk_len = len(chunk)
                for offset, c in enumerate(chunk):
                    obj_lex[model.z_cols[c]] = -float(1 << (chunk_len - 1 - offset))
                st_lex, x_lex, _ = model.solve(
                    obj_lex, limit, extra_rows=extra_rows, lb_override=lb_fix, ub_override=ub_fix
                )
                if x_lex is not None:
                    best_x = x_lex
                    incumbent = model.extract(best_x, "feasible", baseline_verified=base_exact)
                if x_lex is None or st_lex != 0 or _budget_exhausted(limit):
                    return incumbent
                for c in chunk:
                    if best_x[model.z_cols[c]] > 0:
                        lb_fix[model.z_cols[c]] = 1
                        fixed_ones += 1
                    else:
                        ub_fix[model.z_cols[c]] = 0

        # Step 2c: fix selected cards and minimize total production runs.
        chosen_set = {c for c, z_col in enumerate(model.z_cols) if best_x[z_col] > 0}
        lb_fix = {z_col: 1 for c, z_col in enumerate(model.z_cols) if c in chosen_set}
        ub_fix = {z_col: 0 for c, z_col in enumerate(model.z_cols) if c not in chosen_set}
        st_runs, x_runs, _ = model.solve(
            model.run_objective(), limit, extra_rows=extra_rows, lb_override=lb_fix, ub_override=ub_fix
        )
        if x_runs is None or st_runs != 0 or _budget_exhausted(limit):
            return incumbent if x_runs is None else model.extract(x_runs, "feasible", baseline_verified=base_exact)
        return model.extract(x_runs, "optimal", baseline_verified=base_exact)

    # Case 3: standard balance — minimize total shortage, then minimize total runs.
    if model.s_cols:
        # For wide variant families (e.g., 61/625-variant food), trying the zero-shortage
        # face directly lets presolve prune all out-of-stock variants in one fast pass.
        if any(len(g.variants) >= 16 for g in groups):
            zero_short = {col: 0 for _, col in model.s_cols}
            st_zero, x_zero, _ = model.solve(
                model.run_objective(), limit, extra_rows=extra_rows, ub_override=zero_short
            )
            if x_zero is not None:
                status_zero = "optimal" if st_zero == 0 and not _budget_exhausted(limit) else "feasible"
                return model.extract(x_zero, status_zero)
            if _budget_exhausted(limit):
                return None
        obj_miss = np.zeros(n_vars, dtype=float)
        for _, col in model.s_cols:
            obj_miss[col] = 1.0
        st_miss, x_miss, _ = model.solve(obj_miss, limit, extra_rows=extra_rows)
        if x_miss is None:
            return None
        incumbent = model.extract(x_miss, "feasible")
        if st_miss != 0 or _budget_exhausted(limit):
            return incumbent
        min_missing = sum(x_miss[col] for _, col in model.s_cols)
        extra_rows.append(({col: 1 for _, col in model.s_cols}, None, min_missing))
    else:
        incumbent = None

    mip_floor = _WIDE_MIP_MIN_REMAINING_MS if incumbent is not None and n_vars >= 256 else 0.0
    st_runs, x_runs, _ = model.solve(
        model.run_objective(), limit, extra_rows=extra_rows, mip_min_remaining_ms=mip_floor
    )
    if x_runs is None:
        return incumbent
    final_status = "optimal" if st_runs == 0 and not _budget_exhausted(limit) else "feasible"
    return model.extract(x_runs, final_status)


def _contract_order(model: _BalanceMILP) -> list[int]:
    """Order groups so every consumer precedes all producers of its inputs,
    and each item's restricted producer precedes its unrestricted peer."""
    producers: dict[int | str, list[int]] = defaultdict(list)
    by_item: dict[int | str, dict[bool, int]] = defaultdict(dict)
    for p, g in enumerate(model.groups):
        by_item[g.item][g.restricted] = p
        if g.variants and p not in model.sinks:
            producers[g.item].append(p)
    sorter: TopologicalSorter[int] = TopologicalSorter()
    for p, g in enumerate(model.groups):
        sorter.add(p)
        for costs in g.variants:
            for k in costs:
                for prod in producers.get(k, ()):
                    if prod != p:
                        sorter.add(prod, p)
    for peers in by_item.values():
        p_r = peers.get(True)
        p_u = peers.get(False)
        if p_r is not None and p_u is not None:
            sorter.add(p_u, p_r)
    try:
        return list(sorter.static_order())
    except CycleError:
        return list(range(len(model.groups)))


def _contract_executable(model: _BalanceMILP, x_int: list[int], achieved: Mapping[int, int]) -> list[int] | None:
    """Contract upstream runs top-down so any incumbent has zero orphan production."""
    cand = list(x_int)
    pool = Counter(model.stock)
    need_r: Counter[int | str] = Counter()
    need_u: Counter[int | str] = Counter()
    unrestricted_peer: dict[int | str, int] = {g.item: p for p, g in enumerate(model.groups) if not g.restricted}
    for p in _contract_order(model):
        g = model.groups[p]
        if not g.restricted and (blocked := need_r.pop(g.item, 0)):
            pool[g.item] = max(0, pool[g.item] - blocked)
        req_need = (need_r if g.restricted else need_u).pop(g.item, 0)
        target_p = achieved.get(p, 0)
        if not g.variants:
            pool[g.item] = max(0, pool[g.item] - req_need)
            continue
        used_p = sum(x_int[model.x_cols[p, i]] for i in range(len(g.variants)))
        if p in model.sinks:
            keep = min(used_p, target_p)
            pool[g.item] = max(0, pool[g.item] - req_need)
        else:
            min_needed = max(target_p, req_need - pool[g.item])
            if g.restricted and (unr_need := need_u.get(g.item, 0)):
                p_u = unrestricted_peer.get(g.item)
                avail_u = (
                    sum(x_int[model.x_cols[p_u, i]] for i in range(len(model.groups[p_u].variants)))
                    if p_u is not None and p_u not in model.sinks
                    else 0
                )
                min_needed = max(min_needed, req_need + unr_need - pool[g.item] - avail_u)
            keep = min(used_p, min_needed)
            pool[g.item] = max(0, pool[g.item] + keep - req_need)
        rem = keep
        bucket = need_r if g.restricted else need_u
        for i, costs in enumerate(g.variants):
            col = model.x_cols[p, i]
            take = min(x_int[col], rem)
            cand[col] = take
            rem -= take
            if take:
                for k, cost in costs.items():
                    bucket[k] += cost * take
        if g.exclusive and p in model.u_cols:
            for _, u_col, var_indices in model.u_cols[p]:
                if not any(cand[model.x_cols[p, i]] for i in var_indices):
                    cand[u_col] = 0
    for p, y_col in model.y_cols.items():
        cand[y_col] = achieved[p]
    if not model._verify(cand, model.rows):
        return None
    return cand


def solve_executable_mix(
    groups: Sequence[BalanceGroup],
    stock: Mapping[int, int] | Mapping[str, int] | Mapping[int | str, int],
    limit: TimeLimit,
    *,
    unavailable: Collection[int] = (),
    sinks: Collection[int] = (),
) -> BalanceResult | None:
    """Compute a zero-shortage, zero-orphan executable mix on real stock + arrivals.

    Step 1 maximizes total completed target runs across all requested groups.
    Step 2 locks those target runs and minimizes total upstream production runs.
    Any early-stopped incumbent is contracted top-down and verified before return.
    """
    if _budget_exhausted(limit):
        return None
    if not groups:
        return BalanceResult({}, Counter(), (), "optimal", baseline_verified=True)
    model = _BalanceMILP(
        groups,
        stock,
        allow_shortage=False,
        maximize_targets=True,
        unavailable=unavailable,
        sinks=sinks,
    )
    if any(model.stock.get(k, 0) < 0 for k in model.items):
        return None
    if model.infeasible:
        return None
    if not model.y_cols:
        return BalanceResult({}, Counter(), (), "optimal", baseline_verified=True)

    n_vars = len(model.lb)
    obj_target = np.zeros(n_vars, dtype=float)
    for y_col in model.y_cols.values():
        obj_target[y_col] = -1.0
    eps_x = 0.25 / max(1, sum(model.group_ub))
    if eps_x >= 1e-8:
        for col in model.x_cols.values():
            obj_target[col] += eps_x
    st_t, x_t, _ = model.solve(obj_target, limit)
    if x_t is None:
        return None
    achieved = {p: x_t[y_col] for p, y_col in model.y_cols.items()}
    if not any(achieved.values()):
        return BalanceResult({}, Counter(), (), "optimal" if st_t == 0 else "feasible", baseline_verified=True)

    contracted = _contract_executable(model, x_t, achieved)
    incumbent = model.extract(contracted, "feasible", baseline_verified=True) if contracted is not None else None
    if _budget_exhausted(limit):
        return incumbent

    lb_fix = {y_col: achieved[p] for p, y_col in model.y_cols.items()}
    ub_fix = {y_col: achieved[p] for p, y_col in model.y_cols.items()}
    st_r, x_r, _ = model.solve(model.run_objective(), limit, lb_override=lb_fix, ub_override=ub_fix)
    if x_r is None:
        return incumbent
    if st_r != 0:
        x_r = _contract_executable(model, x_r, achieved)
        if x_r is None:
            return incumbent
    final_status = "optimal" if st_t == 0 and st_r == 0 and not _budget_exhausted(limit) else "feasible"
    return model.extract(x_r, final_status, baseline_verified=True)


def solve_max_craftable(
    groups: Sequence[BalanceGroup],
    stock: Mapping[int, int] | Mapping[str, int] | Mapping[int | str, int],
    limit: TimeLimit,
    *,
    target_group: int,
    base_target: int,
    max_qty: int,
) -> tuple[int, bool, int | None]:
    """Directly maximize additional units of ``target_group`` with zero extra shortage.

    Returns ``(quantity, proven, upper)`` where ``quantity`` is a verified integer
    lower bound and ``upper`` is a proven infeasible upper bound if known.
    """
    if _budget_exhausted(limit):
        return 0, False, None
    if max_qty <= 0:
        return 0, True, 1
    if not 0 <= target_group < len(groups) or not groups[target_group].variants:
        return 0, True, 1
    model = _BalanceMILP(
        groups,
        stock,
        allow_shortage=False,
        capacity_probe=(target_group, base_target, max_qty),
    )
    if any(model.stock.get(k, 0) < 0 for k in model.items):
        return 0, False, None
    if model.infeasible or model.n_col is None:
        return 0, True, 1
    obj = np.zeros(len(model.lb), dtype=float)
    obj[model.n_col] = -1.0
    status, x_int, dual = model.solve(obj, limit)
    if status == 0 and x_int is not None:
        qty = x_int[model.n_col]
        return qty, True, None if qty >= max_qty else qty + 1
    if status == 2:
        return 0, True, 1
    if x_int is not None:
        qty = x_int[model.n_col]
        upper: int | None = None
        if dual is not None:
            cand_upper = ceil(-dual) + 1
            if qty < cand_upper <= max_qty:
                upper = cand_upper
        return qty, False, upper
    return 0, False, None
