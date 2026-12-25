# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from:
# - ortools/pdlp/primal_dual_hybrid_gradient.cc (TakeAdaptiveStep,
#   ComputeNewPrimalWeight, DetermineDistanceBasedRestartChoice)
# - ortools/sat/violation_ls.cc (violation-driven targeted jumps)
# - ortools/set_cover/set_cover_heuristics.cc (greedy + steepest local search)
"""Anytime production and board heuristics on consumer-first DAGs.

Only the integer replay can publish an incumbent. Prices, reduced columns and
batched move scores are hints and need not themselves describe feasible plans.
"""

from collections import Counter, defaultdict

import numpy as np

from .balance import BalanceResult


def _columns(groups, catalog):
    """Map only complete, unfiltered recipe lists to offline column offsets."""
    basis = []
    scales = []
    for g in groups:
        n = len(g.variants)
        ids = range(n)
        scale = np.ones(n)
        if catalog and n and not g.exclusive and g.item in catalog.index:
            a = catalog.arrays
            row = catalog.index[g.item]
            lo, hi = map(int, a["variant_ptr"][row : row + 2])
            if hi - lo == n:
                scale = a["col_scale"][lo:hi]
                mode = int(not g.restricted)
                start, end = a["pareto_ptr"][mode : mode + 2]
                cols = a["pareto_cols"][start:end]
                ids = (cols[np.searchsorted(cols, lo) : np.searchsorted(cols, hi)] - lo).tolist() or ids
        basis.append(ids)
        scales.append(scale)
    return basis, scales


def _relax(groups, stock, ids, scales, catalog, limit):
    """PDHG for min epsilon*runs + positive terminal deficits.

    Net usage <= stock, -production <= -target. Dual prices of terminal
    rows are capped by the unit shortage penalty. A shared item has both
    a restricted cut and a total cut, never two copies of inventory.
    """
    index = {(g.item, g.restricted): p for p, g in enumerate(groups)}
    rhs = [stock.get(g.item, 0) for g in groups]
    prices = [np.inf if g.variants else 1.0 for g in groups]
    rs = [
        catalog.arrays["row_scale"][catalog.index[g.item]] if catalog and g.item in catalog.index else 1.0
        for g in groups
    ]
    rows, cols, vals, cs = [], [], [], []
    for p, g in enumerate(groups):
        if p % 128 == 0 and limit.reached():
            return {}
        floor = len(rhs)
        if g.target and g.variants:
            rhs.append(-g.target)
            prices.append(np.inf)
            rs.append(1.0)
        for i in ids[p]:
            j = len(cs)
            cs.append(scales[p][i])
            entries = [(g.item, -1), *g.variants[i].items()]
            for k, value in entries:
                r = index.get((k, g.restricted), index.get((k, not g.restricted)))
                if r is not None:
                    rows.append(r)
                    cols.append(j)
                    vals.append(value)
                    if g.restricted and (k, False) in index and (k, True) in index:
                        rows.append(index[k, False])
                        cols.append(j)
                        vals.append(value)
            if g.target:
                rows.append(floor)
                cols.append(j)
                vals.append(-1)
    if not cs:
        return {}
    r, c = np.asarray(rows), np.asarray(cols)
    dr, dc = np.asarray(rs), np.asarray(cs)
    v = np.asarray(vals) * dr[r] * dc[c]
    m, n = len(rhs), len(cs)
    # Bound the norm also for dynamic target rows and duplicated license cuts.
    bound = np.sqrt(np.bincount(r, abs(v)).max() * np.bincount(c, abs(v)).max())
    step_size = min(0.99 / bound, float(catalog.arrays["eta"]) if catalog else np.inf)
    dense = None
    if m * n <= 300_000 and max(map(len, ids)) >= 30:
        dense = np.zeros((m, n))
        np.add.at(dense, (r, c), v)
    b = dr * rhs / max(1, max(g.target for g in groups))
    cap = prices / dr
    cost = 0.0001 * dc

    def matvec(vec):
        return dense @ vec if dense is not None else np.bincount(r, v * vec[c], minlength=m)

    def rmatvec(vec):
        return dense.T @ vec if dense is not None else np.bincount(c, v * vec[r], minlength=n)

    # Ported from Solver::TakeAdaptiveStep, ComputeNewPrimalWeight and
    # DetermineDistanceBasedRestartChoice in ortools/pdlp/primal_dual_hybrid_gradient.cc.
    k_nonzero_tol = 1.0e-10
    k_sufficient_reduction = 0.2
    k_smoothing = 0.5
    k_reduction_exp = 0.3
    k_growth_exp = 0.6

    x = np.zeros(n)
    y = np.zeros(m)
    at_y = np.zeros(n)
    x_avg = np.zeros(n)
    y_avg = np.zeros(m)
    avg_weight = 0.0
    x_start = np.zeros(n)
    y_start = np.zeros(m)
    primal_weight = 1.0
    last_restart_dist = np.inf
    last_restart_len = 0
    iters_since_restart = 0
    total_steps = 0

    for outer in range(1, 257):
        if limit.reached():
            break
        accepted = False
        for _ in range(16):
            if limit.reached():
                break
            total_steps += 1
            primal_step = step_size / primal_weight
            dual_step = step_size * primal_weight
            x_new = np.maximum(0.0, x - primal_step * (at_y + cost))
            dx = x_new - x
            usage = matvec(2.0 * x_new - x)
            y_new = np.clip(y + dual_step * (usage - b), 0.0, cap)
            dy = y_new - y
            at_y_new = rmatvec(y_new)
            movement = 0.5 * primal_weight * float(np.dot(dx, dx)) + (0.5 / primal_weight) * float(np.dot(dy, dy))
            if movement <= 1.0e-18:
                x, y, at_y = x_new, y_new, at_y_new
                avg_weight = 0.0
                accepted = True
                break
            nonlinearity = abs(float(np.dot(dx, at_y_new - at_y)))
            step_limit = movement / nonlinearity if nonlinearity > 0.0 else np.inf
            if step_size <= step_limit:
                x, y, at_y = x_new, y_new, at_y_new
                x_avg += step_size * x
                y_avg += step_size * y
                avg_weight += step_size
                iters_since_restart += 1
                accepted = True
            first_term = (
                step_limit if np.isinf(step_limit) else (1.0 - (total_steps + 1.0) ** (-k_reduction_exp)) * step_limit
            )
            second_term = (1.0 + (total_steps + 1.0) ** (-k_growth_exp)) * step_size
            step_size = min(first_term, second_term)
            if accepted:
                break
        if not accepted or (avg_weight == 0.0 and movement <= 1.0e-18):
            break
        if outer % 32 == 0 and avg_weight > 0.0 and iters_since_restart > 0:
            x_bar = x_avg / avg_weight
            y_bar = y_avg / avg_weight
            dp = float(np.linalg.norm(x_bar - x_start))
            dd = float(np.linalg.norm(y_bar - y_start))
            dist = np.sqrt(primal_weight * dp * dp + dd * dd / primal_weight)
            should_restart = last_restart_len == 0 or (
                dist / iters_since_restart < k_sufficient_reduction * (last_restart_dist / last_restart_len)
            )
            if should_restart:
                x, y = x_bar, y_bar
                at_y = rmatvec(y)
                if k_nonzero_tol < dp < 1.0 / k_nonzero_tol and k_nonzero_tol < dd < 1.0 / k_nonzero_tol:
                    unsmoothed = dd / dp
                    primal_weight = float(
                        np.exp(k_smoothing * np.log(unsmoothed) + (1.0 - k_smoothing) * np.log(primal_weight))
                    )
                x_start, y_start = x.copy(), y.copy()
                last_restart_dist = dist
                last_restart_len = iters_since_restart
                x_avg.fill(0.0)
                y_avg.fill(0.0)
                avg_weight = 0.0
                iters_since_restart = 0

    sol = x_avg / avg_weight if avg_weight > 0.0 else x
    weights = sol * dc
    return dict(zip(((p, i) for p, choices in enumerate(ids) for i in choices), weights, strict=True))


def _replay(groups, stock, weights=None, demand=None, fixed=None, limit=None):
    """Round shares by largest remainder, then absorb all upstream shortfalls."""
    pool = Counter(stock)
    pending = Counter(demand)
    reserved = Counter()
    for (k, _), n in pending.items():
        reserved[k] += n
    # Reserve mandatory inputs before a flexible earlier product spends them.
    for g in groups:
        if g.target and len(g.variants) == 1 and not g.exclusive:
            for k, v in g.variants[0].items():
                reserved[k] += v * g.target
    counts, missing, locks = {}, Counter(), set()
    for p, g in enumerate(groups):
        if p % 128 == 0 and limit and limit.reached():
            return None
        # A compact caller may omit the restricted leaf for a kiln product.
        # Settle it before crediting any unrestricted production.
        if not g.restricted and (blocked := pending.pop((g.item, True), 0)):
            missing[g.item] += max(0, blocked - pool[g.item])
            pool[g.item] = max(0, pool[g.item] - blocked)
        key = g.item, g.restricted
        need = pending.pop(key, 0)
        amount = max(g.target, need - pool[g.item])
        if not amount:
            pool[g.item] -= need
            continue
        if not g.variants:
            missing[g.item] += amount
            pool[g.item] = 0
            continue
        options = range(len(g.variants))
        if g.exclusive:
            options = [i for i in options if not locks.intersection(g.exclusive[i])]
            if not options:
                # A competing equipment wave owns this pool, as in exact search.
                if need:
                    return None
                continue
        if fixed and p in fixed and not g.exclusive and sum(fixed[p].values()) == amount:
            split = fixed[p]
        elif len(options) == 1:
            split = {options[0]: amount}
        else:

            def ready(i, g=g, amount=amount):
                return min((max(0, pool[k] - reserved[k]) // v for k, v in g.variants[i].items()), default=amount)

            if g.exclusive:
                chosen = max(options, key=lambda i: (min(amount, ready(i)), weights.get((p, i), 0) if weights else 0))
                options = [i for i in options if g.exclusive[i] == g.exclusive[chosen]]
            shares = [weights.get((p, i), 0.0) for i in options] if weights else []
            total = sum(shares)
            split = {}
            if total > 0:
                raw = [amount * w / total for w in shares]
                split = {i: int(q) for i, q in zip(options, raw, strict=True)}
                for j in sorted(range(len(raw)), key=lambda j: raw[j] % 1, reverse=True)[
                    : amount - sum(split.values())
                ]:
                    split[options[j]] += 1
            else:
                left = amount
                used = Counter()
                for i in options:
                    take = min(
                        [left, *(max(0, pool[k] - reserved[k] - used[k]) // v for k, v in g.variants[i].items())]
                    )
                    if take:
                        split[i] = take
                        for k, v in g.variants[i].items():
                            used[k] += v * take
                        left -= take
                        if not left:
                            break
                if left:

                    def _marginal_shortfall(j, g=g, used=used, left=left):
                        delta = 0
                        stocked = 0
                        for k, v in g.variants[j].items():
                            base = reserved[k] + used[k] - pool[k]
                            delta += max(0, base + v * left) - max(0, base)
                            if pool[k] > 0:
                                stocked += 1
                        return delta, -stocked, j

                    i = min(options, key=_marginal_shortfall)
                    split[i] = split.get(i, 0) + left
        pool[g.item] += amount - need
        for i, qty in split.items():
            if not qty:
                continue
            counts[p, i] = qty
            if g.exclusive:
                locks.update(g.exclusive[i])
            for k, v in g.variants[i].items():
                pending[k, g.restricted] += qty * v
                prepaid = g.target if len(g.variants) == 1 and not g.exclusive else 0
                reserved[k] += (qty - prepaid) * v
    for (k, _), qty in pending.items():
        if qty > pool[k]:
            missing[k] += qty - pool[k]
        pool[k] = max(0, pool[k] - qty)
    return BalanceResult(counts, +missing, (), "feasible")


def _score(result):
    return result.missing.total(), sum(result.counts.values())


def _move_scores(groups, rows, usage, used, stock):
    """Propagate changes through deterministic suppliers before scoring leaves.

    At a branching supplier, price the input itself. Only replay decides
    whether to commit a move involving alternative recipes or shared stock.
    """
    changes = {k: usage[:, j] for k, j in rows.items()}
    runs = np.zeros(len(usage))
    for g in groups:
        if g.item not in changes or len(g.variants) != 1 or g.exclusive:
            continue
        base = used[g.item] - stock.get(g.item, 0)
        delta = np.maximum(g.target, base + changes.pop(g.item)) - max(g.target, base)
        runs += delta
        for k, v in g.variants[0].items():
            changes[k] = changes.get(k, 0) + delta * v
    if not changes:
        return np.zeros(len(usage)), runs
    free = np.array([stock.get(k, 0) - used[k] for k in changes])
    usage = np.column_stack(list(changes.values()))
    deficit = np.maximum(0.0, usage - free).sum(axis=1)
    return deficit - np.maximum(0.0, -free).sum(), runs


def _repair(groups, stock, best, limit):
    """Violation-driven targeted jumps (adapted from ortools/sat/violation_ls.cc).

    Prioritize moves that leave variants consuming violated items (or their
    deterministic consumers) and enter variants that reduce violation or use
    surplus stock. Score transfers in batch, then replay top candidates through
    the full DAG before committing.
    """
    choices = [p for p, g in enumerate(groups) if len(g.variants) > 1 and not g.exclusive]
    if not choices:
        return best
    stalls = 0
    for _ in range(24):
        if limit.reached():
            break
        used = Counter()
        active = defaultdict(dict)
        for (p, i), n in best.counts.items():
            active[p][i] = n
            for k, v in groups[p].variants[i].items():
                used[k] += n * v
        violated = {k for k, v in best.missing.items() if v > 0}
        free_supply = Counter(stock)
        for g in groups:
            if g.target:
                free_supply[g.item] += g.target
        # Propagate violated leaf weights upward through deterministic single-variant suppliers.
        tainted = dict.fromkeys(violated, 1)
        for g in reversed(groups):
            if len(g.variants) == 1 and not g.exclusive:
                w = sum(v * tainted.get(k, 0) for k, v in g.variants[0].items())
                if w:
                    tainted[g.item] = tainted.get(g.item, 0) + w
        candidates = []
        for p in choices:
            g = groups[p]
            n_var = len(g.variants)
            for i in active[p]:
                src_costs = g.variants[i]
                src_weight = sum(v * tainted.get(k, 0) for k, v in src_costs.items())
                if tainted and src_weight == 0:
                    continue
                scored_dests = []
                for dest_i in range(n_var):
                    if dest_i == i:
                        continue
                    dst_costs = g.variants[dest_i]
                    relieved = src_weight - sum(v * tainted.get(k, 0) for k, v in dst_costs.items())
                    surplus = sum(max(0, free_supply[k] - used[k]) for k in dst_costs if k not in src_costs)
                    if (
                        tainted
                        and relieved <= 0
                        and surplus == 0
                        and sum(dst_costs.values()) >= sum(src_costs.values())
                    ):
                        continue
                    scored_dests.append((relieved, surplus, -sum(dst_costs.values()), dest_i))
                scored_dests.sort(reverse=True)
                for _, _, _, dest_i in scored_dests[:24]:
                    candidates.append((p, i, dest_i))
        if not candidates:
            break
        candidates = candidates[:192]
        columns = {}
        for p, i, dest_i in candidates:
            columns.setdefault((p, i), len(columns))
            columns.setdefault((p, dest_i), len(columns))
        inputs = {k for p, i in columns for k in groups[p].variants[i]}
        rows = {k: j for j, k in enumerate(inputs)}
        a = np.zeros((len(rows), len(columns)))
        for (p, i), j in columns.items():
            for k, v in groups[p].variants[i].items():
                a[rows[k], j] = v
        # Evaluate exact jump sizes (1, breakpoint, half, full) for each targeted pair.
        moves = []
        keys = []
        x_rows = []
        for p, i, dest_i in candidates:
            size = active[p][i]
            costs = groups[p].variants[i]
            bp = size
            for k, v in groups[p].variants[dest_i].items():
                extra = v - costs.get(k, 0)
                if extra > 0 and stock.get(k, 0) > used[k]:
                    bp = min(bp, max(1, (stock[k] - used[k]) // extra))
            for n in dict.fromkeys((size, bp, max(1, size // 2), 1)):
                if n <= 0:
                    continue
                row = np.zeros(len(columns))
                row[columns[p, i]] = -n
                row[columns[p, dest_i]] = n
                moves.append((p, i))
                keys.append((p, dest_i))
                x_rows.append(row)
        x = np.asarray(x_rows)
        usage = x @ a.T
        deficit, runs = _move_scores(groups, rows, usage, used, stock)
        improved = False
        for j in np.lexsort((runs, deficit))[:8]:
            if limit.reached():
                return best
            p, i = moves[j]
            _, dest_i = keys[j]
            split = active[p].copy()
            n = int(x[j, columns[p, i]])
            split[i] += n
            split[dest_i] = split.get(dest_i, 0) - n
            trial = _replay(groups, stock, fixed={**active, p: split}, limit=limit)
            if trial and _score(trial) < _score(best):
                best = trial
                improved = True
                break
        stalls = 0 if improved else stalls + 1
        if stalls >= 3:
            break
    return best


def solve_pdlp(groups, stock, limit, *, catalog=None):
    if limit.reached():
        return None
    best = _replay(groups, stock, limit=limit)
    if best is None or limit.reached():
        return best
    basis, scales = _columns(groups, catalog)
    full = [range(len(g.variants)) for g in groups]
    for ids in [basis, full] if any(len(a) < len(b) for a, b in zip(basis, full, strict=True)) else [basis]:
        weights = _relax(groups, stock, ids, scales, catalog, limit)
        if limit.reached():
            return best
        trial = _replay(groups, stock, weights, limit=limit)
        if trial and _score(trial) < _score(best):
            best = trial
        if not best.missing:
            break
    return _repair(groups, stock, best, limit)


def _possible(groups, stock):
    """Optimistic upper bound on craftable quantity per ``(item, restricted)``."""
    possible = {}
    for g in reversed(groups):
        cap = stock.get(g.item, 0)
        for costs in g.variants:
            cap += min(
                (possible.get((k, g.restricted), stock.get(k, 0)) // v for k, v in costs.items()),
                default=g.target,
            )
        possible[g.item, g.restricted] = cap
    return possible


def _board_scores(groups, stock, lines, licensed, masks, limit):
    """Propagate a whole batch of card sets along the same production DAG."""
    possible = _possible(groups, stock)
    demand = defaultdict(lambda: np.zeros(len(masks), dtype=np.int64))
    pool = dict(stock)
    for j, (k, n) in enumerate(lines):
        demand[k, not licensed] += masks[:, j] * n
    deficit = np.zeros(len(masks), dtype=np.int64)
    for p, g in enumerate(groups):
        if p % 32 == 0 and limit.reached():
            return None
        need = demand.pop((g.item, g.restricted), 0)
        free = pool.get(g.item, 0)
        amount = np.maximum(g.target, need - free)
        if not g.variants:
            deficit += amount
            pool[g.item] = np.maximum(0, free - need)
            continue
        pool[g.item] = free + amount - need
        left = amount
        if len(g.variants) == 1:
            for k, v in g.variants[0].items():
                demand[k, g.restricted] += left * v
            continue
        for pass_index in range(2):
            for i, costs in enumerate(g.variants):
                if i and i % 32 == 0 and limit.reached():
                    return None
                take = left
                for k, v in costs.items():
                    avail = stock.get(k, 0) if pass_index == 0 else possible.get((k, g.restricted), stock.get(k, 0))
                    take = np.minimum(take, np.maximum(0, avail - demand[k, g.restricted]) // v)
                if not np.any(take):
                    continue
                for k, v in costs.items():
                    demand[k, g.restricted] += take * v
                left = left - take
                if not np.any(left):
                    break
            if not np.any(left):
                break
        if np.any(left):
            # Assign any remaining demand to the variant with the smallest optimistic shortfall.
            shortfalls = np.column_stack(
                [
                    sum(
                        np.maximum(
                            0,
                            demand[k, g.restricted] + left * v - possible.get((k, g.restricted), stock.get(k, 0)),
                        )
                        for k, v in costs.items()
                    )
                    for costs in g.variants
                ]
            )
            chosen = np.argmin(shortfalls, axis=1)
            for i, costs in enumerate(g.variants):
                take = np.where(chosen == i, left, 0)
                if np.any(take):
                    for k, v in costs.items():
                        demand[k, g.restricted] += take * v
    for (k, _), n in demand.items():
        deficit += np.maximum(0, n - pool.get(k, 0))
    return deficit


def select_orders_heuristic(groups, stock, limit, *, cards, licensed=False):
    """Deterministic greedy construction + steepest-ascent local search
    (adapted from ortools/set_cover/set_cover_heuristics.cc).
    """
    from .balance import _exact_component

    n = len(cards)
    if not n or limit.reached():
        return None
    if any(g.target for g in groups):
        base_limit = limit.nested(share=0.5)
        baseline = _exact_component(
            groups, stock, base_limit, cards=(), licensed=licensed, exact_only=False, first_feasible=False
        )
        if (baseline is None or base_limit.stopped) and base_limit.local_timeout and not limit.reached():
            retry_base = limit.nested(share=0.5)
            retry_res = _exact_component(
                groups, stock, retry_base, cards=(), licensed=licensed, exact_only=False, first_feasible=False
            )
            if retry_res is not None and not retry_base.stopped:
                baseline = retry_res
                base_limit = retry_base
        base_exact = baseline is not None and not base_limit.stopped
        base_missing = baseline.missing.total() if baseline and base_exact else 0
    else:
        base_exact = True
        base_missing = 0
    scores = _board_scores(groups, stock, cards, licensed, np.zeros((1, n), dtype=bool), limit)
    if scores is None:
        return None
    base_penalty = scores[0]
    unit = {}
    for g in reversed(groups):
        unit[g.item, g.restricted] = min(
            (sum(v * unit.get((k, g.restricted), 1.0) for k, v in costs.items()) for costs in g.variants), default=1.0
        )
    cost = np.array(
        [max(0, q - stock.get(k, 0)) * unit.get((k, not licensed), 1.0) + q / (1 + stock.get(k, 0)) for k, q in cards]
    )
    # Verify each distinct (item, qty) with replay and bounded exact search instead of
    # trusting _board_scores as a hard feasibility filter.
    distinct = list(dict.fromkeys(cards))
    feasible_by_key = {}
    best = None
    card_exact_only = not base_exact or base_missing == 0
    card_max_missing = base_missing if base_exact else 0
    for idx, (k, q) in enumerate(distinct):
        if limit.reached():
            break
        trial = _replay(groups, stock, demand=Counter({(k, not licensed): q}), limit=limit)
        if trial and ((base_exact and trial.missing.total() <= base_missing) or not trial.missing):
            feasible_by_key[k, q] = True
            if best is None:
                pos = cards.index((k, q))
                trial.selected = (pos,)
                best = trial
            continue
        left_distinct = len(distinct) - idx
        single_limit = limit.nested(share=1.0 / left_distinct)
        exact = _exact_component(
            groups,
            stock,
            single_limit,
            cards=((k, q),),
            licensed=licensed,
            exact_only=card_exact_only,
            first_feasible=True,
            max_missing=card_max_missing,
        )
        if exact and exact.selected and ((base_exact and exact.missing.total() <= base_missing) or not exact.missing):
            feasible_by_key[k, q] = True
            if best is None:
                pos = cards.index((k, q))
                exact.selected = (pos,)
                best = exact
        elif not base_exact or single_limit.stopped or (exact and exact.selected):
            feasible_by_key[k, q] = None
        else:
            feasible_by_key[k, q] = False
    # Re-check cards that only exhausted their initial per-card slice while parent budget remains.
    pending = [card for card in distinct if feasible_by_key.get(card) is None]
    if pending and base_exact and not limit.reached():
        for idx, (k, q) in enumerate(pending):
            if limit.reached():
                break
            left_pending = len(pending) - idx
            retry_limit = (
                limit if left_pending == 1 or limit.remaining_ms() is None else limit.nested(share=1.0 / left_pending)
            )
            exact = _exact_component(
                groups,
                stock,
                retry_limit,
                cards=((k, q),),
                licensed=licensed,
                exact_only=card_exact_only,
                first_feasible=True,
                max_missing=card_max_missing,
            )
            if exact and exact.selected and exact.missing.total() <= base_missing:
                feasible_by_key[k, q] = True
                if best is None:
                    pos = cards.index((k, q))
                    exact.selected = (pos,)
                    best = exact
            elif not retry_limit.stopped and not (exact and exact.selected):
                feasible_by_key[k, q] = False
    unproven = not base_exact or any(feasible_by_key.get(card) is None for card in distinct)
    if best is None:
        if not unproven and not limit.reached():
            return BalanceResult({}, Counter(), (), "optimal")
        return None
    valid = np.array([feasible_by_key.get(card) is not False for card in cards], dtype=bool)
    valid_count = int(valid.sum())
    cost[~valid] = np.inf
    # Phase 1: deterministic density-ordered greedy construction (prefix masks).
    order = np.argsort(cost, kind="stable")
    valid_order = order[:valid_count]
    prefixes = np.zeros((valid_count, n), dtype=bool)
    for k in range(valid_count):
        prefixes[k, valid_order[: k + 1]] = True
    penalty = _board_scores(groups, stock, cards, licensed, prefixes, limit)
    if penalty is not None:
        feasible_rows = np.flatnonzero(penalty <= base_penalty)
        for j in feasible_rows[::-1][:8]:
            selected = tuple(sorted(np.flatnonzero(prefixes[j]).tolist()))
            if best and (-len(selected), selected) >= (-len(best.selected), best.selected):
                continue
            demand = Counter()
            for i in selected:
                k, q = cards[i]
                demand[k, not licensed] += q
            trial = _replay(groups, stock, demand=demand, limit=limit)
            if trial and trial.missing.total() <= base_missing:
                trial.selected = selected
                best = trial

    # Phase 2: deterministic steepest-ascent local search (1-add, 2-add/1-drop, 1-for-1).
    for _ in range(16):
        if limit.reached() or not best or len(best.selected) == valid_count:
            break
        base = np.zeros(n, dtype=bool)
        base[list(best.selected)] = True
        inside, outside = np.flatnonzero(base), np.flatnonzero(~base & valid)
        if not len(outside):
            break
        rows = []
        # Try every single addition.
        for o in outside:
            m = base.copy()
            m[o] = True
            rows.append(m)
        # Try deterministic 1-drop + 2-add exchanges (strictly increasing selected count)
        # prioritizing cheapest outside cards and costliest inside cards.
        top_out = outside[np.argsort(cost[outside], kind="stable")[:16]]
        top_in = inside[np.argsort(-cost[inside], kind="stable")[:16]]
        if len(top_out) >= 2:
            for d in top_in:
                for a_idx in range(len(top_out)):
                    for b_idx in range(a_idx + 1, len(top_out)):
                        m = base.copy()
                        m[d] = False
                        m[top_out[a_idx]] = True
                        m[top_out[b_idx]] = True
                        rows.append(m)
                        if len(rows) >= 1024:
                            break
                    if len(rows) >= 1024:
                        break
                if len(rows) >= 1024:
                    break
        masks = np.asarray(rows, dtype=bool)
        penalty = _board_scores(groups, stock, cards, licensed, masks, limit)
        if penalty is None:
            break
        size = masks.sum(axis=1)
        candidates = np.flatnonzero((penalty <= base_penalty) & (size > len(best.selected)))
        improved = False
        for j in candidates[np.argsort(-size[candidates], kind="stable")[:8]]:
            selected = tuple(np.flatnonzero(masks[j]).tolist())
            if (-len(selected), selected) >= (-len(best.selected), best.selected):
                continue
            demand = Counter()
            for i in selected:
                k, q = cards[i]
                demand[k, not licensed] += q
            trial = _replay(groups, stock, demand=demand, limit=limit)
            if trial and trial.missing.total() <= base_missing:
                trial.selected = selected
                best = trial
                improved = True
                break
        if not improved:
            break
    best.baseline_verified = base_exact
    return best
