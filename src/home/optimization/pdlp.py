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
    eta = min(0.99 / bound, float(catalog.arrays["eta"]) if catalog else np.inf)
    dense = None
    if m * n <= 300_000 and max(map(len, ids)) >= 30:
        dense = np.zeros((m, n))
        np.add.at(dense, (r, c), v)
    b = dr * rhs / max(1, max(g.target for g in groups))
    cap = prices / dr
    x, y = np.zeros(n), np.zeros(m)
    avg = np.zeros(n)
    for _ in range(192):
        if limit.reached():
            break
        grad = dense.T @ y if dense is not None else np.bincount(c, v * y[r], minlength=n)
        new = np.maximum(0.0, x - eta * (grad + 0.0001 * dc))
        point = 2 * new - x
        usage = dense @ point if dense is not None else np.bincount(r, v * point[c], minlength=m)
        y = np.clip(y + eta * (usage - b), 0.0, cap)
        x = new
        avg += x
    weights = avg * dc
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
                    i = min(
                        options,
                        key=lambda j: sum(
                            max(0, v * left + reserved[k] + used[k] - pool[k]) for k, v in g.variants[j].items()
                        ),
                    )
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
    """Score 192 transfers in compressed input space. Replay winning moves
    through the DAG so a change of intermediate runs cannot hide a deficit.
    """
    rng = np.random.default_rng(42)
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
        sources = [(p, i) for p in choices for i in active[p]]
        if not sources:
            break
        moves = [sources[j] for j in rng.integers(len(sources), size=192)]
        sizes = [len(groups[p].variants) for p, _ in moves]
        dest = rng.integers(1, sizes)
        keys = [(p, (i + int(d)) % n) for (p, i), d, n in zip(moves, dest, sizes, strict=True)]
        columns = {key: j for j, key in enumerate(dict.fromkeys(moves + keys))}
        inputs = {k for p, i in columns for k in groups[p].variants[i]}
        rows = {k: j for j, k in enumerate(inputs)}
        a = np.zeros((len(rows), len(columns)))
        for (p, i), j in columns.items():
            for k, v in groups[p].variants[i].items():
                a[rows[k], j] = v
        x = np.zeros((len(moves), len(columns)))
        for j, ((p, i), key) in enumerate(zip(moves, keys, strict=True)):
            size = active[p][i]
            n = (1, max(1, size // 2), size, size)[j % 4]
            if j % 4 == 3:
                # Try the breakpoint at which a replacement stack runs out.
                costs = groups[p].variants[i]
                for k, v in groups[p].variants[key[1]].items():
                    extra = v - costs.get(k, 0)
                    if extra > 0 and stock.get(k, 0) > used[k]:
                        n = min(n, max(1, (stock[k] - used[k]) // extra))
            x[j, columns[p, i]] = -n
            x[j, columns[key]] = n
        usage = x @ a.T
        deficit, runs = _move_scores(groups, rows, usage, used, stock)
        improved = False
        for j in np.lexsort((runs, deficit))[:6]:
            if limit.reached():
                return best
            if deficit[j] > 0 or (deficit[j] == 0 and runs[j] >= 0):
                break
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
    """Density prefixes followed by randomized 1/2 exchanges and additions."""
    from .balance import _exact_component
    from .limits import TimeLimit

    n = len(cards)
    if not n or limit.reached():
        return None
    rng = np.random.default_rng(7)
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
    unproven = False
    for idx, (k, q) in enumerate(distinct):
        if limit.reached():
            unproven = True
            break
        trial = _replay(groups, stock, demand=Counter({(k, not licensed): q}), limit=limit)
        if trial and not trial.missing:
            feasible_by_key[k, q] = True
            if best is None:
                pos = cards.index((k, q))
                trial.selected = (pos,)
                best = trial
            continue
        remaining = limit.remaining_ms()
        left_distinct = len(distinct) - idx
        cap = 30.0 if remaining is None else min(30.0, max(1.0, remaining * 0.5 / left_distinct))
        single_limit = TimeLimit(cap, cancel=limit.reached)
        exact = _exact_component(
            groups,
            stock,
            single_limit,
            cards=((k, q),),
            licensed=licensed,
            exact_only=False,
            first_feasible=True,
        )
        if exact and exact.selected and not exact.missing:
            feasible_by_key[k, q] = True
            if best is None:
                pos = cards.index((k, q))
                exact.selected = (pos,)
                best = exact
        elif single_limit.stopped:
            feasible_by_key[k, q] = None
            unproven = True
        else:
            feasible_by_key[k, q] = False
    if best is None:
        if not unproven and not limit.reached():
            return BalanceResult({}, Counter(), (), "optimal")
        return None
    valid = np.array([feasible_by_key.get(card) is not False for card in cards], dtype=bool)
    if not np.any(valid):
        return best
    cost[~valid] = np.inf
    # Seed a skip-on-conflict greedy solution even if repeated cards for a
    # depleted item appear before cheaper feasible combinations elsewhere.
    greedy = np.zeros(n, dtype=bool)
    free = Counter(stock)
    baseline = _replay(groups, stock, limit=limit)
    if baseline is None:
        return best
    for (p, i), runs in baseline.counts.items():
        for k, v in groups[p].variants[i].items():
            free[k] -= runs * v
    for j in np.argsort(cost, kind="stable"):
        k, q = cards[j]
        if valid[j] and free[k] >= q:
            greedy[j] = True
            free[k] -= q
    width = 1024
    order = np.lexsort((cost, ~greedy))
    rank = np.argsort(order)
    valid_count = int(valid.sum())
    sizes = np.arange(width) % (valid_count + 1)
    masks = rank < sizes[:, None]
    start = min(valid_count + 1, width)
    random_order = np.argsort(cost * rng.uniform(0.2, 2.0, (width - start, n)), axis=1)
    masks[start:] = np.argsort(random_order, axis=1) < sizes[start:, None]
    for _ in range(5):
        penalty = _board_scores(groups, stock, cards, licensed, masks, limit)
        if penalty is None:
            break
        size = masks.sum(axis=1)
        candidates = np.flatnonzero((penalty == 0) & (size > 0))
        for j in candidates[np.argsort(-size[candidates], kind="stable")[:8]]:
            selected = tuple(np.flatnonzero(masks[j]).tolist())
            if best and (-len(selected), selected) >= (-len(best.selected), best.selected):
                continue
            demand = Counter()
            for i in selected:
                k, q = cards[i]
                demand[k, not licensed] += q
            trial = _replay(groups, stock, demand=demand, limit=limit)
            if trial and not trial.missing:
                trial.selected = selected
                best = trial
        if limit.reached() or not best or len(best.selected) == valid_count:
            break
        base = np.zeros(n, dtype=bool)
        base[list(best.selected)] = True
        inside, outside = np.flatnonzero(base), np.flatnonzero(~base & valid)
        if not len(outside):
            break
        masks[:] = base
        # Include every single addition, then exchange up to two cards,
        # with one extra addition in half of the neighborhoods.
        rows = np.arange(width)
        masks[rows, outside[rows % len(outside)]] = True
        exchange = np.where(rows < len(outside), 0, rows % 3)
        for depth in (1, 2):
            subset = rows[exchange >= depth]
            masks[subset, rng.choice(inside, len(subset))] = False
            extra = rows[exchange + rows % 2 >= depth + 1]
            masks[extra, rng.choice(outside, len(extra))] = True
    return best
