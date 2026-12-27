"""Rail layout from a population grid and peak coordinates.
Run with Python 3.12, NumPy, SciPy and Numba. All costs and coordinates use km.
"""

import json
import math
import sys
import numpy as np
from numba import njit
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree


@njit
def objective(
    edges,
    count,
    endpoints,
    lengths,
    inv,
    ids,
    offsets,
    pop,
    detour_limit,
    vulnerable,
    value,
    target,
):
    """All-pairs distance, vulnerability and unique catchment per alignment."""
    n = len(inv)
    a = np.full((n, n), 1.0e6)
    degree = np.zeros(n, np.int32)
    adj = np.empty((n, n), np.int32)
    seen = np.zeros(len(pop), np.uint8)
    length, covered = 0.0, 0.0
    for t in range(count):
        e = edges[t]
        u, v = endpoints[e]
        adj[u, degree[u]] = v
        adj[v, degree[v]] = u
        degree[u] += 1
        degree[v] += 1
        a[u, v] = a[v, u] = lengths[e]
        length += lengths[e]
        for z in range(offsets[e], offsets[e + 1]):
            cell = ids[z]
            if not seen[cell]:
                covered += pop[cell]
                seen[cell] = 1
    # Also detect disconnected mutations before computing shortest paths.
    stack = np.empty(n, np.int32)
    parent = np.full(n, -1, np.int32)
    depth = np.zeros(n, np.int32)
    low = np.zeros(n, np.int32)
    cursor = np.zeros(n, np.int32)
    stack[0] = 0
    depth[0] = low[0] = 1
    top = 0
    ct = 1
    bridge = 0.0
    while top >= 0:
        u = stack[top]
        if cursor[u] == degree[u]:
            top -= 1
            p = parent[u]
            if p >= 0:
                if low[u] > depth[p]:
                    bridge += a[u, p]
                low[p] = min(low[p], low[u])
        else:
            v = adj[u, cursor[u]]
            cursor[u] += 1
            if not depth[v]:
                parent[v] = u
                depth[v] = low[v] = depth[u] + 1
                ct += 1
                top += 1
                stack[top] = v
            elif parent[u] != v:
                low[u] = min(low[u], depth[v])
    if ct < n:
        return 1.0e9
    for k in range(n):
        a[k, k] = 0.0
        for i in range(n):
            via = a[i, k]
            if via < 1.0e6:
                for j in range(n):
                    a[i, j] = min(a[i, j], via + a[k, j])
    det = 0.0
    for i in range(n):
        for j in range(i):
            det += a[i, j] * inv[i, j]
    det *= 2.0 / (n * (n - 1))
    return (
        length
        + 2.6 * max(bridge - vulnerable * length, 0.0)
        + 740.0 * max(det - detour_limit, 0.0)
        + 38.0 * det
        + value * max(0.0, target - covered)
    )


@njit
def grow(
    seed,
    init,
    endpoints,
    lengths,
    inv,
    ids,
    offsets,
    pop,
    limit,
    vulnerable,
    value,
    target,
    iterations,
):
    """Fixed-step annealing with addition, removal, and endpoint moves."""
    np.random.seed(seed)
    m = len(endpoints)
    active = np.zeros(m, np.uint8)
    edges = np.zeros(m, np.int32)
    count = len(init)
    edges[:count] = init
    active[init] = 1
    local = np.empty((len(inv), len(inv)), np.int32)
    degree = np.zeros(len(inv), np.int32)
    for e in range(m):
        u, v = endpoints[e]
        local[u, degree[u]] = local[v, degree[v]] = e
        degree[u] += 1
        degree[v] += 1
    best = edges[:count].copy()
    energy = record = objective(
        edges,
        count,
        endpoints,
        lengths,
        inv,
        ids,
        offsets,
        pop,
        limit,
        vulnerable,
        value,
        target,
    )
    for step in range(iterations):
        temp = 3.9 * (0.015 ** (step / iterations))
        mode = np.random.random()
        i = np.random.randint(count)
        old = edges[i]
        c = count
        if mode < 0.21:
            if count <= len(inv) - 1:
                continue
            c -= 1
            edges[i] = edges[c]
            new = -1
        else:
            if mode < 0.41 or mode > 0.87:
                new = np.random.randint(m)
            else:
                u = endpoints[old, np.random.randint(2)]
                new = local[u, np.random.randint(degree[u])]
            if active[new]:
                continue
            if mode < 0.41:
                edges[c] = new
                c += 1
            else:
                edges[i] = new
        cost = objective(
            edges,
            c,
            endpoints,
            lengths,
            inv,
            ids,
            offsets,
            pop,
            limit,
            vulnerable,
            value,
            target,
        )
        if cost < energy or np.random.random() < math.exp((energy - cost) / temp):
            if c <= count:
                active[old] = 0
            if new >= 0:
                active[new] = 1
            count, energy = c, cost
            if cost < record:
                best = edges[:c].copy()
                record = cost
        else:
            edges[i] = old
    return record, best


def corridor(X, a, b):
    vec = b - a
    off = X - a
    f = np.clip((off[:, 0] * vec[0] + off[:, 1] * vec[1]) / np.sum(vec * vec), 0, 1)
    gap = off - vec * f[:, None]
    return np.flatnonzero(np.sum(gap * gap, axis=1) <= 0.9992)


def spine(P, X, w, goal, stretch, risk, price, steps=81000):
    dist = cdist(P, P)
    nbr = np.argsort(dist, axis=1, kind="stable")[:, 1:11]
    pairs = {tuple(sorted((i, int(j)))) for i, near in enumerate(nbr) for j in near}
    tree = minimum_spanning_tree(dist).tocoo()
    mst = [tuple(sorted((int(i), int(j)))) for i, j in zip(tree.row, tree.col)]
    links = sorted(pairs.union(mst))
    ix = {e: i for i, e in enumerate(links)}
    init = np.array([ix[e] for e in mst], dtype=np.int32)
    pts = [corridor(X, P[i], P[j]) for i, j in links]
    off = np.cumsum([0] + [len(c) for c in pts])
    inv = 1.0 / np.maximum(0.00001, dist)
    e = np.array(links, dtype=np.int32)
    args = (
        init,
        e,
        dist[e[:, 0], e[:, 1]],
        inv,
        np.concatenate(pts),
        off,
        w,
        stretch,
        risk,
        price,
        goal,
        steps,
    )
    runs = [grow(s, *args) for s in [74, 715, 3019, 300, 910, 4310, 555, 411, 118]]
    return [[links[int(i)] for i in ids] for _, ids in runs]


@njit
def sqgap(x, y, u, v, p, q):
    dx, dy = p - u, q - v
    r = max(0.0, min(1.0, ((x - u) * dx + (y - v) * dy) / max(1.0e-18, dx * dx + dy * dy)))
    a, b = u + r * dx, v + r * dy
    return (x - a) ** 2 + (y - b) ** 2, a, b


@njit
def bend(X, w, cover, a, b, cap, price):
    # A single elbow per alignment. Approximate the ellipse defined by the
    # allowed extra distance with repeated perpendicular cross-sections.
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    gain, best = 0.0, a.copy()
    for along in range(1, 16):
        t = along / 16.0
        for off in range(-32, 33):
            z = 0.061 * off
            if off == 0:
                continue
            extra = math.hypot(length * t, z) + math.hypot(length * (1 - t), z) - length
            if extra > cap:
                continue
            x = a[0] + t * dx - z * dy / length
            y = a[1] + t * dy + z * dx / length
            if abs(x) > 30 or abs(y) > 30:
                continue
            val = -0.33 * extra / price
            for i in range(len(w)):
                if cover[i]:
                    continue
                u, v = X[i]
                if (
                    sqgap(u, v, a[0], a[1], x, y)[0] < 0.9992
                    or sqgap(u, v, b[0], b[1], x, y)[0] < 0.9992
                ):
                    val += w[i]
            if val > gain:
                gain = val
                best[0], best[1] = x, y
    return best


def adjust(nodes, links, X, w, goal, price):
    # Count catchments once even when several lines reach a cell.
    touched = [corridor(X, nodes[i], nodes[j]) for i, j in links]
    cover = np.bincount(np.concatenate(touched), minlength=len(w))
    out = []
    for i, (start, r) in enumerate(links):
        a, b = nodes[start], nodes[r]
        cap = min(0.44, 0.057 * math.dist(a, b))
        if w[cover > 0].sum() < goal:
            pick = np.flatnonzero(
                np.all((X > np.minimum(a, b) - 3.1) & (X < np.maximum(a, b) + 3.1), axis=1)
            )
            cover[touched[i]] -= 1
            c = bend(X[pick], w[pick], cover[pick], a, b, cap, price)
            if not np.array_equal(a, c):
                out.extend([(start, len(nodes)), (len(nodes), r)])
                nodes.append(c)
                cover[corridor(X, a, c)] += 1
                cover[corridor(X, c, b)] += 1
                continue
            cover[touched[i]] += 1
        out.append((start, r))
    return out, cover


@njit
def closest(X, edges):
    gaps = np.full(len(X), 1.0e12)
    feet = np.zeros((len(X), 2))
    refs = np.zeros(len(X), np.int32)
    for i in range(len(X)):
        x, y = X[i]
        for e in range(len(edges)):
            u, v, p, q = edges[e]
            d, a, b = sqgap(x, y, u, v, p, q)
            if d < gaps[i]:
                gaps[i], feet[i, 0], feet[i, 1], refs[i] = d, a, b, e
    return np.sqrt(gaps), feet, refs


@njit
def extension(X, w, feet, ix, left):
    """Test a short branch from the nearest track, ranking new riders per km."""
    best = 0.0
    winner = -1
    pos = np.zeros(2)
    for i in ix:
        a, b = feet[i]
        x, y = X[i]
        angle = math.atan2(b - y, a - x)
        # Only inspect the cells in a box around a potential branch.
        lo = np.searchsorted(X[:, 0], min(a, x) - 2.01)
        hi = np.searchsorted(X[:, 0], max(a, x) + 2.01)
        for k in range(-7, 8):
            u = x + 0.997 * math.cos(angle + 0.133 * k)
            v = y + 0.997 * math.sin(angle + 0.133 * k)
            if abs(u) > 30 or abs(v) > 30:
                continue
            length = math.hypot(u - a, v - b)
            if length < 0.005:
                continue
            ratio = 0.0
            for j in range(lo, hi):
                if X[j, 1] < min(b, v) - 1 or X[j, 1] > max(b, v) + 1:
                    continue
                if sqgap(X[j, 0], X[j, 1], a, b, u, v)[0] < 0.9992:
                    ratio += w[j]
            quality = min(left, ratio) / (length + 0.075)
            if quality > best:
                best, winner = quality, i
                pos[0], pos[1] = u, v
    return winner, pos


def serve(nodes, links, X, w, cover, goal):
    sort = np.argsort(X[:, 0], kind="stable")
    left = sort[cover[sort] == 0]
    for _ in range(450):
        gap = float(goal - 1.0 + w[left].sum())
        if gap <= 0:
            break
        edges = np.array([(*nodes[i], *nodes[j]) for i, j in links])
        dist, feet, refs = closest(X[left], edges)
        candidates = np.argsort(-w[left] / np.maximum(0.18, dist - 0.82), kind="stable")[:220]
        i, pos = extension(X[left], w[left], feet, candidates, gap)
        if i < 0:
            break
        a = feet[i]
        e = int(refs[i])
        start, r = links[e]
        if math.dist(nodes[start], a) < 1.0e-7:
            foot = start
        elif math.dist(nodes[r], a) < 1.0e-7:
            foot = r
        else:
            foot = len(nodes)
            nodes.append(a)
            links[e] = (start, foot)
            links.append((foot, r))
        links.append((foot, len(nodes)))
        nodes.append(pos)
        keep = np.ones(len(left), dtype=bool)
        keep[corridor(X[left], a, pos)] = False
        left = left[keep]


def layout(city):
    P = np.array(city["peaks"], dtype=float)
    pts = np.array(city["people"], dtype=float)
    X, w = pts[:, :2].copy(), pts[:, 2] / pts[:, 2].sum()
    if len(P) < 2:
        raise ValueError("At least two peaks required")
    # Increase the price of isolated branches where population is spread
    # across several centres. Permit longer feeders in a compact city.
    mass = ((cdist(P, X) < 2.0) * w).sum(axis=1)
    core = float(np.clip((np.percentile(mass, 90) - 0.019) / 0.014, 0.0, 1.0))
    # Estimate the mass of dense corridors. The source grid has constant
    # row spacing and a slightly different east-west scale at each latitude.
    ys = np.unique(X[:, 1])
    dy = np.median(np.diff(ys)) if len(ys) > 1 else 1.0
    runs = [np.diff(np.sort(X[X[:, 1] == y, 0])) for y in ys]
    dx = np.median(np.concatenate(runs)) if len(ys) < len(X) else 1.0
    dense = w[pts[:, 2] >= 3000 * dx * dy].sum()
    goal = float(np.clip(0.043 + 0.955 * dense, 0.575, 0.752))
    stretch = 1.316 + 0.072 * core
    risk = 0.018 + 0.21 * core**2 + 0.082 * core * max(0.0, min(1.0, (0.70 - dense) * 7.0))
    price = 214.0 - 169.0 * core
    choices = spine(P, X, w, goal, stretch, risk, price)
    return min((expand(P, X, w, goal, price, links) for links in choices), key=lambda t: t[0])[
        1
    ]


def expand(P, X, w, goal, price, links):
    nodes = list(P)
    links, cover = adjust(nodes, links, X, w, goal, price)
    serve(nodes, links, X, w, cover, goal)
    length = sum(math.dist(nodes[i], nodes[j]) for i, j in links)
    return length, dict(
        nodes=[p.tolist() for p in nodes], links=links, peaks=list(range(len(P)))
    )


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        network = layout(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(network, f)
