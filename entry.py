"""Rail layout from a population grid and peak coordinates.
Run with Python 3.12, NumPy, SciPy, NetworkX and Numba. All costs and coordinates use km.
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
    r = max(
        0.0, min(1.0, ((x - u) * dx + (y - v) * dy) / max(1.0e-18, dx * dx + dy * dy))
    )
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
                np.all(
                    (X > np.minimum(a, b) - 3.1) & (X < np.maximum(a, b) + 3.1), axis=1
                )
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
        candidates = np.argsort(
            -w[left] / np.maximum(0.18, dist - 0.82), kind="stable"
        )[:220]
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


@njit
def improve(nodes, edges, X, w, fixed, goal, price, sweeps):
    """Move one free vertex at a time and count changes to the union of walksheds."""
    n = len(nodes)
    m = len(w)
    degree = np.zeros(n, np.int32)
    adj = np.empty((n, n), np.int32)
    cover = np.zeros(m, np.int32)
    for a, b in edges:
        adj[a, degree[a]] = b
        adj[b, degree[b]] = a
        degree[a] += 1
        degree[b] += 1
        for j in range(m):
            if (
                sqgap(
                    X[j, 0], X[j, 1], nodes[a, 0], nodes[a, 1], nodes[b, 0], nodes[b, 1]
                )[0]
                < 0.999
            ):
                cover[j] += 1
    mass = w[cover > 0].sum()
    relevant = np.empty(m, np.int32)
    walk = np.array(
        [(math.cos(i * math.pi / 12), math.sin(i * math.pi / 12)) for i in range(24)]
    )
    for s in range(sweeps):
        radius = (
            0.5,
            0.33,
            0.22,
            0.15,
            0.1,
            0.065,
            0.04,
            0.024,
            0.014,
            0.008,
            0.004,
            0.002,
        )[min(s, 11)]
        for z in range(fixed, n):
            v = z if s % 2 == 0 else n - 1 - z + fixed
            x, y = nodes[v]
            nb = adj[v, : degree[v]]
            if len(nb) == 0:
                continue
            # Reposition bends and junctions. A terminal can retract to its parent.
            count = 0
            old = 0.0
            mx = 0.0
            my = 0.0
            for u in nb:
                a, b = nodes[u]
                old += math.hypot(x - a, y - b)
                mx += a / len(nb)
                my += b / len(nb)
            for j in range(m):
                px, py = X[j]
                if abs(px - x) > old + 2.1 or abs(py - y) > old + 2.1:
                    continue
                close = False
                for u in nb:
                    a, b = nodes[u]
                    d = sqgap(px, py, x, y, a, b)[0]
                    if d < 0.999:
                        cover[j] -= 1
                        if cover[j] == 0:
                            mass -= w[j]
                    if d < 4.21:
                        close = True
                if close and not cover[j]:
                    relevant[count] = j
                    count += 1
            best = 1.0e15
            bx = x
            by = y
            need = max(goal - mass, 0.0)
            # First proposal is the unchanged vertex, the second straightens a bend.
            for t in range(-2, 48):
                if t == -2:
                    ax, ay = x, y
                elif t == -1:
                    ax, ay = mx, my
                    if len(nb) > 1 and math.hypot(ax - x, ay - y) > 1.0:
                        continue
                else:
                    r = radius if t < 24 else radius * 0.38
                    ax, ay = x + r * walk[t % 24][0], y + r * walk[t % 24][1]
                if abs(ax) > 30.2 or abs(ay) > 30.2:
                    continue
                length = 0.0
                for u in nb:
                    length += math.hypot(ax - nodes[u, 0], ay - nodes[u, 1])
                if length > old + 0.22:
                    continue
                got = 0.0
                for j in relevant[:count]:
                    for u in nb:
                        if (
                            sqgap(X[j, 0], X[j, 1], ax, ay, nodes[u, 0], nodes[u, 1])[0]
                            < 0.999
                        ):
                            got += w[j]
                            break
                deficit = max(0.0, need - got)
                # Beyond the target, save all but a little of the price of coverage.
                score = length + price * deficit - 0.012 * price * max(0.0, got - need)
                if score < best - 1.0e-10:
                    best = score
                    bx, by = ax, ay
            for u in nb:
                a, b = nodes[u]
                length = math.hypot(bx - a, by - b)
                for j in range(m):
                    px, py = X[j]
                    if abs(px - bx) > length + 1.1 or abs(py - by) > length + 1.1:
                        continue
                    if sqgap(px, py, bx, by, a, b)[0] < 0.999:
                        if cover[j] == 0:
                            mass += w[j]
                        cover[j] += 1
            nodes[v, 0] = bx
            nodes[v, 1] = by
    return cover


def refine(net, X, w, goal, price, spacing):
    nodes = list(np.array(net["nodes"]))
    links = []
    for i, j in net["links"]:
        a, b = nodes[i], nodes[j]
        parts = 1 + int(math.dist(a, b) / spacing)
        prev = i
        for k in range(1, parts):
            links.append((prev, len(nodes)))
            prev = len(nodes)
            nodes.append(a + (b - a) * (k / parts))
        links.append((prev, j))
    arr = np.array(nodes)
    n = len(net["peaks"])
    cover = improve(arr, np.array(links), X, w, n, goal, price, 11)
    # Contract zero-length edges and discard orphaned control points.
    idx = {}
    nodes = []
    start = []
    for p in arr:
        key = tuple(p)
        if key not in idx:
            idx[key] = len(nodes)
            nodes.append(p)
        start.append(idx[key])
    links = [(start[i], start[j]) for i, j in links if start[i] != start[j]]
    if w[cover > 0].sum() < goal:
        cover = np.bincount(
            np.concatenate([corridor(X, nodes[i], nodes[j]) for i, j in links]),
            minlength=len(X),
        )
        serve(nodes, links, X, w, cover, goal)
    return dict(nodes=[p.tolist() for p in nodes], links=links, peaks=list(range(n)))


def forks(P, links, step):
    """Join the two closest departing lines for a short common section."""
    nodes = list(P)
    pairs = sorted(set(tuple(sorted(e)) for e in links))
    if not step:
        return nodes, list(links)
    for i in range(len(P)):
        nbr = sorted((a if b == i else b) for a, b in pairs if i == a or i == b)
        if len(nbr) < 3:
            continue
        best = 0.0
        for b in nbr:
            for c in nbr:
                if c <= b:
                    continue
                u = nodes[b] - nodes[i]
                v = nodes[c] - nodes[i]
                x = math.hypot(*u)
                y = math.hypot(*v)
                if min(x, y) < 0.45:
                    continue
                direction = u / x + v / y
                norm = math.hypot(*direction)
                if norm <= 1.19:
                    continue
                reach = min(step, 0.29 * min(x, y))
                shift = direction * (reach / norm)
                saving = (
                    x + y - math.hypot(*(u - shift)) - math.hypot(*(v - shift)) - reach
                )
                if saving > best:
                    best = saving
                    proposal = (b, c, nodes[i] + shift)
        if best > 0.04:
            b, c, new = proposal
            for v in (b, c):
                pairs.remove(tuple(sorted((i, v))))
            for v in (i, b, c):
                pairs.append((v, len(nodes)))
            nodes.append(new)
    return nodes, pairs


def evaluate(net):
    """Check all peaks, since which ones have actual stations is unknown."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial.distance import pdist, squareform
    import networkx as nx

    points = np.asarray(net["nodes"])
    edges = np.array(net["links"], dtype=int)
    costs = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    size = len(points)
    g = csr_matrix((costs, (edges[:, 0], edges[:, 1])), shape=(size, size))
    total = costs.sum()
    hubs = net["peaks"]
    routes = dijkstra(g, directed=False, indices=hubs)[:, hubs]
    chord = pdist(points[hubs])
    stretch = np.mean(squareform(routes, checks=False) / np.maximum(chord, 1.0e-8))
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        (int(i), int(j), c) for (i, j), c in zip(edges, costs)
    )
    # Recursively discard terminal spurs that do not connect two peaks.
    todo = [k for k in graph if k >= len(hubs) and graph.degree(k) == 1]
    while todo:
        i = todo.pop()
        if graph.degree(i) != 1:
            continue
        j = next(iter(graph[i]))
        graph.remove_node(i)
        if j >= len(hubs) and graph.degree(j) == 1:
            todo.append(j)
    lost = sum(graph[i][j]["weight"] for i, j in nx.bridges(graph))
    return float(total), float(stretch), float(lost / total)


def build(P, X, w, goal, price, links, step):
    nodes, links = forks(P, links, step)
    links, cover = adjust(nodes, links, X, w, goal, price)
    serve(nodes, links, X, w, cover, goal)
    return dict(
        nodes=[v.tolist() for v in nodes], links=links, peaks=list(range(len(P)))
    )


def slopes(net):
    """Marginal detour per km via shortest paths from all peaks.

    A path tree is swept backwards from its leaves. Each destination sends
    inverse chord length to its parent. Summing these loads across origins
    measures the sensitivity of the mean detour to each link.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    import networkx as nx

    pos = np.array(net["nodes"])
    edges = np.array(net["links"], dtype=int)
    hubs = net["peaks"]
    n = len(hubs)
    start, end = edges.T
    length = np.linalg.norm(pos[start] - pos[end], axis=1)
    graph = csr_matrix((length, (start, end)), shape=(len(pos), len(pos)))
    dist, prev = dijkstra(graph, directed=False, indices=hubs, return_predecessors=True)
    flow = np.zeros(len(length))
    bridge = np.zeros(len(length))
    where = {(int(u), int(v)): i for i, (u, v) in enumerate(edges)}
    where.update({(v, u): i for (u, v), i in list(where.items())})
    for origin in hubs:
        load = np.zeros(len(pos))
        load[:n] = 1.0 / np.maximum(
            1.0e-6, np.linalg.norm(pos[:n] - pos[origin], axis=1)
        )
        load[origin] = 0.0
        for child in np.argsort(-dist[origin], kind="stable"):
            par = int(prev[origin, child])
            if par >= 0:
                flow[where[par, int(child)]] += load[child]
                load[par] += load[child]
    flow /= n * (n - 1)
    tree = nx.Graph()
    tree.add_edges_from(where)
    dead = [v for v in tree if v >= n and tree.degree(v) == 1]
    while dead:
        v = dead.pop()
        p = next(iter(tree[v]))
        tree.remove_node(v)
        if p >= n and tree.degree(p) == 1:
            dead.append(p)
    for u, v in nx.bridges(tree):
        bridge[where[u, v]] = 1.0
    return flow, bridge


def align(net, X, rate):
    """Shorten linked sections jointly while keeping a population catchment.

    Allocate every served cell to its closest segment. On each outer pass
    reallocate the cells, then use the gradient of distance to the nearest
    point along that segment (the endpoint if the projection falls outside).
    """
    from scipy.optimize import minimize

    node = np.array(net["nodes"])
    fixed = len(net["peaks"])
    links = np.array(net["links"], dtype=np.int32)
    start, end = links.T
    m = len(node)
    if m <= fixed:
        return net
    d, _, ref = closest(X, np.column_stack((node[start], node[end])))
    mask = d < 0.9997
    flow, bridges = slopes(net)
    weights = 1.0 + rate * flow + 0.6 * bridges
    for scale, penalty in (
        (0.012, 25.0),
        (0.002, 180.0),
        (0.001, 1100.0),
        (0.00068, 9000.0),
    ):
        pts = X[mask]
        a, b = start[ref[mask]], end[ref[mask]]

        def value(free):
            node[fixed:] = free.reshape(-1, 2)
            vec = node[start] - node[end]
            length = np.sqrt((vec * vec).sum(axis=1) + 1.0e-8)
            unit = vec * (weights / length)[:, None]
            direction = node[b] - node[a]
            shift = node[a] - pts
            t = np.clip(
                -(shift * direction).sum(axis=1)
                / np.maximum((direction * direction).sum(axis=1), 1.0e-15),
                0,
                1,
            )
            dist = shift + t[:, None] * direction
            sq = (dist * dist).sum(axis=1)
            excess = np.maximum(sq - (1.0 - scale) ** 2, 0.0)
            cost = np.dot(length, weights) + penalty * np.dot(excess, excess)
            add = 4.0 * penalty * excess[:, None] * dist
            grad = np.empty_like(node)
            for k in range(2):
                grad[:, k] = (
                    np.bincount(start, unit[:, k], minlength=m)
                    - np.bincount(end, unit[:, k], minlength=m)
                    + np.bincount(a, add[:, k] * (1 - t), minlength=m)
                    + np.bincount(b, add[:, k] * t, minlength=m)
                )
            return cost, grad[fixed:].ravel()

        opt = minimize(
            value,
            node[fixed:].ravel().copy(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 160, "ftol": 1.0e-10, "maxcor": 8},
        )
        node[fixed:] = opt.x.reshape(-1, 2)
        d, _, ref = closest(X, np.column_stack((node[start], node[end])))
    return dict(nodes=node.tolist(), links=net["links"], peaks=net["peaks"])


def reaches(net, X, w):
    """Measure access on a 50 m sampling grid, including both ends of each link."""
    from scipy.spatial import cKDTree

    node = np.asarray(net["nodes"])
    sample = []
    for i, j in net["links"]:
        a, b = node[i], node[j]
        steps = max(1, int(math.dist(a, b) / 0.05))
        sample.append(a + np.linspace(0, 1, steps + 1)[:, None] * (b - a))
    gaps = cKDTree(np.vstack(sample)).query(X)[0]
    return float(w[gaps <= 1.0].sum())


def consolidate(net):
    """Merge adjacent control points less than 20 cm apart, never two peaks."""
    pos = np.array(net["nodes"])
    if not np.isfinite(pos).all() or np.max(np.abs(pos)) > 30.4:
        return None
    n = len(net["peaks"])
    group = list(range(len(pos)))

    def root(v):
        while group[v] != v:
            v = group[v]
        return v

    for i, j in net["links"]:
        a, b = sorted((root(i), root(j)))
        if a != b and b >= n and math.dist(pos[a], pos[b]) < 0.0002:
            group[b] = a
    keep = [i for i in range(len(pos)) if root(i) == i]
    ix = {i: z for z, i in enumerate(keep)}
    links = set()
    for i, j in net["links"]:
        a, b = sorted((ix[root(i)], ix[root(j)]))
        if a != b:
            links.add((a, b))
    return dict(nodes=pos[keep].tolist(), links=sorted(links), peaks=net["peaks"])


def polish(net, X, w):
    """Retain shorter alternatives only if service and all-peak safeguards hold."""
    target = reaches(net, X, w)
    total, stretch, risk = evaluate(net)
    winner = net
    best = total
    for spacing in (1.25, 0.84):
        first = refine(net, X, w, target, 300.0, spacing)
        for rate in (28.0, 68.0, 130.0):
            p = align(first, X, rate)
            for stage in range(2):
                if stage:
                    p = align(refine(p, X, w, target, 350.0, 0.95), X, rate)
                candidate = consolidate(p)
                if candidate is None:
                    continue
                km, ratio, lost = evaluate(candidate)
                if (
                    km < best - 0.01
                    and ratio <= stretch
                    and lost <= risk + 1.0e-10
                    and reaches(candidate, X, w) >= target - 1.0e-12
                ):
                    winner, best = candidate, km
    return winner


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
    risk = (
        0.018 + 0.21 * core**2 + 0.082 * core * max(0.0, min(1.0, (0.70 - dense) * 7.0))
    )
    price = 214.0 - 169.0 * core
    choices = spine(P, X, w, goal, stretch, risk, price)
    # A cheap shared segment matters most at acute junctions. Keep both
    # the old alignment and the polished version in the candidate pool.
    # Score geometry using every peak, including ones in the outskirts.
    winner = None
    best = float("inf")
    seen = set()
    for links in choices:
        identity = tuple(sorted(links))
        if identity in seen:
            continue
        seen.add(identity)
        for reach in (0.0, 0.44, 1.3):
            trial = build(P, X, w, goal, price, links, reach)
            for option in (trial, refine(trial, X, w, goal, 600.0, 2.4)):
                km, ratio, lost = evaluate(option)
                score = (
                    km
                    + 45 * ratio
                    + 720 * max(0.0, ratio - stretch - 0.05)
                    + 1150 * max(0.0, lost - risk)
                )
                if score < best:
                    winner = option
                    best = score
    return polish(winner, X, w)


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        network = layout(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(network, f)
