"""Multi-stop route ordering on the city cell graph (pure Python, no ROS).

Modes:
  normal    : visit stops in selection order; stops crossed on the shortest corridor count as visited.
  priority  : minimise sum(norm_weight * arrival_distance) + 0.50 * total_distance.
  emergency : strict order (level desc, later bump first, hospital/school, selection order).
"""

from collections import deque
from typing import Dict, List, Optional, Sequence, Set, Tuple

MODES = ('normal', 'priority', 'emergency')
URGENT_CATS = ('hospital', 'school')
MAX_LEVEL = 3
EXACT_LIMIT = 10
_TOUR_BETA = 0.50
_DIR_MAP = {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}
_GRAPH_CACHE: Dict[Tuple[int, int], Tuple[List[str], Dict[str, int], List[List[Tuple[int, int]]]]] = {}


def _get_graph(adj: Dict[str, List[str]]):
    key = (id(adj), len(adj))
    cached = _GRAPH_CACHE.get(key)
    if cached is not None:
        return cached
    keys = list(adj.keys())
    idx = {k: i for i, k in enumerate(keys)}
    rc = []
    for k in keys:
        if ',' in k:
            r, c = k.split(',', 1)
            rc.append((int(r), int(c)))
        else:
            rc.append((0, 0))
    nbrs: List[List[Tuple[int, int]]] = [[] for _ in keys]
    for i, k in enumerate(keys):
        ur, uc = rc[i]
        row = nbrs[i]
        for nb in adj[k]:
            j = idx.get(nb)
            if j is not None:
                nr, nc = rc[j]
                row.append((j, _DIR_MAP.get((nr - ur, nc - uc), 4)))
    if len(_GRAPH_CACHE) > 16:
        _GRAPH_CACHE.clear()
    res = (keys, idx, nbrs)
    _GRAPH_CACHE[key] = res
    return res


def _sssp_legs(
    keys: List[str],
    nbrs: List[List[Tuple[int, int]]],
    src: int,
    targets: Set[int],
    bonus: Set[int],
) -> Dict[int, Optional[List[str]]]:
    """Single-source BFS + DAG DP maximising (bonus_cells, -turns) to all targets at once."""
    n = len(keys)
    dist = [-1] * n
    dist[src] = 0
    layers: List[List[int]] = [[src]]
    q = deque([src])
    rem = len(targets) - (1 if src in targets else 0)
    max_d = 0
    while q and rem > 0:
        u = q.popleft()
        du = dist[u]
        nd = du + 1
        for nb, _ in nbrs[u]:
            if dist[nb] == -1:
                dist[nb] = nd
                if len(layers) <= nd:
                    layers.append([])
                layers[nd].append(nb)
                if nb in targets:
                    rem -= 1
                    max_d = nd
                q.append(nb)

    # dp[u] = {dir_code: (packed_score, prev_u, prev_dir)}, score = bonus * 4096 - turns
    dp: List[Optional[Dict[int, Tuple[int, int, int]]]] = [None] * n
    dp[src] = {4: (4096 if src in bonus else 0, -1, -1)}

    for d in range(min(max_d, len(layers) - 1)):
        nd = d + 1
        for u in layers[d]:
            u_states = dp[u]
            if not u_states:
                continue
            for nb, step_dir in nbrs[u]:
                if dist[nb] != nd:
                    continue
                add_b = 4096 if nb in bonus else 0
                nb_states = dp[nb]
                if nb_states is None:
                    nb_states = {}
                    dp[nb] = nb_states
                best_sc = -10**9
                best_pd = -1
                for pdir, (psc, _, _) in u_states.items():
                    sc = psc + add_b - (0 if (pdir == 4 or pdir == step_dir) else 1)
                    if sc > best_sc:
                        best_sc = sc
                        best_pd = pdir
                cur = nb_states.get(step_dir)
                if cur is None or best_sc > cur[0]:
                    nb_states[step_dir] = (best_sc, u, best_pd)

    out: Dict[int, Optional[List[str]]] = {}
    for tgt in targets:
        if tgt == src:
            out[tgt] = [keys[src]]
            continue
        t_states = dp[tgt]
        if not t_states:
            out[tgt] = None
            continue
        best_dir = max(t_states, key=lambda dc: t_states[dc][0])
        path = [keys[tgt]]
        cur_u, cur_d = tgt, best_dir
        while True:
            _, pu, pd = dp[cur_u][cur_d]  # type: ignore[index]
            if pu < 0:
                break
            path.append(keys[pu])
            cur_u, cur_d = pu, pd
        path.reverse()
        out[tgt] = path
    return out


class _TripTable:
    """Precomputed shortest legs and pass-through hits between start and all stops."""

    def __init__(self, adj: Dict[str, List[str]], start: str, stops: Sequence[Dict]) -> None:
        self.start = start
        self.stops = list(stops)
        self.at_cell: Dict[str, List[str]] = {}
        for s in stops:
            self.at_cell.setdefault(s['cell'], []).append(s['id'])

        keys, idx, nbrs = _get_graph(adj)
        cells = list(dict.fromkeys([start] + [s['cell'] for s in stops]))
        self.cell_id = {c: i for i, c in enumerate(cells)}
        nc = len(cells)

        self.paths: Dict[Tuple[str, str], Optional[List[str]]] = {}
        self.lens: List[List[int]] = [[10**9] * nc for _ in range(nc)]
        self.reachable = start in idx

        g_cells = [idx[c] for c in cells if c in idx]
        target_set = set(g_cells)
        bonus_set = {idx[c] for c in self.at_cell if c in idx}

        for u_ci, u in enumerate(cells):
            gu = idx.get(u)
            if gu is None:
                for v in cells:
                    self.paths[(u, v)] = None
                continue
            legs = _sssp_legs(keys, nbrs, gu, target_set, bonus_set)
            for v_ci, v in enumerate(cells):
                gv = idx.get(v)
                p = legs.get(gv) if gv is not None else None
                self.paths[(u, v)] = p
                if p is None:
                    if u == start:
                        self.reachable = False
                else:
                    self.lens[u_ci][v_ci] = len(p) - 1

    def build_result(self, order: Sequence[Dict], pass_through: bool) -> Optional[Dict]:
        if not self.reachable:
            return None
        visited: List[str] = []
        seen: Set[str] = set()
        path = [self.start]
        cur = self.start

        def mark(cell: str) -> None:
            for sid in self.at_cell.get(cell, ()):
                if sid not in seen:
                    seen.add(sid)
                    visited.append(sid)

        if pass_through:
            mark(cur)
        elif order and order[0]['cell'] == cur:
            seen.add(order[0]['id'])
            visited.append(order[0]['id'])

        for tgt in order:
            tid = tgt['id']
            if tid in seen:
                continue
            leg = self.paths[(cur, tgt['cell'])]
            if leg is None:
                return None
            for cell in leg[1:]:
                path.append(cell)
                if pass_through:
                    mark(cell)
            cur = tgt['cell']
            if tid not in seen:
                seen.add(tid)
                visited.append(tid)

        return {'order': visited, 'next': visited[0] if visited else order[0]['id'], 'path': path}


def weight(stop: Dict, rank: int, n: int) -> float:
    base = 2.4 if stop['cat'] in URGENT_CATS else 1.0
    early = 1.0 - rank / max(1, n - 1)
    return (3.0 ** int(stop['level'])) * base * (1.0 + 0.25 * early)


def emergency_order(stops: Sequence[Dict]) -> List[Dict]:
    return sorted(
        stops,
        key=lambda s: (
            -int(s['level']),
            -(int(s['bump_seq']) if int(s['level']) > 0 else 0),
            0 if s['cat'] in URGENT_CATS else 1,
            int(s['sel_seq']),
        ),
    )


def priority_order(tbl: _TripTable, stops: Sequence[Dict]) -> List[Dict]:
    by_sel = sorted(stops, key=lambda s: s['sel_seq'])
    n = len(by_sel)
    if n <= 1:
        return by_sel

    raw_w = [weight(s, r, n) for r, s in enumerate(by_sel)]
    total_w = sum(raw_w) or 1.0
    nw = [w / total_w for w in raw_w]
    sid_to_i = {s['id']: i for i, s in enumerate(by_sel)}
    s_cell = [tbl.cell_id[s['cell']] for s in by_sel]
    nc = len(tbl.cell_id)
    lens = tbl.lens

    # Precompute integer-indexed hits per (u_cell, v_cell): list of (stop_idx, bit, offset)
    hits: List[List[List[Tuple[int, int, int]]]] = [[[] for _ in range(nc)] for _ in range(nc)]
    hit_masks: List[List[int]] = [[0] * nc for _ in range(nc)]
    inv_cells = [None] * nc
    for c, ci in tbl.cell_id.items():
        inv_cells[ci] = c
    for u_ci in range(nc):
        uc = inv_cells[u_ci]
        for v_ci in range(nc):
            p = tbl.paths[(uc, inv_cells[v_ci])]  # type: ignore[index]
            if not p:
                continue
            hl: List[Tuple[int, int, int]] = []
            mask = 0
            for off, cell in enumerate(p):
                for sid in tbl.at_cell.get(cell, ()):
                    si = sid_to_i[sid]
                    bit = 1 << si
                    if not (mask & bit):
                        mask |= bit
                        hl.append((si, bit, off))
            hits[u_ci][v_ci] = hl
            hit_masks[u_ci][v_ci] = mask

    start_mask = 0
    for sid in tbl.at_cell.get(tbl.start, ()):
        start_mask |= 1 << sid_to_i[sid]
    full_mask = (1 << n) - 1

    # Exact Held-Karp bitmask DP for n <= EXACT_LIMIT
    if n <= EXACT_LIMIT:
        rem_w = [0.0] * (1 << n)
        rem_w[0] = sum(nw)
        for m in range(1, 1 << n):
            lsb = m & -m
            rem_w[m] = rem_w[m ^ lsb] - nw[lsb.bit_length() - 1]

        # dp[(mask, cur_cell)] = (cost, prev_mask, prev_cell, chosen_stop_idx)
        dp: Dict[Tuple[int, int], Tuple[float, int, int, int]] = {(start_mask, 0): (0.0, -1, -1, -1)}
        # Process masks in increasing popcount (actually increasing integer value suffices since nmask > mask!)
        buckets: List[List[Tuple[int, int]]] = [[] for _ in range(n + 1)]
        buckets[start_mask.bit_count()].append((start_mask, 0))
        best_final: Optional[Tuple[float, int]] = None

        for cnt in range(start_mask.bit_count(), n):
            for mask, cur_c in buckets[cnt]:
                cost = dp[(mask, cur_c)][0]
                if best_final is not None and cost >= best_final[0] - 1e-9:
                    continue
                unvisited = full_mask ^ mask
                m_iter = unvisited
                while m_iter:
                    lsb = m_iter & -m_iter
                    m_iter ^= lsb
                    nxt = lsb.bit_length() - 1
                    tc = s_cell[nxt]
                    leg_l = lens[cur_c][tc]
                    nmask = mask | hit_masks[cur_c][tc] | lsb
                    delta = (rem_w[nmask] + _TOUR_BETA) * leg_l
                    for si, bit, off in hits[cur_c][tc]:
                        if not (mask & bit):
                            delta += nw[si] * off
                    ncost = cost + delta
                    if nmask == full_mask:
                        if best_final is None or ncost < best_final[0] - 1e-9:
                            best_final = (ncost, tc)
                    key = (nmask, tc)
                    prev = dp.get(key)
                    if prev is None:
                        dp[key] = (ncost, mask, cur_c, nxt)
                        if nmask != full_mask:
                            buckets[nmask.bit_count()].append(key)
                    elif ncost < prev[0] - 1e-9:
                        dp[key] = (ncost, mask, cur_c, nxt)

        if best_final is None:
            return by_sel
        seq_idx: List[int] = []
        m_cur, c_cur = full_mask, best_final[1]
        while True:
            _, pm, pc, chosen = dp[(m_cur, c_cur)]
            if chosen < 0:
                break
            seq_idx.append(chosen)
            m_cur, c_cur = pm, pc
        seq_idx.reverse()
        used = set(seq_idx)
        seq_idx.extend(i for i in range(n) if i not in used)
        return [by_sel[i] for i in seq_idx]

    # Fast integer-indexed cost evaluation + multi-start greedy + 2-opt/Or-opt for > EXACT_LIMIT stops
    def eval_idx(order: List[int]) -> float:
        arrived = start_mask
        cur_c = 0
        steps = 0
        w_sum = 0.0
        for idx_s in order:
            bit = 1 << idx_s
            if arrived & bit:
                continue
            tc = s_cell[idx_s]
            for si, hbit, off in hits[cur_c][tc]:
                if not (arrived & hbit):
                    arrived |= hbit
                    w_sum += nw[si] * (steps + off)
            steps += lens[cur_c][tc]
            cur_c = tc
            if not (arrived & bit):
                arrived |= bit
                w_sum += nw[idx_s] * steps
        return w_sum + _TOUR_BETA * steps

    idxs = list(range(n))
    candidates: List[List[int]] = [sorted(idxs, key=lambda i: -raw_w[i]), idxs]
    for alpha in (0.5, 1.0, 2.0, 4.0):
        rem = set(idxs)
        cur_c = 0
        seq: List[int] = []
        w_pow = [raw_w[i] ** alpha for i in idxs]
        while rem:
            nxt = min(rem, key=lambda i: (lens[cur_c][s_cell[i]] + 1.0) / w_pow[i])
            seq.append(nxt)
            rem.remove(nxt)
            cur_c = s_cell[nxt]
        candidates.append(seq)

    best_seq = candidates[0]
    best_c = eval_idx(best_seq)
    for cand in candidates[1:]:
        c = eval_idx(cand)
        if c < best_c - 1e-9:
            best_seq, best_c = cand, c

    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n + 1):
                cand = best_seq[:i] + best_seq[i:j][::-1] + best_seq[j:]
                c = eval_idx(cand)
                if c < best_c - 1e-9:
                    best_seq, best_c, improved = cand, c, True
        for i in range(n):
            item = best_seq[i]
            rest = best_seq[:i] + best_seq[i + 1:]
            for j in range(n):
                if i == j:
                    continue
                cand = rest[:j] + [item] + rest[j:]
                c = eval_idx(cand)
                if c < best_c - 1e-9:
                    best_seq, best_c, improved = cand, c, True
    return [by_sel[i] for i in best_seq]


def plan_trip(adj: Dict[str, List[str]], start: str, stops: Sequence[Dict], mode: str) -> Optional[Dict]:
    """Return {'order': ids in visit order, 'next': id to drive to now, 'path': cells} or None."""
    if not stops:
        return {'order': [], 'next': None, 'path': [start]}
    tbl = _TripTable(adj, start, stops)
    if not tbl.reachable:
        return None
    if mode == 'emergency':
        order = emergency_order(stops)
    elif mode == 'priority':
        order = priority_order(tbl, stops)
    else:
        order = sorted(stops, key=lambda s: s['sel_seq'])
    return tbl.build_result(order, pass_through=(mode != 'emergency'))
