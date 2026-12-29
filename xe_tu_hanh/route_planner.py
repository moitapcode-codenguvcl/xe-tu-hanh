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
_TOUR_BETA = 0.50


def _bfs_legs(adj: Dict[str, List[str]], src: str, targets: Set[str], bonus: Set[str]) -> Dict[str, Optional[List[str]]]:
    """Single-source BFS preferring shortest paths that pass through `bonus` cells."""
    dist: Dict[str, int] = {src: 0}
    hits: Dict[str, int] = {src: 1 if src in bonus else 0}
    prev: Dict[str, Optional[str]] = {src: None}
    q = deque([src])
    rem = len(targets) - (1 if src in targets else 0)
    max_d: Optional[int] = None

    while q:
        u = q.popleft()
        du = dist[u]
        if max_d is not None and du >= max_d:
            break
        nd = du + 1
        hu = hits[u]
        for nb in adj.get(u, ()):
            nb_h = hu + (1 if nb in bonus else 0)
            if nb not in dist:
                dist[nb] = nd
                hits[nb] = nb_h
                prev[nb] = u
                q.append(nb)
                if nb in targets:
                    rem -= 1
                    if rem == 0:
                        max_d = nd
            elif dist[nb] == nd and nb_h > hits[nb]:
                hits[nb] = nb_h
                prev[nb] = u

    out: Dict[str, Optional[List[str]]] = {}
    for tgt in targets:
        if tgt not in dist:
            out[tgt] = None
            continue
        path = []
        cur: Optional[str] = tgt
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        out[tgt] = path
    return out


class _TripTable:
    """Precomputed shortest legs and pass-through hits between start and all stops."""

    def __init__(self, adj: Dict[str, List[str]], start: str, stops: Sequence[Dict]) -> None:
        self.start = start
        self.at_cell: Dict[str, List[str]] = {}
        for s in stops:
            self.at_cell.setdefault(s['cell'], []).append(s['id'])

        cells = list(dict.fromkeys([start] + [s['cell'] for s in stops]))
        self.cell_id = {c: i for i, c in enumerate(cells)}
        nc = len(cells)
        self.paths: Dict[Tuple[str, str], Optional[List[str]]] = {}
        self.lens: List[List[int]] = [[10**9] * nc for _ in range(nc)]
        self.reachable = start in adj

        target_set = {c for c in cells if c in adj}
        bonus_set = {c for c in self.at_cell if c in adj}
        for ui, u in enumerate(cells):
            if u not in adj:
                for v in cells:
                    self.paths[(u, v)] = None
                continue
            legs = _bfs_legs(adj, u, target_set, bonus_set)
            for vi, v in enumerate(cells):
                p = legs.get(v)
                self.paths[(u, v)] = p
                if p is None and u == start:
                    self.reachable = False
                elif p is not None:
                    self.lens[ui][vi] = len(p) - 1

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
    inv_cells = [c for c, _ in sorted(tbl.cell_id.items(), key=lambda kv: kv[1])]

    hits: List[List[List[Tuple[int, int, int]]]] = [[[] for _ in range(nc)] for _ in range(nc)]
    for u_ci in range(nc):
        for v_ci in range(nc):
            p = tbl.paths[(inv_cells[u_ci], inv_cells[v_ci])]
            if not p:
                continue
            hl, mask = [], 0
            for off, cell in enumerate(p):
                for sid in tbl.at_cell.get(cell, ()):
                    si = sid_to_i[sid]
                    bit = 1 << si
                    if not (mask & bit):
                        mask |= bit
                        hl.append((si, bit, off))
            hits[u_ci][v_ci] = hl

    start_mask = 0
    for sid in tbl.at_cell.get(tbl.start, ()):
        start_mask |= 1 << sid_to_i[sid]

    def eval_idx(order: List[int]) -> float:
        arrived, cur_c, steps, w_sum = start_mask, 0, 0, 0.0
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
    candidates = [sorted(idxs, key=lambda i: -raw_w[i]), idxs]
    for alpha in (0.5, 1.0, 2.0, 4.0):
        rem, cur_c, seq = set(idxs), 0, []
        w_pow = [raw_w[i] ** alpha for i in idxs]
        while rem:
            nxt = min(rem, key=lambda i: (lens[cur_c][s_cell[i]] + 1.0) / w_pow[i])
            seq.append(nxt)
            rem.remove(nxt)
            cur_c = s_cell[nxt]
        candidates.append(seq)

    best_seq = min(candidates, key=eval_idx)
    best_c = eval_idx(best_seq)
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
                if i != j:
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
