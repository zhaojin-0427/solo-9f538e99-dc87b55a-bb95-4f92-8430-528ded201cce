"""Kerning table simplification solver.

Goal
----
Given an integer kerning matrix K[left glyph][right glyph], partition the
left-side glyphs into at most ``max_groups`` groups and the right-side glyphs
into at most ``max_groups`` groups, such that every original kerning value is
preserved, while minimizing:

    (number of non-zero inter-group rules) + (number of pair exceptions)

For a pair of groups (A, B), all cells A x B must be represented.  If the
cells take distinct values v1, v2, ..., one value (by default the one giving
the fewest exceptions, tie-broken by the most frequent, then the value with
the smallest absolute value, then the smallest value) is made the inter-group
rule; every cell with another value becomes a pair exception.  A rule value
of 0 is *not* emitted ("no rule means 0"), and a 0 exception is allowed so
that a non-zero group rule can be overridden inside one group pair.

Locked groups: the members of a locked group are fixed and the solver may
neither add nor remove glyphs.  Every glyph belongs to exactly one group.

Draft groupings (soft hints): besides locked groups, the caller may propose a
full draft grouping per side.  A draft never constrains feasibility or the
first two objectives; it only breaks ties.  Among solutions with the same
total count and the same total number of groups, the solver picks the one
requiring the fewest *unlocked* glyphs to change groups versus the drafts.
Group numbers are irrelevant: solution groups and draft groups on the same
side may be re-paired one-to-one, so a pure renumbering costs zero moves.

A feasible solution always exists (each glyph on its own, everything covered
by exceptions), so "no solution" only happens when the requested locked-group
constraints themselves conflict (or a draft is malformed / disagrees with a
lock).
"""

from __future__ import annotations

import itertools
from typing import Optional


MAX_GLYPHS = 8
MAX_GROUPS_CAP = 3


class SolverError(ValueError):
    """Raised when the input or the constraints have no valid interpretation."""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_matrix(text: str) -> dict:
    """Parse a pasted kerning matrix.

    Accepted formats (whitespace-separated, one row per line)::

        ,    A    B    C          # first cell empty / * / class marker
        L1   0  -40   10
        L2 -40    0    0

    Blank lines and lines starting with ``#`` are ignored.  The header's
    first token may be empty, ``*`` or ``@``.  Every value must be an integer.
    """
    lines = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append(raw.split())

    if len(lines) < 2:
        raise SolverError("至少需要一行表头和一行数据。")

    header, *rows = lines
    right = header[1:]
    if not right:
        raise SolverError("表头中没有右侧字形名。")
    if len(right) > MAX_GLYPHS:
        raise SolverError(f"右侧最多 {MAX_GLYPHS} 个字形，当前 {len(right)} 个。")
    if len(set(right)) != len(right):
        raise SolverError("右侧字形名存在重复。")

    left: list[str] = []
    values: list[list[int]] = []
    for row in rows:
        if len(row) != len(header):
            raise SolverError(
                f"行 {row[0]!r} 有 {len(row) - 1} 个值，表头有 {len(right)} 列。"
            )
        name = row[0]
        try:
            nums = [int(tok) for tok in row[1:]]
        except ValueError as exc:
            raise SolverError(f"行 {name!r} 中存在非整数字距值。") from exc
        left.append(name)
        values.append(nums)

    if not left:
        raise SolverError("没有任何数据行。")
    if len(left) > MAX_GLYPHS:
        raise SolverError(f"左侧最多 {MAX_GLYPHS} 个字形，当前 {len(left)} 个。")
    if len(set(left)) != len(left):
        raise SolverError("左侧字形名存在重复。")

    return {"left": left, "right": right, "values": values}


# ---------------------------------------------------------------------------
# Partition enumeration
# ---------------------------------------------------------------------------

def _enumerate_partitions(free: tuple[int, ...], max_blocks: int) -> list[tuple[frozenset[int], ...]]:
    """All set partitions of ``free`` into 1..max_blocks non-empty blocks."""
    results: list[tuple[frozenset[int], ...]] = []
    labels: dict[int, int] = {}

    def rec(idx: int, used: int) -> None:
        if idx == len(free):
            blocks: dict[int, set[int]] = {}
            for glyph, label in labels.items():
                blocks.setdefault(label, set()).add(glyph)
            results.append(tuple(frozenset(s) for s in blocks.values()))
            return
        # Assign to an existing block.
        for label in range(used):
            labels[free[idx]] = label
            rec(idx + 1, used)
        # Open a new block.
        if used < max_blocks:
            labels[free[idx]] = used
            rec(idx + 1, used + 1)

    if free:
        rec(0, 0)
    return results


def _validate_config(n: int, max_groups: Optional[int],
                     locked: list[list[int]]) -> tuple[int, list[frozenset[int]], tuple[int, ...]]:
    if isinstance(max_groups, bool) or not isinstance(max_groups, int) \
            or not (1 <= max_groups <= MAX_GROUPS_CAP):
        raise SolverError(f"每组侧组数上限必须是 1..{MAX_GROUPS_CAP} 的整数。")
    if not isinstance(locked, list):
        raise SolverError("锁定组参数必须是下标列表的列表。")
    seen: set[int] = set()
    locked_sets: list[frozenset[int]] = []
    for members in locked:
        if not isinstance(members, list) or not members:
            raise SolverError("锁定组必须包含至少一个字形。")
        block = frozenset(members)
        if any(isinstance(i, bool) or not isinstance(i, int) or not (0 <= i < n)
               for i in block):
            raise SolverError("锁定组包含越界或非整数的字形下标。")
        overlap = block & seen
        if overlap:
            raise SolverError(f"字形下标 {sorted(overlap)} 同时属于多个锁定组，同侧每个字形只能归一个组。")
        seen |= block
        locked_sets.append(block)
    if len(locked_sets) > max_groups:
        raise SolverError(
            f"锁定了 {len(locked_sets)} 个组，但组数上限只有 {max_groups}，无解。"
        )
    free = tuple(i for i in range(n) if i not in seen)
    return max_groups, locked_sets, free


def _validate_draft(n: int, max_groups: int,
                    locked_sets: list[frozenset[int]], draft: Optional[list]) \
        -> Optional[tuple[frozenset[int], ...]]:
    """Validate a *draft* grouping (a soft hint, never a hard constraint).

    The draft partitions every glyph into at most ``max_groups`` blocks.
    Locked groups must appear verbatim (same members); unlocked glyphs are
    free hints only and may be moved by the solver.  Group numbers carry no
    meaning and may be re-paired one-to-one when measuring hint distance.
    """
    if draft is None:
        return None
    if not isinstance(draft, list) or not draft:
        raise SolverError("草案分组必须是至少包含一个组的列表。")
    if len(draft) > max_groups:
        raise SolverError(
            f"草案有 {len(draft)} 个组，但组数上限只有 {max_groups}。"
        )
    blocks: list[frozenset[int]] = []
    seen: set[int] = set()
    for members in draft:
        if not isinstance(members, list) or not members:
            raise SolverError("草案中的每个组必须是至少包含一个字形下标的非空列表。")
        block = frozenset(members)
        if any(isinstance(i, bool) or not isinstance(i, int) or not (0 <= i < n)
               for i in block):
            raise SolverError("草案分组包含越界或非整数的字形下标。")
        overlap = block & seen
        if overlap:
            raise SolverError(
                f"草案中字形下标 {sorted(overlap)} 被分进了多个组，同侧每个字形只能归一个组。"
            )
        seen |= block
        blocks.append(block)
    if seen != set(range(n)):
        missing = sorted(set(range(n)) - seen)
        raise SolverError(f"草案未覆盖全部字形，缺少下标 {missing}。")
    # Locked groups are hard constraints: the draft has to keep them as blocks.
    for locked in locked_sets:
        if locked not in blocks:
            raise SolverError("草案与锁组冲突：每个锁定组的成员必须原样保留在同一个草案组中。")
    return tuple(blocks)


# ---------------------------------------------------------------------------
# Draft distance (third tie-break)
# ---------------------------------------------------------------------------

def _draft_moves(solution: tuple[frozenset[int], ...],
                 draft: Optional[tuple[frozenset[int], ...]],
                 locked_sets: list[frozenset[int]]) -> int:
    """Minimum number of *unlocked* glyphs that would have to change groups.

    Group numbers on the same side carry no meaning: solution groups and
    draft groups may be re-paired one-to-one, and a pure renumbering costs
    zero.  Members of locked groups never move and are excluded from the
    count.  When the two sides use different group counts, every glyph in an
    unpaired block counts as moved.
    """
    if draft is None:
        return 0
    locked = set(locked_sets)
    # Strip locked members: they cannot move and never contribute.
    sol_free = tuple(p - frozenset().union(*locked) for p in solution)
    draft_free = tuple(p - frozenset().union(*locked) for p in draft)
    ns, nd = len(sol_free), len(draft_free)
    # inter[a][b] = number of unlocked glyphs shared by solution block a and
    # draft block b; maximizing shared glyphs minimizes moves.
    inter = [[len(sol_free[a] & draft_free[b]) for b in range(nd)]
             for a in range(ns)]
    total_free = sum(len(p) for p in sol_free)
    if ns <= nd:
        # Pair every solution block with a distinct draft block.
        best_shared = 0
        for perm in itertools.permutations(range(nd), ns):
            shared = sum(inter[a][b] for a, b in enumerate(perm))
            best_shared = max(best_shared, shared)
    else:
        # Pair every draft block with a distinct solution block.
        best_shared = 0
        for perm in itertools.permutations(range(ns), nd):
            shared = sum(inter[a][b] for b, a in enumerate(perm))
            best_shared = max(best_shared, shared)
    return total_free - best_shared


# ---------------------------------------------------------------------------
# Block (group-pair) cost
# ---------------------------------------------------------------------------

def _block_info(cell_values: list[int]) -> dict:
    """Cost bookkeeping for one group-pair block.

    Returns distinct values with frequencies, the chosen rule value, the
    block cost and the set of exception values.
    """
    freq: dict[int, int] = {}
    for v in cell_values:
        freq[v] = freq.get(v, 0) + 1
    distinct = len(freq)
    if distinct == 1:
        (only,) = freq
        return {
            "freq": freq,
            "rule": only,
            "cost": 0 if only == 0 else 1,
            "exception_values": set(),
        }
    # Choose the rule value minimizing (exceptions, -frequency, abs(value), value).
    best = sorted(
        freq,
        key=lambda v: (len(cell_values) - freq[v], -freq[v], abs(v), v),
    )[0]
    return {
        "freq": freq,
        "rule": best,
        "cost": (1 if best != 0 else 0) + (len(cell_values) - freq[best]),
        "exception_values": {v for v in freq if v != best},
    }


def solve(matrix: dict,
          left_max_groups: Optional[int] = None,
          right_max_groups: Optional[int] = None,
          left_locked: Optional[list[list[int]]] = None,
          right_locked: Optional[list[list[int]]] = None,
          left_draft: Optional[list[list[int]]] = None,
          right_draft: Optional[list[list[int]]] = None) -> dict:
    """Find the minimum-cost grouping; see module docstring.

    Selection order across feasible groupings:

    1. fewest non-zero inter-group rules + pair exceptions (the total count);
    2. then fewest groups on both sides combined;
    3. then, if draft groupings are supplied, fewest unlocked glyphs that
       have to change groups versus the drafts (solution groups and draft
       groups may be re-paired one-to-one, so a pure renumbering costs 0);
    4. finally a deterministic mask-based order so output stays stable.

    With no drafts (e.g. a bare ``/api/solve`` call) only rules 1, 2 and 4
    apply, which reproduces the original selection exactly.
    """
    left_names: list[str] = matrix["left"]
    right_names: list[str] = matrix["right"]
    values: list[list[int]] = matrix["values"]
    nl, nr = len(left_names), len(right_names)
    if nl > MAX_GLYPHS or nr > MAX_GLYPHS:
        raise SolverError(f"每侧字形数不能超过 {MAX_GLYPHS}。")

    left_locked = left_locked or []
    right_locked = right_locked or []
    if left_max_groups is None:
        left_max_groups = MAX_GROUPS_CAP
    if right_max_groups is None:
        right_max_groups = MAX_GROUPS_CAP
    lmax, llocked, lfree = _validate_config(nl, left_max_groups, left_locked)
    rmax, rlocked, rfree = _validate_config(nr, right_max_groups, right_locked)
    ldraft = _validate_draft(nl, lmax, llocked, left_draft)
    rdraft = _validate_draft(nr, rmax, rlocked, right_draft)

    # Precompute block info for every (left-mask, right-mask) pair.
    block: dict[int, dict[int, dict]] = {}
    for lm in range(1, 1 << nl):
        li = [i for i in range(nl) if lm & (1 << i)]
        row_map: dict[int, dict] = {}
        for rm in range(1, 1 << nr):
            rj = [j for j in range(nr) if rm & (1 << j)]
            cells = [values[i][j] for i in li for j in rj]
            row_map[rm] = _block_info(cells)
        block[lm] = row_map

    left_candidates = [
        tuple(llocked) + extra
        for extra in (_enumerate_partitions(lfree, lmax - len(llocked))
                      if lfree else [()])
    ]
    right_candidates = [
        tuple(rlocked) + extra
        for extra in (_enumerate_partitions(rfree, rmax - len(rlocked))
                      if rfree else [()])
    ]

    # Draft distance depends only on the one-sided partition, so compute it
    # once per candidate instead of inside the Cartesian product (a 3-group
    # draft match itself costs a handful of permutations; doing it per pair
    # would make 8x8 solves take tens of seconds).
    l_moves_map = {p: _draft_moves(p, ldraft, llocked) for p in left_candidates}
    r_moves_map = {p: _draft_moves(p, rdraft, rlocked) for p in right_candidates}

    best: Optional[dict] = None
    for lparts in left_candidates:
        l_masks = [sum(1 << i for i in p) for p in lparts]
        l_moves = l_moves_map[lparts]
        for rparts in right_candidates:
            r_masks = [sum(1 << j for j in p) for p in rparts]
            r_moves = r_moves_map[rparts]
            total = 0
            details: list[tuple[int, int, dict]] = []
            for a, lm in enumerate(l_masks):
                bmap = block[lm]
                for b, rm in enumerate(r_masks):
                    info = bmap[rm]
                    total += info["cost"]
                    details.append((a, b, info))
            # Tie-break order: total count, then total group count, then
            # unlocked glyphs moved versus the drafts, then deterministic
            # mask ordering.  Without drafts the moves component is always 0
            # and the original selection is reproduced unchanged.
            key = (total, len(l_masks) + len(r_masks), l_moves + r_moves,
                   tuple(sorted(l_masks)), tuple(sorted(r_masks)))
            if best is None or key < best["key"]:
                best = {
                    "key": key,
                    "lparts": lparts,
                    "rparts": rparts,
                    "details": details,
                    "l_moves": l_moves,
                    "r_moves": r_moves,
                }

    assert best is not None  # candidates are never empty
    result = _reconstruct(best, left_names, right_names, values, llocked, rlocked)
    result["draft_used"] = ldraft is not None or rdraft is not None
    result["draft_moves_left"] = best["l_moves"]
    result["draft_moves_right"] = best["r_moves"]
    result["draft_moves_total"] = best["l_moves"] + best["r_moves"]
    return result


def _reconstruct(best: dict, left_names, right_names, values,
                 llocked: list[frozenset[int]], rlocked: list[frozenset[int]]) -> dict:
    lparts: tuple[frozenset[int], ...] = best["lparts"]
    rparts: tuple[frozenset[int], ...] = best["rparts"]

    locked_l = set(llocked)
    locked_r = set(rlocked)

    # Locked groups keep their input order first; remaining groups are ordered
    # by their smallest member so output is stable.
    l_order = sorted(range(len(lparts)),
                     key=lambda a: (0 if lparts[a] in locked_l else 1, min(lparts[a])))
    r_order = sorted(range(len(rparts)),
                     key=lambda b: (0 if rparts[b] in locked_r else 1, min(rparts[b])))
    l_index = {old: new for new, old in enumerate(l_order)}
    r_index = {old: new for new, old in enumerate(r_order)}

    groups_left = [
        {
            "id": f"L{new_a + 1}",
            "locked": lparts[old_a] in locked_l,
            "members": [left_names[i] for i in sorted(lparts[old_a])],
        }
        for new_a, old_a in enumerate(l_order)
    ]
    groups_right = [
        {
            "id": f"R{new_b + 1}",
            "locked": rparts[old_b] in locked_r,
            "members": [right_names[j] for j in sorted(rparts[old_b])],
        }
        for new_b, old_b in enumerate(r_order)
    ]

    # Map every glyph to its new group id.
    glyph_group_left = {}
    for g in groups_left:
        for name in g["members"]:
            glyph_group_left[name] = g["id"]
    glyph_group_right = {}
    for g in groups_right:
        for name in g["members"]:
            glyph_group_right[name] = g["id"]

    details = {(a, b): info for a, b, info in best["details"]}

    rules: list[dict] = []
    exceptions: list[dict] = []
    cells: list[dict] = []

    for old_a in l_order:
        for old_b in r_order:
            info = details[(old_a, old_b)]
            a, b = l_index[old_a], r_index[old_b]
            ga, gb = groups_left[a], groups_right[b]
            rule_value = info["rule"]
            if rule_value != 0:
                rules.append({
                    "left_group": ga["id"],
                    "right_group": gb["id"],
                    "value": rule_value,
                })
            for i in sorted(lparts[old_a]):
                for j in sorted(rparts[old_b]):
                    original = values[i][j]
                    if original != rule_value:
                        # Pair exception (may be 0 to override a non-zero rule).
                        exceptions.append({
                            "left": left_names[i],
                            "right": right_names[j],
                            "value": original,
                        })
                        source = "exception"
                        source_detail = (
                            f"字偶例外 {left_names[i]} , {right_names[j]} = {original}"
                        )
                    elif rule_value != 0:
                        source = "rule"
                        source_detail = (
                            f"组间规则 {ga['id']} × {gb['id']} = {rule_value}"
                        )
                    else:
                        source = "default"
                        source_detail = "无规则，取默认值 0"
                    cells.append({
                        "left": left_names[i],
                        "right": right_names[j],
                        "left_group": ga["id"],
                        "right_group": gb["id"],
                        "original": original,
                        "effective": rule_value if source != "exception" else original,
                        "source": source,
                        "source_detail": source_detail,
                    })

    # Sanity check: every effective value must equal the original matrix.
    effective = {(c["left"], c["right"]): c["effective"] for c in cells}
    for i, ln in enumerate(left_names):
        for j, rn in enumerate(right_names):
            assert effective[(ln, rn)] == values[i][j], "内部错误：字距未被保留"

    return {
        "groups_left": groups_left,
        "groups_right": groups_right,
        "glyph_group_left": glyph_group_left,
        "glyph_group_right": glyph_group_right,
        "rules": rules,
        "exceptions": exceptions,
        "cells": cells,
        "cost": len(rules) + len(exceptions),
        "rule_count": len(rules),
        "exception_count": len(exceptions),
    }
