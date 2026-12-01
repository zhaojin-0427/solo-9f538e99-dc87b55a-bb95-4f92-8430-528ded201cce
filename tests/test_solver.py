"""Self-tests for the kerning simplification solver."""

import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

try:
    import pytest
except ImportError:  # bare-stdlib environment: use the local shim
    import pytest_shim as pytest

from solver import SolverError, parse_matrix, solve


def m(text):
    return parse_matrix(text)


def assert_preserves(matrix, result):
    eff = {(c["left"], c["right"]): c["effective"] for c in result["cells"]}
    for i, l in enumerate(matrix["left"]):
        for j, r in enumerate(matrix["right"]):
            assert eff[(l, r)] == matrix["values"][i][j]


def assert_minimal(matrix, result, left_max=3, right_max=3,
                   left_locked=None, right_locked=None):
    """Brute-force every allowed grouping and confirm the reported cost is minimal."""
    nl, nr = len(matrix["left"]), len(matrix["right"])

    def partitions(items, k):
        items = tuple(items)
        if not items:
            yield ()
            return
        def rec(idx, labels, used):
            if idx == len(items):
                blocks = {}
                for g, lab in zip(items, labels):
                    blocks.setdefault(lab, []).append(g)
                yield tuple(frozenset(v) for v in blocks.values())
                return
            for lab in range(used):
                yield from rec(idx + 1, labels + [lab], used)
            if used < k:
                yield from rec(idx + 1, labels + [used], used + 1)
        yield from rec(0, [], 0)

    def block_cost(cells):
        freq = {}
        for v in cells:
            freq[v] = freq.get(v, 0) + 1
        if len(freq) == 1:
            (v,) = freq
            return 0 if v == 0 else 1
        return min(
            (1 if v != 0 else 0) + len(cells) - f
            for v, f in freq.items()
        )

    def with_locked(n, locked, maxg):
        seen = frozenset(itertools.chain.from_iterable(locked))
        free = [i for i in range(n) if i not in seen]
        for extra in partitions(free, maxg - len(locked)):
            yield tuple(frozenset(s) for s in locked) + extra

    values = matrix["values"]
    best_cost = None
    for lp in with_locked(nl, left_locked or [], left_max):
        for rp in with_locked(nr, right_locked or [], right_max):
            cost = 0
            for a in lp:
                for b in rp:
                    cost += block_cost([values[i][j] for i in a for j in b])
            best_cost = cost if best_cost is None else min(best_cost, cost)
    assert result["cost"] == best_cost


# ---------------------------------------------------------------------------

def test_parse_basic():
    mat = m("""
    ,   A   B
    L1  0 -40
    L2 -40  0
    """)
    assert mat["left"] == ["L1", "L2"]
    assert mat["right"] == ["A", "B"]
    assert mat["values"] == [[0, -40], [-40, 0]]


def test_parse_star_header_and_comments():
    mat = m("""
# comment
*  A  B
X  1  2
""")
    assert mat["right"] == ["A", "B"]
    assert mat["values"] == [[1, 2]]


def test_parse_errors():
    with pytest.raises(SolverError):
        m("X 1 2")  # no header / no rows
    with pytest.raises(SolverError):
        m(", A B\nX 1")  # ragged row
    with pytest.raises(SolverError):
        m(", A B\nX 1 x")  # non-integer
    with pytest.raises(SolverError):
        m(", A A\nX 1 2")  # duplicate right glyph
    with pytest.raises(SolverError):
        m(", A\nX 1\nX 2")  # duplicate left glyph


def test_all_zero_single_group():
    mat = m("""
    , A B C
    X 0 0 0
    Y 0 0 0
    """)
    res = solve(mat)
    assert res["cost"] == 0
    assert res["rules"] == [] and res["exceptions"] == []
    assert len(res["groups_left"]) == 1 and len(res["groups_right"]) == 1
    assert_preserves(mat, res)


def test_single_value_block_is_rule_not_exceptions():
    # One 2x2 block all equal -50: a single non-zero rule, zero exceptions.
    mat = m("""
    , A B
    X -50 -50
    Y -50 -50
    """)
    res = solve(mat)
    assert res["rule_count"] == 1
    assert res["exception_count"] == 0
    assert res["rules"][0]["value"] == -50
    assert_preserves(mat, res)
    assert_minimal(mat, res)


def test_exception_zero_overrides_group_rule():
    # Group pair would carry rule -40, but one cell is 0 -> 0-exception allowed.
    mat = m("""
    ,  A   B
    X -40 -40
    Y -40   0
    """)
    res = solve(mat)
    zero_ex = [e for e in res["exceptions"] if e["value"] == 0]
    assert zero_ex and zero_ex[0] == {"left": "Y", "right": "B", "value": 0}
    rule_vals = {r["value"] for r in res["rules"]}
    assert -40 in rule_vals
    assert_preserves(mat, res)
    assert_minimal(mat, res)


def test_preserves_and_minimal_on_sample():
    mat = m("""
    ,      A     V     W     O
    A      0   -80   -70     0
    V    -90     0     0     0
    W    -75     0     0     0
    O      0     0     0     0
    """)
    res = solve(mat)
    assert_preserves(mat, res)
    assert_minimal(mat, res)
    # V,W should share groups on both sides (same kernel rows/columns pattern).
    left_groups = {g["id"]: g["members"] for g in res["groups_left"]}
    right_groups = {g["id"]: g["members"] for g in res["groups_right"]}
    assert any({"V", "W"} <= set(mem) for mem in left_groups.values())
    assert any({"V", "W"} <= set(mem) for mem in right_groups.values())


def test_locked_group_members_fixed():
    mat = m("""
    , A B C
    X 1 1 0
    Y 1 0 2
    Z 0 2 0
    """)
    # Lock {X} alone on the left; it must stay a singleton.
    res = solve(mat, left_locked=[[0]])
    assert_preserves(mat, res)
    locked = [g for g in res["groups_left"] if g["locked"]]
    assert len(locked) == 1 and locked[0]["members"] == ["X"]
    assert_minimal(mat, res, left_locked=[[0]])


def test_locked_groups_cover_all_glyphs():
    mat = m("""
    , A B
    X 1 2
    Y 3 4
    """)
    res = solve(mat, left_max_groups=2, right_max_groups=2,
                left_locked=[[0], [1]], right_locked=[[0], [1]])
    assert_preserves(mat, res)
    assert {tuple(g["members"]) for g in res["groups_left"]} == {("X",), ("Y",)}
    # Every cell differs inside its singleton pair -> four single-cell rules.
    assert res["exception_count"] == 0
    assert res["rule_count"] == 4


def test_too_many_locked_groups_is_infeasible():
    mat = m(", A B\nX 1 2\nY 3 4\n")
    with pytest.raises(SolverError, match="锁定"):
        solve(mat, left_max_groups=1, left_locked=[[0], [1]])


def test_overlapping_locked_groups_rejected():
    mat = m(", A B\nX 1 2\nY 3 4\n")
    with pytest.raises(SolverError, match="只能归一个组"):
        solve(mat, left_locked=[[0, 1], [1]])


def test_bad_max_groups():
    mat = m(", A\nX 1\n")
    with pytest.raises(SolverError):
        solve(mat, left_max_groups=4)
    with pytest.raises(SolverError):
        solve(mat, left_max_groups=0)


def test_malformed_locked_payload_rejected():
    mat = m(", A B\nX 1 2\nY 3 4\n")
    with pytest.raises(SolverError):
        solve(mat, left_locked="not-a-list")
    with pytest.raises(SolverError):
        solve(mat, left_locked=[[9]])  # index out of range
    with pytest.raises(SolverError):
        solve(mat, left_locked=[["x"]])  # non-integer index
    with pytest.raises(SolverError):
        solve(mat, left_locked=[[]])  # empty locked group


def test_negative_and_distinct_values_choose_best_rule():
    # 2x3 block: value -10 appears 5 times, 99 once -> rule -10, one exception.
    mat = m("""
    , A B C
    X -10 -10 -10
    Y -10 -10 99
    """)
    res = solve(mat)
    assert res["rule_count"] == 1 and res["exception_count"] == 1
    assert res["rules"][0]["value"] == -10
    assert_preserves(mat, res)


def test_max_eight_glyphs_full_matrix():
    left = [f"L{i}" for i in range(8)]
    right = [f"R{i}" for i in range(8)]
    rows = [", " + " ".join(right)]
    for i, l in enumerate(left):
        rows.append(l + " " + " ".join(str((i * 3 + j * 5) % 7 - 3) for j in range(8)))
    mat = m("\n".join(rows))
    res = solve(mat)
    assert_preserves(mat, res)
    assert_minimal(mat, res)
    # Respect the 3-group cap.
    assert len(res["groups_left"]) <= 3 and len(res["groups_right"]) <= 3


def test_more_than_eight_glyphs_rejected():
    header = ", " + " ".join(f"R{j}" for j in range(9))
    rows = [header] + [f"L{i} " + " ".join(["0"] * 9) for i in range(2)]
    with pytest.raises(SolverError, match="最多 8"):
        m("\n".join(rows))


def test_cell_provenance_sources():
    mat = m("""
    ,  A   B
    X -40 -40
    Y -40   0
    """)
    res = solve(mat)
    sources = {(c["left"], c["right"]): c["source"] for c in res["cells"]}
    assert sources[("X", "A")] == "rule"
    assert sources[("Y", "B")] == "exception"
    # A fully zero pair somewhere: default source.
    mat2 = m("""
    , A B
    X 0 0
    Y 0 1
    """)
    res2 = solve(mat2)
    src2 = {(c["left"], c["right"]): c["source"] for c in res2["cells"]}
    assert src2[("X", "A")] == "default"
    assert_preserves(mat2, res2)


# ---------------------------------------------------------------------------
# Draft groupings (soft hints) — the ignored-hint fix
# ---------------------------------------------------------------------------

# A 3x4 matrix whose optimum (5 rules+exceptions, 4 groups total) has several
# distinct tied groupings, so the third tie-break actually has work to do.
TIED_MATRIX = """, R0 R1 R2 R3
L0 -2 2 0 2
L1 -1 0 0 0
L2 0 0 2 2
"""


def _blocks(mat, res, side):
    key = "groups_left" if side == "left" else "groups_right"
    names = mat["left"] if side == "left" else mat["right"]
    return tuple(sorted(
        frozenset(names.index(n) for n in g["members"]) for g in res[key]
    ))


def test_draft_steers_tied_optimum_to_hinted_grouping():
    mat = m(TIED_MATRIX)
    base = solve(mat)
    draft_l = [[0, 1], [2]]
    draft_r = [[0, 1], [2, 3]]
    res = solve(mat, left_draft=draft_l, right_draft=draft_r)
    assert_preserves(mat, res)
    assert_minimal(mat, res)
    # Same first two objectives as the draft-free winner.
    assert res["cost"] == base["cost"]
    assert (len(res["groups_left"]) + len(res["groups_right"])
            == len(base["groups_left"]) + len(base["groups_right"]))
    # ... but the grouping now follows the supplied draft exactly.
    assert _blocks(mat, res, "left") == tuple(sorted(frozenset(b) for b in draft_l))
    assert _blocks(mat, res, "right") == tuple(sorted(frozenset(b) for b in draft_r))
    assert res["draft_moves_total"] == 0
    assert res["draft_used"] is True


def test_draft_group_numbers_are_renumberable():
    # Same partitions as above, with the group slots shuffled: a pure
    # renumbering must cost zero moves and yield the same actual grouping.
    mat = m(TIED_MATRIX)
    res = solve(mat, left_draft=[[2], [0, 1]], right_draft=[[2, 3], [0, 1]])
    assert res["draft_moves_left"] == 0
    assert res["draft_moves_right"] == 0
    # The partition matches the draft; output order is independently sorted
    # (smallest member first), so compare as sets of blocks.
    assert set(_blocks(mat, res, "left")) == {frozenset({2}), frozenset({0, 1})}
    assert set(_blocks(mat, res, "right")) == {frozenset({2, 3}), frozenset({0, 1})}


def test_draft_never_overrides_count_or_group_objectives():
    # A close-to-draft but heavier grouping must lose: rule 1 (total count)
    # and rule 2 (group count) both dominate the hint distance.
    mat = m(TIED_MATRIX)
    base = solve(mat)
    res = solve(mat, left_draft=[[0], [1], [2]], right_draft=[[0], [1], [2, 3]])
    assert res["cost"] == base["cost"]
    assert (len(res["groups_left"]) + len(res["groups_right"])
            == len(base["groups_left"]) + len(base["groups_right"]))
    assert_minimal(mat, res)

    # All-zero 4x4 collapses to one group per side no matter how the draft
    # splits the glyphs, because fewer groups wins the second tie-break.
    zero = m(""", A B C D
    X 0 0 0 0
    Y 0 0 0 0
    Z 0 0 0 0
    W 0 0 0 0
    """)
    r2 = solve(zero, left_draft=[[0], [1], [2, 3]],
               right_draft=[[0, 1], [2], [3]])
    assert r2["cost"] == 0
    assert len(r2["groups_left"]) == 1 and len(r2["groups_right"]) == 1
    assert_preserves(zero, r2)


def test_draft_distance_counts_only_unlocked_moves():
    # Lock {L0}; among unlocked glyphs one move (L1 vs L2 swapped blocks) is
    # the minimum for the hinted partition; the locked glyph never counts.
    mat = m(TIED_MATRIX)
    res = solve(mat, left_locked=[[0]],
                left_draft=[[0], [1, 2]],
                right_draft=[[0, 1], [2, 3]])
    locked = [g for g in res["groups_left"] if g["locked"]]
    assert len(locked) == 1 and locked[0]["members"] == ["L0"]
    assert res["draft_moves_left"] == 0
    assert_preserves(mat, res)
    assert_minimal(mat, res, left_locked=[[0]])


def test_draft_with_different_group_count_counts_unpaired_blocks():
    # 3 singleton draft groups vs a 2-group optimum: one block can pair with
    # one singleton, the remaining glyphs are unpaired and count as moved.
    mat = m(TIED_MATRIX)
    res = solve(mat, left_draft=[[0], [1], [2]],
                right_draft=[[0, 1], [2, 3]])
    assert res["cost"] == solve(mat)["cost"]
    assert res["draft_moves_left"] >= 1


def test_malformed_draft_rejected():
    mat = m(TIED_MATRIX)
    bad_drafts = [
        "not-a-list",
        [],
        [[]],                                   # empty block
        [[0, 1]],                               # not all glyphs covered
        [[0, 1], [1, 2]],                       # overlapping glyph
        [[0], [1], [2], [99]],                  # index out of range
        [["x"]],                                # non-integer index
    ]
    for draft in bad_drafts:
        with pytest.raises(SolverError):
            solve(mat, left_draft=draft)
    # More draft groups than the cap.
    with pytest.raises(SolverError, match="组数上限"):
        solve(mat, left_max_groups=2, left_draft=[[0], [1], [2]])
    # Draft must keep every locked group intact.
    with pytest.raises(SolverError, match="锁组"):
        solve(mat, left_locked=[[0]], left_draft=[[0, 1], [2]])


def test_no_draft_reproduces_original_selection():
    # Bare call and explicit None drafts must follow the original rule order.
    mat = m(TIED_MATRIX)
    bare = solve(mat)
    explicit = solve(mat, left_draft=None, right_draft=None)
    assert bare["groups_left"] == explicit["groups_left"]
    assert bare["groups_right"] == explicit["groups_right"]
    assert bare["cost"] == explicit["cost"]
    assert bare["draft_used"] is False
    assert bare["draft_moves_total"] == 0
    assert_minimal(mat, bare)


def test_draft_on_full_size_matrix_stays_seconds_level():
    left = [f"L{i}" for i in range(8)]
    right = [f"R{i}" for i in range(8)]
    rows = [", " + " ".join(right)]
    for i, l in enumerate(left):
        rows.append(l + " " + " ".join(str((i * 3 + j * 5) % 7 - 3) for j in range(8)))
    mat = m("\n".join(rows))
    import time
    t0 = time.perf_counter()
    res = solve(mat, left_draft=[[0, 1, 2], [3, 4, 5], [6, 7]],
                right_draft=[[0, 1], [2, 3, 4], [5, 6, 7]])
    elapsed = time.perf_counter() - t0
    assert_preserves(mat, res)
    assert_minimal(mat, res)
    assert elapsed < 10.0
