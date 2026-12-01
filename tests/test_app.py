"""HTTP-level smoke tests for the Flask app (requires Flask)."""

import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import pytest  # noqa: E402

pytest.importorskip("flask")

from app.app import app  # noqa: E402


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    return app.test_client()


SAMPLE = """,      A     V     W     O
A      0   -80   -70     0
V    -90     0     0     0
W    -75     0     0     0
O      0     0     0     0
"""


def test_index_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "字距表精简器".encode() in resp.data


def test_parse_endpoint(client):
    resp = client.post("/api/parse", json={"text": SAMPLE})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] and data["matrix"]["left"] == ["A", "V", "W", "O"]


def test_parse_error_returns_400(client):
    resp = client.post("/api/parse", json={"text": "not a matrix"})
    assert resp.status_code == 400
    assert not resp.get_json()["ok"]


def test_solve_endpoint_preserves_values(client):
    resp = client.post("/api/solve", json={"text": SAMPLE})
    data = resp.get_json()
    assert resp.status_code == 200 and data["ok"]
    result = data["result"]
    assert result["cost"] == result["rule_count"] + result["exception_count"]
    eff = {(c["left"], c["right"]): c["effective"] for c in result["cells"]}
    matrix = data["matrix"]
    for i, l in enumerate(matrix["left"]):
        for j, r in enumerate(matrix["right"]):
            assert eff[(l, r)] == matrix["values"][i][j]


def test_solve_infeasible_locking(client):
    payload = {
        "text": ", A B\nX 1 2\nY 3 4\n",
        "left_max_groups": 1,
        "left_locked": [[0], [1]],
    }
    resp = client.post("/api/solve", json=payload)
    assert resp.status_code == 400
    assert "锁定" in resp.get_json()["error"]


def test_solve_with_locked_groups(client):
    payload = {"text": SAMPLE, "left_locked": [[0]], "left_max_groups": 3}
    resp = client.post("/api/solve", json=payload)
    data = resp.get_json()
    assert resp.status_code == 200 and data["ok"]
    locked = [g for g in data["result"]["groups_left"] if g["locked"]]
    assert len(locked) == 1 and locked[0]["members"] == ["A"]


TIED = """, R0 R1 R2 R3
L0 -2 2 0 2
L1 -1 0 0 0
L2 0 0 2 2
"""


def test_solve_without_draft_keeps_original_rule(client):
    # No draft fields at all: original selection + draft bookkeeping flags.
    resp = client.post("/api/solve", json={"text": TIED})
    data = resp.get_json()
    assert resp.status_code == 200 and data["ok"]
    result = data["result"]
    assert result["draft_used"] is False
    assert result["draft_moves_total"] == 0
    # Explicit nulls must behave identically.
    resp2 = client.post("/api/solve", json={
        "text": TIED, "left_draft": None, "right_draft": None,
    })
    r2 = resp2.get_json()["result"]
    assert r2["groups_left"] == result["groups_left"]
    assert r2["groups_right"] == result["groups_right"]


def test_solve_with_draft_steers_grouping(client):
    # The page sends full per-side drafts (every glyph covered, locks intact).
    payload = {
        "text": TIED,
        "left_draft": [[0, 1], [2]],
        "right_draft": [[0, 1], [2, 3]],
    }
    resp = client.post("/api/solve", json=payload)
    data = resp.get_json()
    assert resp.status_code == 200 and data["ok"]
    result = data["result"]
    assert result["draft_used"] is True
    assert result["draft_moves_total"] == 0
    left_members = {tuple(g["members"]) for g in result["groups_left"]}
    right_members = {tuple(g["members"]) for g in result["groups_right"]}
    assert {("L0", "L1"), ("L2",)} == left_members
    assert {("R0", "R1"), ("R2", "R3")} == right_members


def test_solve_bad_draft_returns_400(client):
    resp = client.post("/api/solve", json={
        "text": TIED,
        "left_draft": [[0, 1]],  # glyph L2 missing
    })
    assert resp.status_code == 400
    assert not resp.get_json()["ok"]
