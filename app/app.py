"""Flask web app for kerning table simplification."""

import os
import sys

# Allow both ``python app/app.py`` (script) and ``from app import app`` (package).
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from solver import SolverError, parse_matrix, solve
else:
    from .solver import SolverError, parse_matrix, solve

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/parse")
def api_parse():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    try:
        matrix = parse_matrix(text)
    except SolverError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "matrix": matrix})


@app.post("/api/solve")
def api_solve():
    payload = request.get_json(silent=True) or {}
    try:
        matrix = parse_matrix(payload.get("text", ""))
        result = solve(
            matrix,
            left_max_groups=payload.get("left_max_groups"),
            right_max_groups=payload.get("right_max_groups"),
            left_locked=payload.get("left_locked") or [],
            right_locked=payload.get("right_locked") or [],
            # Soft hints: unlocked glyph group assignments.  When the
            # payload omits them the original (draft-free) rule applies.
            left_draft=payload.get("left_draft"),
            right_draft=payload.get("right_draft"),
        )
    except SolverError as exc:
        # No feasible solution / bad input: the frontend clears any old plan.
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "result": result, "matrix": matrix})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
