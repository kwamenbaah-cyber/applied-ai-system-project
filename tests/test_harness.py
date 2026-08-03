"""Evaluation harness — runs predefined test cases and prints a pass/fail summary.

Usage:
    python -m tests.test_harness
    # or via pytest: pytest tests/test_harness.py -v
"""

import os
import sys
from typing import Dict, List, Tuple

from src.recommender import load_songs, recommend_songs
from src.rag import retrieve
from src.guardrails import validate_user_prefs, validate_songs, compute_confidence

_SONGS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")

# ── Test case definitions ────────────────────────────────────────────────────

TEST_CASES = [
    {
        "id": "TC01",
        "description": "Pop/happy profile — top result should be pop genre",
        "prefs": {"genre": "pop", "mood": "happy", "energy": 0.80, "valence": 0.85, "likes_acoustic": False},
        "check": lambda recs: recs[0][0]["genre"] == "pop",
        "expected": "top song is genre=pop",
    },
    {
        "id": "TC02",
        "description": "Lofi/chill profile — top result should be lofi or chill mood",
        "prefs": {"genre": "lofi", "mood": "chill", "energy": 0.38, "valence": 0.58, "likes_acoustic": True},
        "check": lambda recs: recs[0][0]["genre"] == "lofi" or recs[0][0]["mood"] == "chill",
        "expected": "top song is lofi or chill",
    },
    {
        "id": "TC03",
        "description": "EDM/intense — top score should be above 3.0 (strong match exists)",
        "prefs": {"genre": "EDM", "mood": "intense", "energy": 0.95, "valence": 0.65, "likes_acoustic": False},
        "check": lambda recs: recs[0][1] > 3.0,
        "expected": "top score > 3.0",
    },
    {
        "id": "TC04",
        "description": "Scores are returned in descending order",
        "prefs": {"genre": "pop", "mood": "happy", "energy": 0.80, "valence": 0.85, "likes_acoustic": False},
        "check": lambda recs: all(recs[i][1] >= recs[i+1][1] for i in range(len(recs)-1)),
        "expected": "scores descending",
    },
    {
        "id": "TC05",
        "description": "Explanation strings are non-empty for all top 5",
        "prefs": {"genre": "synthwave", "mood": "moody", "energy": 0.72, "valence": 0.45, "likes_acoustic": False},
        "check": lambda recs: all(isinstance(r[2], str) and len(r[2]) > 0 for r in recs),
        "expected": "all explanations non-empty",
    },
    {
        "id": "TC06",
        "description": "Confidence score is between 0 and 1",
        "prefs": {"genre": "folk", "mood": "relaxed", "energy": 0.32, "valence": 0.72, "likes_acoustic": True},
        "check": lambda recs: 0.0 <= compute_confidence(recs) <= 1.0,
        "expected": "confidence in [0, 1]",
    },
    {
        "id": "TC07",
        "description": "Guardrail rejects energy > 1.0",
        "prefs": {"genre": "pop", "mood": "happy", "energy": 1.5},
        "check": None,  # special case — tests validate_user_prefs directly
        "expected": "validation fails for energy=1.5",
    },
    {
        "id": "TC08",
        "description": "RAG retrieves at least 1 doc for lofi+chill",
        "prefs": None,  # RAG-only test
        "check": None,
        "expected": "RAG returns ≥1 doc",
    },
]

# ── Runner ───────────────────────────────────────────────────────────────────

def run_harness() -> Tuple[int, int]:
    songs = load_songs(_SONGS_PATH)
    ok_catalog, err = validate_songs(songs)
    if not ok_catalog:
        print(f"FATAL: catalog invalid — {err}")
        sys.exit(1)

    passed = 0
    failed = 0
    rows = []

    for tc in TEST_CASES:
        tc_id = tc["id"]
        desc = tc["description"]
        expected = tc["expected"]

        try:
            # Special-case TC07: guardrail test
            if tc_id == "TC07":
                ok, _ = validate_user_prefs(tc["prefs"])
                result = not ok  # we WANT validation to fail
                label = "PASS" if result else "FAIL"

            # Special-case TC08: RAG test
            elif tc_id == "TC08":
                docs = retrieve("lofi", "chill")
                result = len(docs) >= 1
                label = "PASS" if result else "FAIL"

            else:
                recs = recommend_songs(tc["prefs"], songs, k=5, mode="balanced")
                result = tc["check"](recs)
                label = "PASS" if result else "FAIL"

        except Exception as e:
            result = False
            label = "ERROR"
            desc = f"{desc} [exception: {e}]"

        if label == "PASS":
            passed += 1
        else:
            failed += 1

        rows.append((tc_id, label, desc, expected))

    # Print summary table
    print("\n" + "=" * 72)
    print("  EVALUATION HARNESS RESULTS")
    print("=" * 72)
    header = f"{'ID':<6}  {'Result':<8}  {'Description':<38}  {'Expected'}"
    print(header)
    print("-" * 72)
    for tc_id, label, desc, expected in rows:
        mark = "✓" if label == "PASS" else "✗"
        print(f"{tc_id:<6}  {mark} {label:<6}  {desc[:37]:<38}  {expected}")

    print("=" * 72)
    print(f"  {passed}/{passed+failed} tests passed")
    if failed == 0:
        print("  All checks passed.")
    else:
        print(f"  {failed} check(s) failed — review output above.")
    print("=" * 72 + "\n")

    return passed, failed


# ── pytest-compatible wrappers ───────────────────────────────────────────────

def test_harness_all_pass():
    """Runs the full harness as a single pytest test; fails if any case fails."""
    passed, failed = run_harness()
    assert failed == 0, f"{failed} harness test(s) failed"


if __name__ == "__main__":
    passed, failed = run_harness()
    sys.exit(0 if failed == 0 else 1)
