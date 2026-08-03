"""Tests for input validation and guardrail functions."""

import pytest
from src.guardrails import validate_user_prefs, validate_songs, sanitize_query, compute_confidence


def test_validate_rejects_missing_energy():
    ok, msg = validate_user_prefs({"genre": "pop", "mood": "happy"})
    assert not ok
    assert "energy" in msg


def test_validate_rejects_energy_out_of_range():
    ok, msg = validate_user_prefs({"genre": "pop", "mood": "happy", "energy": 1.5})
    assert not ok
    assert "0.0" in msg or "1.0" in msg


def test_validate_accepts_valid_prefs():
    ok, msg = validate_user_prefs({"genre": "lofi", "mood": "chill", "energy": 0.4,
                                    "valence": 0.6, "likes_acoustic": True})
    assert ok
    assert msg == ""


def test_validate_songs_rejects_empty():
    ok, msg = validate_songs([])
    assert not ok


def test_validate_songs_rejects_missing_field():
    ok, msg = validate_songs([{"title": "Song", "artist": "X", "genre": "pop"}])
    assert not ok
    assert "mood" in msg or "energy" in msg


def test_sanitize_query_strips_whitespace():
    assert sanitize_query("  chill music  ") == "chill music"


def test_sanitize_query_caps_length():
    long_query = "a" * 600
    assert len(sanitize_query(long_query)) == 500


def test_compute_confidence_perfect_match():
    # A song with score 5.5 (max possible) should return confidence ≈ 1.0
    mock_recs = [({"title": "X"}, 5.5, "all matches")]
    assert compute_confidence(mock_recs) == 1.0


def test_compute_confidence_empty():
    assert compute_confidence([]) == 0.0


def test_compute_confidence_typical():
    mock_recs = [({"title": "X"}, 3.5, "partial match")]
    conf = compute_confidence(mock_recs)
    assert 0.5 < conf < 0.75
