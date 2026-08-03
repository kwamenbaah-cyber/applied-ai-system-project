"""Unit tests for core recommender logic — ported from Module 3 with updated imports."""

import pytest
from src.recommender import load_songs, recommend_songs, score_song


SAMPLE_PREFS = {
    "genre": "pop",
    "mood": "happy",
    "energy": 0.80,
    "valence": 0.85,
    "likes_acoustic": False,
}

SAMPLE_SONGS = [
    {
        "id": 1, "title": "Pop Hit", "artist": "Artist A",
        "genre": "pop", "mood": "happy", "energy": 0.82, "tempo_bpm": 118,
        "valence": 0.84, "danceability": 0.79, "acousticness": 0.18,
        "popularity": 78, "release_decade": 2020, "instrumentalness": 0.02,
        "speechiness": 0.05, "loudness_norm": 0.72,
    },
    {
        "id": 2, "title": "Chill Loop", "artist": "Artist B",
        "genre": "lofi", "mood": "chill", "energy": 0.42, "tempo_bpm": 78,
        "valence": 0.56, "danceability": 0.62, "acousticness": 0.71,
        "popularity": 62, "release_decade": 2020, "instrumentalness": 0.45,
        "speechiness": 0.04, "loudness_norm": 0.38,
    },
]


def test_score_song_genre_match_awards_bonus():
    score, reasons = score_song(SAMPLE_PREFS, SAMPLE_SONGS[0])
    assert score > 2.0
    assert any("genre match" in r for r in reasons)


def test_score_song_genre_mismatch_no_bonus():
    score_pop, _ = score_song(SAMPLE_PREFS, SAMPLE_SONGS[0])
    score_lofi, _ = score_song(SAMPLE_PREFS, SAMPLE_SONGS[1])
    assert score_pop > score_lofi


def test_recommend_songs_returns_correct_count():
    recs = recommend_songs(SAMPLE_PREFS, SAMPLE_SONGS, k=2)
    assert len(recs) == 2


def test_recommend_songs_top_is_best_match():
    recs = recommend_songs(SAMPLE_PREFS, SAMPLE_SONGS, k=2)
    assert recs[0][0]["genre"] == "pop"


def test_recommend_songs_scores_descending():
    recs = recommend_songs(SAMPLE_PREFS, SAMPLE_SONGS, k=2)
    assert recs[0][1] >= recs[1][1]


def test_recommend_returns_explanation_string():
    recs = recommend_songs(SAMPLE_PREFS, SAMPLE_SONGS, k=1)
    assert isinstance(recs[0][2], str)
    assert len(recs[0][2]) > 0


def test_load_songs_returns_non_empty_list():
    import os
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")
    songs = load_songs(csv_path)
    assert len(songs) > 0
    assert "title" in songs[0]
    assert "energy" in songs[0]
    assert isinstance(songs[0]["energy"], float)
