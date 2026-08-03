"""Input validation, output guardrails, and confidence scoring."""

from typing import Dict, List, Tuple, Any


KNOWN_GENRES = {
    "pop", "lofi", "rock", "edm", "ambient", "jazz", "synthwave",
    "indie pop", "folk", "classical", "hip-hop", "r&b", "metal", "country", "latin",
}

KNOWN_MOODS = {"happy", "chill", "intense", "moody", "relaxed", "focused"}


class ValidationError(ValueError):
    pass


def validate_user_prefs(prefs: Dict) -> Tuple[bool, str]:
    """Returns (True, '') if prefs are valid, otherwise (False, error_message)."""
    required = ["genre", "mood", "energy"]
    for field in required:
        if field not in prefs:
            return False, f"Missing required field: '{field}'"

    energy = prefs.get("energy")
    if not isinstance(energy, (int, float)) or not (0.0 <= energy <= 1.0):
        return False, f"'energy' must be a float between 0.0 and 1.0, got: {energy!r}"

    valence = prefs.get("valence")
    if valence is not None and not (0.0 <= valence <= 1.0):
        return False, f"'valence' must be between 0.0 and 1.0, got: {valence!r}"

    genre = str(prefs.get("genre", "")).lower()
    if genre not in KNOWN_GENRES:
        # Warn but don't reject — unknown genre just won't get genre-match bonus
        pass

    return True, ""


def validate_songs(songs: List[Dict]) -> Tuple[bool, str]:
    """Checks that the songs list is non-empty and each song has required fields."""
    if not songs:
        return False, "Song catalog is empty."
    required = ["title", "artist", "genre", "mood", "energy"]
    for i, song in enumerate(songs):
        for field in required:
            if field not in song:
                return False, f"Song at index {i} is missing field '{field}'"
    return True, ""


def sanitize_query(query: str) -> str:
    """Basic string sanitization: strip, collapse whitespace, cap length."""
    query = " ".join(query.strip().split())
    return query[:500]


def compute_confidence(recs: List[Tuple[Any, float, str]], max_possible: float = 5.5) -> float:
    """Returns a 0–1 confidence score based on how well the top recommendation scored.

    max_possible is the theoretical maximum score in balanced mode (genre 2 + mood 1 + energy 1 + valence 0.5 + acoustic 0.5).
    """
    if not recs:
        return 0.0
    top_score = recs[0][1]
    # Clamp to [0, 1]
    return round(min(max(top_score / max_possible, 0.0), 1.0), 3)
