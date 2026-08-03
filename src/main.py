"""CLI runner for VibeFinder 2.0 — demonstrates classic, RAG-enhanced, and agentic modes."""

import os
import sys
import json
import logging

# Load .env if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.recommender import load_songs, recommend_songs
from src.rag import retrieve, format_context
from src.guardrails import validate_user_prefs, validate_songs, compute_confidence

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

logging.basicConfig(level=logging.WARNING)

_SONGS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")


PROFILES = {
    "Happy Pop Fan": {
        "genre": "pop", "mood": "happy", "energy": 0.80,
        "valence": 0.85, "likes_acoustic": False,
    },
    "Chill Lofi Listener": {
        "genre": "lofi", "mood": "chill", "energy": 0.38,
        "valence": 0.58, "likes_acoustic": True,
    },
    "High-Energy EDM Head": {
        "genre": "EDM", "mood": "intense", "energy": 0.95,
        "valence": 0.65, "likes_acoustic": False,
    },
    "Moody Synthwave Night": {
        "genre": "synthwave", "mood": "moody", "energy": 0.72,
        "valence": 0.45, "likes_acoustic": False,
    },
    "Acoustic Folk Wanderer": {
        "genre": "folk", "mood": "relaxed", "energy": 0.32,
        "valence": 0.72, "likes_acoustic": True,
    },
}


def _divider(char: str = "=", width: int = 68) -> str:
    return char * width


def _print_recs(label: str, recs: list, mode: str = "balanced") -> None:
    print(f"\n{_divider()}")
    print(f"  {label}  [mode: {mode}]")
    print(_divider())
    if HAS_TABULATE:
        rows = [
            [i, r[0]["title"], r[0]["artist"], f"{r[1]:.2f}", r[2]]
            for i, r in enumerate(recs, 1)
        ]
        print(tabulate(rows,
                       headers=["#", "Title", "Artist", "Score", "Reasons"],
                       tablefmt="rounded_outline",
                       maxcolwidths=[3, 22, 16, 6, 46]))
    else:
        for i, (song, score, explanation) in enumerate(recs, 1):
            print(f"  {i}. {song['title']} by {song['artist']}  |  Score: {score:.2f}")
            print(f"     {explanation}")
            print()


def run_classic(songs: list) -> None:
    """Reproduces the Module 3 baseline: one table per profile, balanced mode."""
    print("\n" + _divider())
    print("  MODE 1: CLASSIC RECOMMENDER  (Module 3 baseline)")
    print(_divider())
    for name, prefs in PROFILES.items():
        recs = recommend_songs(prefs, songs, k=5, mode="balanced")
        _print_recs(name, recs)


def run_rag_enhanced(songs: list) -> None:
    """Shows RAG context retrieval alongside recommendations."""
    print("\n" + _divider())
    print("  MODE 2: RAG-ENHANCED RECOMMENDATIONS")
    print(_divider())
    for name, prefs in PROFILES.items():
        docs = retrieve(prefs["genre"], prefs["mood"])
        context = format_context(docs)
        recs = recommend_songs(prefs, songs, k=3, mode="balanced")
        confidence = compute_confidence(recs)

        print(f"\n--- {name} ---")
        print(f"\n[Retrieved Context — {len(docs)} docs]")
        # Print a short excerpt of each retrieved doc
        for doc in docs:
            snippet = doc["content"][:120].replace("\n", " ")
            print(f"  [{doc['id']}] {snippet}...")
        print(f"\n[Top 3 Recommendations]  confidence: {confidence:.0%}")
        _print_recs(name, recs)


def run_agentic(query: str) -> None:
    """Runs the full 5-step Claude agent pipeline on a natural-language query."""
    print("\n" + _divider())
    print("  MODE 3: AGENTIC PIPELINE")
    print(_divider())
    print(f"\n  Query: \"{query}\"\n")

    try:
        from src.agent import run_agent
    except ImportError as e:
        print(f"  [ERROR] Could not import agent module: {e}")
        return

    result = run_agent(query)

    if "error" in result:
        print(f"  [ERROR] {result['error']}")
        return

    print(f"  Parsed Profile : {json.dumps(result['profile'], indent=2)}")
    print(f"\n  Critique       : {result['critique']}")
    print(f"\n  Confidence     : {result['confidence']:.0%}")
    print(f"\n  Explanation    :\n  {result['explanation']}")
    print(f"\n  Reasoning Trace ({len(result['reasoning_trace'])} steps):")
    for step in result["reasoning_trace"]:
        print(f"    [{step['step']}] ", end="")
        # Print a compact one-liner per step
        for k, v in step.items():
            if k != "step":
                val = str(v)[:80]
                print(f"{k}={val}", end="  ")
        print()

    print(f"\n  Top Recommendations:")
    _print_recs(f"Agent result for: {query[:40]}", result["recommendations"])


def main() -> None:
    songs = load_songs(_SONGS_PATH)
    print(f"Loaded {len(songs)} songs.\n")

    ok, err = validate_songs(songs)
    if not ok:
        print(f"[GUARDRAIL] Catalog error: {err}")
        sys.exit(1)

    # Validate all preset profiles
    for name, prefs in PROFILES.items():
        valid, msg = validate_user_prefs(prefs)
        if not valid:
            print(f"[GUARDRAIL] Profile '{name}' invalid: {msg}")

    run_classic(songs)
    run_rag_enhanced(songs)

    # Agentic demo — works with or without API key
    DEMO_QUERY = "I want something chill and mellow to study to, preferably acoustic"
    run_agentic(DEMO_QUERY)


if __name__ == "__main__":
    main()
