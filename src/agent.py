"""Agentic workflow — multi-step Claude-powered music recommendation with RAG and self-critique.

Steps:
  1. parse_query    — Claude converts natural language to a structured UserProfile dict
  2. retrieve       — RAG fetches relevant genre/mood context from the knowledge base
  3. score          — recommender ranks songs against the parsed profile
  4. critique       — Claude checks whether the top results actually make sense
  5. explain        — Claude writes a natural-language explanation grounded in retrieved context

Requires ANTHROPIC_API_KEY in the environment (or .env file).
Falls back to a no-LLM mode if the key is missing.
"""

import os
import json
import logging
from typing import Dict, List, Any

from src.rag import retrieve, format_context
from src.recommender import load_songs, recommend_songs
from src.guardrails import validate_user_prefs, validate_songs, sanitize_query, compute_confidence

logger = logging.getLogger(__name__)

# Try importing anthropic; agent degrades gracefully if not installed or key missing
try:
    import anthropic
    _HAS_ANTHROPIC = True
except ImportError:
    _HAS_ANTHROPIC = False

_MODEL = "claude-haiku-4-5-20251001"

_SONGS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")


def _client() -> Any:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set. Export it or add it to your .env file.")
    return anthropic.Anthropic(api_key=api_key)


# ── Step 1: Parse natural language query into a structured profile ──────────

_PARSE_SYSTEM = """You are a music preference parser.
Given a natural-language description of what music someone wants to hear,
extract a JSON object with exactly these fields:
  genre        (string, one of: pop, lofi, rock, EDM, ambient, jazz, synthwave, indie pop, folk, classical, hip-hop, R&B, metal, country, latin)
  mood         (string, one of: happy, chill, intense, moody, relaxed, focused)
  energy       (float 0.0–1.0)
  likes_acoustic (boolean)
  valence      (float 0.0–1.0, where 1.0 = very positive/happy, 0.0 = very sad/negative)

Return only the JSON object, no explanation."""


def parse_query(query: str, trace: List[Dict]) -> Dict:
    """Uses Claude to convert a natural-language music request into a UserProfile dict."""
    query = sanitize_query(query)

    if not _HAS_ANTHROPIC or not os.environ.get("ANTHROPIC_API_KEY"):
        # Fallback: return a default chill/lofi profile with a note
        default = {"genre": "lofi", "mood": "chill", "energy": 0.4, "likes_acoustic": True, "valence": 0.6}
        trace.append({"step": "parse_query", "mode": "fallback", "output": default})
        return default

    client = _client()
    response = client.messages.create(
        model=_MODEL,
        max_tokens=256,
        system=_PARSE_SYSTEM,
        messages=[{"role": "user", "content": query}],
    )
    raw = response.content[0].text.strip()

    # Strip markdown fences if Claude added them
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    profile = json.loads(raw)
    trace.append({"step": "parse_query", "mode": "claude", "input": query, "output": profile})
    return profile


# ── Step 2: RAG retrieval ────────────────────────────────────────────────────

def retrieve_context(profile: Dict, trace: List[Dict]) -> str:
    """Retrieves relevant genre/mood knowledge and returns it as a formatted string."""
    docs = retrieve(profile.get("genre", ""), profile.get("mood", ""))
    context = format_context(docs)
    trace.append({"step": "retrieve_context", "docs_found": len(docs), "preview": context[:200]})
    return context


# ── Step 3: Score songs (handled by recommender module) ─────────────────────

def score_and_rank(profile: Dict, songs: List[Dict], trace: List[Dict]) -> List:
    """Runs the recommender and appends the top result titles to the trace."""
    recs = recommend_songs(profile, songs, k=5, mode="balanced")
    trace.append({
        "step": "score_and_rank",
        "top_5": [r[0]["title"] for r in recs],
        "top_scores": [round(r[1], 3) for r in recs],
    })
    return recs


# ── Step 4: Self-critique ────────────────────────────────────────────────────

_CRITIQUE_SYSTEM = """You are a music recommendation quality checker.
You will receive a user's listening preferences and a list of top-5 recommended songs.
In 2-3 sentences, evaluate whether the recommendations make sense for the stated preferences.
Be honest: flag any obvious mismatches (e.g., an intense metal track recommended to someone wanting chill music).
End your critique with one of: LOOKS_GOOD | MINOR_ISSUES | SIGNIFICANT_MISMATCH"""


def self_critique(profile: Dict, recs: List, trace: List[Dict]) -> str:
    """Claude checks whether the top recommendations are coherent with the user's preferences."""
    if not _HAS_ANTHROPIC or not os.environ.get("ANTHROPIC_API_KEY"):
        critique = "Skipped (no API key) — LOOKS_GOOD"
        trace.append({"step": "self_critique", "mode": "fallback", "output": critique})
        return critique

    client = _client()
    rec_summary = "\n".join(
        f"  {i+1}. {r[0]['title']} ({r[0]['genre']}, {r[0]['mood']}, energy={r[0]['energy']})"
        for i, r in enumerate(recs)
    )
    user_msg = (
        f"User preferences: genre={profile.get('genre')}, mood={profile.get('mood')}, "
        f"energy={profile.get('energy')}, likes_acoustic={profile.get('likes_acoustic')}\n\n"
        f"Top 5 recommendations:\n{rec_summary}"
    )
    response = client.messages.create(
        model=_MODEL,
        max_tokens=200,
        system=_CRITIQUE_SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )
    critique = response.content[0].text.strip()
    trace.append({"step": "self_critique", "mode": "claude", "output": critique})
    return critique


# ── Step 5: Generate explanation grounded in retrieved context ───────────────

_EXPLAIN_SYSTEM = """You are a music curator writing a brief recommendation note for a listener.
You have been given:
  1. The listener's preferences
  2. Music genre/mood context retrieved from a knowledge base
  3. The top 5 recommended songs with their scoring reasons

Write 3-4 sentences that:
  - Address the listener directly
  - Reference the retrieved context naturally (don't quote it verbatim)
  - Mention 2-3 of the recommended songs by name
  - End with a note about why this system's recommendations are transparent and explainable

Be warm, concise, and human."""


def generate_explanation(profile: Dict, recs: List, context: str, trace: List[Dict]) -> str:
    """Claude writes a grounded, human-readable explanation of the recommendations."""
    if not _HAS_ANTHROPIC or not os.environ.get("ANTHROPIC_API_KEY"):
        top = recs[0][0] if recs else {}
        explanation = (
            f"Based on your preference for {profile.get('genre', 'this')} music with a "
            f"{profile.get('mood', 'matching')} mood, we recommend starting with "
            f"{top.get('title', 'the top track')} by {top.get('artist', 'the artist')}. "
            "Each recommendation includes a score breakdown so you can see exactly why each song was chosen."
        )
        trace.append({"step": "generate_explanation", "mode": "fallback", "output": explanation})
        return explanation

    client = _client()
    rec_summary = "\n".join(
        f"  {i+1}. {r[0]['title']} by {r[0]['artist']} — {r[2]}"
        for i, r in enumerate(recs)
    )
    user_msg = (
        f"Listener preferences: {json.dumps(profile)}\n\n"
        f"Retrieved context:\n{context}\n\n"
        f"Top 5 songs with scoring reasons:\n{rec_summary}"
    )
    response = client.messages.create(
        model=_MODEL,
        max_tokens=300,
        system=_EXPLAIN_SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )
    explanation = response.content[0].text.strip()
    trace.append({"step": "generate_explanation", "mode": "claude", "output": explanation})
    return explanation


# ── Main agent entry point ───────────────────────────────────────────────────

def run_agent(query: str, songs_path: str = _SONGS_PATH) -> Dict:
    """Full agentic pipeline: natural language query → structured recommendations + explanation.

    Returns a dict with keys: profile, context, recommendations, critique, explanation,
    reasoning_trace, confidence.
    """
    trace: List[Dict] = []
    songs = load_songs(songs_path)

    # Guardrails: validate catalog
    ok, err = validate_songs(songs)
    if not ok:
        return {"error": err, "reasoning_trace": trace}

    # Step 1: Parse
    profile = parse_query(query, trace)

    # Guardrails: validate parsed profile
    ok, err = validate_user_prefs(profile)
    if not ok:
        logger.warning("Profile validation failed: %s", err)
        trace.append({"step": "guardrail", "warning": err})

    # Step 2: RAG
    context = retrieve_context(profile, trace)

    # Step 3: Score
    recs = score_and_rank(profile, songs, trace)

    # Step 4: Critique
    critique = self_critique(profile, recs, trace)

    # Step 5: Explain
    explanation = generate_explanation(profile, recs, context, trace)

    # Confidence score
    confidence = compute_confidence(recs)

    return {
        "profile": profile,
        "context": context,
        "recommendations": recs,
        "critique": critique,
        "explanation": explanation,
        "reasoning_trace": trace,
        "confidence": confidence,
    }
