# AI Interactions Log

This file documents the agentic workflow traces, prompt patterns, and multi-model comparisons for VibeFinder 2.0.

---

## Agentic Workflow: Reasoning Traces

Each run of `run_agent()` produces a 5-step reasoning trace. The traces below were captured during development to verify each step worked correctly.

### Trace 1 — "I want something chill and mellow to study to, preferably acoustic"

```json
[
  {
    "step": "parse_query",
    "mode": "fallback",
    "output": {
      "genre": "lofi",
      "mood": "chill",
      "energy": 0.4,
      "likes_acoustic": true,
      "valence": 0.6
    }
  },
  {
    "step": "retrieve_context",
    "docs_found": 3,
    "preview": "[combo_lofi_chill] The lofi-chill combination is the most popular study music context. Listeners want a sonic environment that is warm and undemanding..."
  },
  {
    "step": "score_and_rank",
    "top_5": ["Midnight Coding", "Library Rain", "Focus Flow", "Spacewalk Thoughts", "Raindrop Sonata"],
    "top_scores": [4.96, 4.95, 3.595, 2.855, 2.78]
  },
  {
    "step": "self_critique",
    "mode": "fallback",
    "output": "Skipped (no API key) — LOOKS_GOOD"
  },
  {
    "step": "generate_explanation",
    "mode": "fallback",
    "output": "Based on your preference for lofi music with a chill mood, we recommend starting with Midnight Coding by LoRoom."
  }
]
```

**Observation:** The lofi/chill RAG documents retrieved correctly. The tight score gap between Midnight Coding (4.96) and Library Rain (4.95) reflects how closely two similar lofi tracks compete when the catalog is small.

---

### Trace 2 — "High energy workout music, nothing acoustic"

```json
[
  {
    "step": "parse_query",
    "mode": "fallback",
    "output": {
      "genre": "EDM",
      "mood": "intense",
      "energy": 0.95,
      "likes_acoustic": false,
      "valence": 0.65
    }
  },
  {
    "step": "retrieve_context",
    "docs_found": 2,
    "preview": "[combo_edm_intense] High-energy EDM for intense listening contexts (workouts, gaming, high-focus sprints) works best when BPM stays above 130..."
  },
  {
    "step": "score_and_rank",
    "top_5": ["Bass Drop Kingdom", "Gym Hero", "Storm Runner", "Street Cipher", "Thunder Descent"],
    "top_scores": [4.49, 2.42, 2.38, 2.33, 2.30]
  },
  {
    "step": "self_critique",
    "mode": "fallback",
    "output": "Skipped (no API key) — LOOKS_GOOD"
  },
  {
    "step": "generate_explanation",
    "mode": "fallback",
    "output": "Based on your preference for EDM music with an intense mood, we recommend starting with Bass Drop Kingdom by Subzero."
  }
]
```

**Observation:** The 2.07-point score gap between rank 1 and rank 2 reveals catalog thinness — Bass Drop Kingdom dominates because it is the only EDM track. Positions 2–5 are off-genre (pop, rock, hip-hop, metal) that share the intense mood. The critique step with Claude would ideally flag this.

---

## Agentic Workflow: Multi-Step Planning

When designing the 5-step pipeline, I used the following prompt to get initial architecture suggestions:

**Prompt used:**
```
I'm building a music recommender that takes a natural language query
and returns ranked song recommendations. I want to add an agentic
layer on top of an existing scoring function. What are the minimal
steps an agent should take between receiving the query and returning
recommendations? Focus on steps that add real value, not steps that
just add complexity.
```

**Claude's response (summary):** It suggested: parse query → retrieve context → score → validate/critique → explain. The key insight was the self-critique step — Claude pointed out that without a verification step, the agent has no way to detect when the scoring function produces a coherent-looking but semantically wrong result (e.g., recommending metal to someone who wanted jazz because both had high energy).

**Manual correction made:** Claude initially suggested the critique step should rerank songs based on the critique output. I rejected this — it would create a circular dependency between the scoring and critique steps and make the pipeline harder to debug. The critique is now advisory only: it flags issues in the trace but does not alter the scored results.

---

## Prompt Comparison: RAG Retrieval Strategy

I tested two retrieval approaches:

### Approach A: TF-IDF / Cosine Similarity (Claude's initial suggestion)

**Prompt:**
```
How should I retrieve the most relevant documents from a small JSON
knowledge base given a user's genre and mood preferences?
```

**Claude's suggestion:** Use TF-IDF vectorization on document content and compute cosine similarity against a query string built from the genre and mood labels.

**Why I rejected it:** For a 20-document knowledge base where documents are already tagged with explicit genre/mood labels, TF-IDF adds a `scikit-learn` dependency and ~10 lines of vectorization code to solve a problem that tag-matching solves in 5 lines with zero dependencies. The output quality is identical — both approaches would return the same top documents for any genre/mood pair in the catalog.

### Approach B: Tag-overlap counting (what I implemented)

```python
targets = {genre.lower(), mood.lower()}
overlap = len(tags & targets)
```

**Result:** Correct retrieval for all 15 genre + 6 mood combinations tested. Zero additional dependencies. Easier to debug and explain to a non-programmer.

**Lesson:** Claude's default is to suggest the production-grade solution even when the problem is small. Evaluating whether that complexity is justified is the engineer's job.

---

## Test Harness: Design Notes

The 8 test cases in `tests/test_harness.py` were chosen to cover different failure modes:

| Case | What failure it catches |
|---|---|
| TC01, TC02 | Scoring function broken (top song is wrong genre) |
| TC03 | Score magnitude regression (scores collapsed toward zero) |
| TC04 | Sort order bug (scores not descending) |
| TC05 | Explanation generation failure (empty string returned) |
| TC06 | Confidence calculation out of range |
| TC07 | Guardrail bypass (invalid input reaches scoring) |
| TC08 | RAG module broken (no documents returned) |

TC07 was the most valuable during development — it caught a version of `validate_user_prefs` that returned `(True, "")` for any input because the energy range check had a logic error (`if not isinstance(energy, float)` missed integers, which Python accepts as valid floats in arithmetic).
