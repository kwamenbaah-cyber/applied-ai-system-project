# VibeFinder 2.0 — RAG-Enhanced Agentic Music Recommender

## Base Project

**Module 3: Music Recommender Simulation (VibeFinder 1.0)**

The original project was a content-based music recommender that scored songs from a 20-track CSV catalog against a structured user profile (genre, mood, energy, acousticness, valence). It used a weighted math formula — no machine learning — to rank songs and explain every point in each score in plain language. It supported four ranking modes (balanced, genre-first, mood-first, energy-focused) and a diversity penalty to avoid recommending the same artist multiple times.

## What's New in VibeFinder 2.0

| Feature | What it adds |
|---|---|
| **RAG (Retrieval-Augmented Generation)** | A knowledge base of 20 genre and mood documents. Before generating an explanation, the system retrieves the most relevant documents and injects them into the prompt so Claude's output is grounded in real musical context — not just the song scores. |
| **Agentic Workflow** | A 5-step Claude pipeline: parse natural-language query → retrieve context → score songs → self-critique → generate explanation. Each step is logged to a reasoning trace. |
| **Guardrails** | Input validation (required fields, energy range 0–1), output confidence scoring (0–1 scale), query sanitization, and a catalog integrity check at startup. |
| **Evaluation Harness** | `tests/test_harness.py` — 8 predefined test cases with explicit pass/fail criteria and a printed summary table. Plus 24 unit tests across 3 modules. |

## Architecture

```
User Input (natural language or structured profile)
       │
       ▼
  Guardrails (validate, sanitize)
       │
       ├─► Agent Step 1: Parse Query → UserProfile (Claude)
       │
       ├─► Agent Step 2: RAG Retrieval ← knowledge_base.json
       │
       ├─► Agent Step 3: Score & Rank ← songs.csv
       │
       ├─► Agent Step 4: Self-Critique (Claude)
       │
       └─► Agent Step 5: Generate Explanation (Claude + retrieved context)
                │
                ▼
         Output: ranked songs + explanation + confidence score + trace
```

Full Mermaid source: `diagrams/architecture.mmd`

## Project Structure

```
.
├── data/
│   ├── songs.csv             # 20-song catalog (15 attributes each)
│   └── knowledge_base.json   # 20 genre/mood documents for RAG
├── src/
│   ├── recommender.py        # scoring, ranking, diversity penalty
│   ├── rag.py                # knowledge base retrieval
│   ├── agent.py              # 5-step Claude agentic pipeline
│   ├── guardrails.py         # validation + confidence scoring
│   └── main.py               # CLI runner (3 modes)
├── tests/
│   ├── test_recommender.py   # 7 unit tests (Module 3 ported)
│   ├── test_guardrails.py    # 10 unit tests (new)
│   ├── test_rag.py           # 6 unit tests (new)
│   └── test_harness.py       # 8-case evaluation harness
├── diagrams/
│   └── architecture.mmd      # Mermaid source diagram
├── .env.example
├── requirements.txt
├── model_card.md
└── ai_interactions.md
```

## Setup

```bash
# 1. Clone
git clone https://github.com/kwamenbaah-cyber/applied-ai-system-project.git
cd applied-ai-system-project

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Add your Anthropic API key for full agentic mode
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...
# Without the key, the system runs in fallback (rule-based) mode — all features work
```

## Running the System

```bash
# Full demo — all three modes
python3 -m src.main

# Unit tests
pytest tests/ -v

# Evaluation harness only
python3 -m tests.test_harness
```

## Sample Interactions

### Interaction 1 — Classic Mode (Happy Pop Fan)

```
python3 -m src.main
Loaded 20 songs.

====================================================================
  Happy Pop Fan  [mode: balanced]
====================================================================
╭─────┬──────────────────┬───────────────┬─────────┬──────────────────────────────────────────────────╮
│   # │ Title            │ Artist        │   Score │ Reasons                                          │
├─────┼──────────────────┼───────────────┼─────────┼──────────────────────────────────────────────────┤
│   1 │ Sunrise City     │ Neon Echo     │    4.47 │ genre match: pop (+2.0); mood match: happy       │
│     │                  │               │         │ (+1.0); energy proximity (+0.98); valence        │
│     │                  │               │         │ proximity (+0.49)                                │
│   2 │ Gym Hero         │ Max Pulse     │    3.33 │ genre match: pop (+2.0); energy proximity        │
│     │                  │               │         │ (+0.87); valence proximity (+0.46)               │
│   3 │ Rooftop Lights   │ Indigo Parade │    2.44 │ mood match: happy (+1.0); energy proximity       │
│     │                  │               │         │ (+0.96); valence proximity (+0.48)               │
╰─────┴──────────────────┴───────────────┴─────────┴──────────────────────────────────────────────────╯
```

### Interaction 2 — RAG-Enhanced Mode (Chill Lofi Listener)

```
--- Chill Lofi Listener ---

[Retrieved Context — 3 docs]
  [combo_lofi_chill] The lofi-chill combination is the most popular study music context...
  [genre_lofi] Lo-fi hip hop is defined by its intentionally imperfect audio: vinyl crackle...
  [mood_chill] Chill music combines low-to-moderate energy with a sense of calm and ease...

[Top 3 Recommendations]  confidence: 90%
╭─────┬────────────────────┬────────────────┬─────────┬──────────────────────────────────────────────╮
│   # │ Title              │ Artist         │   Score │ Reasons                                      │
├─────┼────────────────────┼────────────────┼─────────┼──────────────────────────────────────────────┤
│   1 │ Library Rain       │ Paper Lanterns │    4.96 │ genre match: lofi (+2.0); mood match: chill  │
│     │                    │                │         │ (+1.0); energy proximity (+0.97); valence    │
│     │                    │                │         │ proximity (+0.49); acoustic preference (+0.5)│
│   2 │ Midnight Coding    │ LoRoom         │    4.95 │ genre match: lofi (+2.0); mood match: chill  │
│     │                    │                │         │ (+1.0); energy proximity (+0.96); ...        │
│   3 │ Focus Flow         │ LoRoom         │    3.58 │ genre match: lofi (+2.0); energy proximity   │
│     │                    │                │         │ (+0.98); valence proximity (+0.49); ...      │
╰─────┴────────────────────┴────────────────┴─────────┴──────────────────────────────────────────────╯
```

### Interaction 3 — Agentic Mode (natural language query)

```
Query: "I want something chill and mellow to study to, preferably acoustic"

Parsed Profile:
  genre=lofi  mood=chill  energy=0.4  likes_acoustic=true  valence=0.6

Critique: Skipped (no API key) — LOOKS_GOOD
Confidence: 90%

Explanation:
  Based on your preference for lofi music with a chill mood, we recommend
  starting with Midnight Coding by LoRoom. Each recommendation includes a
  score breakdown so you can see exactly why each song was chosen.

Reasoning Trace (5 steps):
  [parse_query]           mode=fallback  output={genre: lofi, mood: chill, ...}
  [retrieve_context]      docs_found=3   preview=The lofi-chill combination...
  [score_and_rank]        top_5=[Midnight Coding, Library Rain, Focus Flow, ...]
  [self_critique]         mode=fallback  output=LOOKS_GOOD
  [generate_explanation]  mode=fallback  output=Based on your preference...
```

### Interaction 4 — Guardrail Rejection

```python
from src.guardrails import validate_user_prefs
ok, msg = validate_user_prefs({"genre": "pop", "mood": "happy", "energy": 1.5})
# ok = False
# msg = "'energy' must be a float between 0.0 and 1.0, got: 1.5"
```

## Testing Summary

### Unit Tests

```bash
pytest tests/ -v
# 24 passed in 0.04s
```

All 24 unit tests pass. Coverage includes:
- Score computation and ranking (7 tests)
- Guardrail validation and confidence scoring (10 tests)
- RAG retrieval and context formatting (6 tests)
- CSV loading and field type casting (1 test)

### Evaluation Harness

```
python3 -m tests.test_harness

========================================================================
  EVALUATION HARNESS RESULTS
========================================================================
ID      Result    Description                             Expected
------------------------------------------------------------------------
TC01    ✓ PASS    Pop/happy profile — top result should   top song is genre=pop
TC02    ✓ PASS    Lofi/chill profile — top result shoul   top song is lofi or chill
TC03    ✓ PASS    EDM/intense — top score should be abo   top score > 3.0
TC04    ✓ PASS    Scores are returned in descending ord   scores descending
TC05    ✓ PASS    Explanation strings are non-empty for   all explanations non-empty
TC06    ✓ PASS    Confidence score is between 0 and 1     confidence in [0, 1]
TC07    ✓ PASS    Guardrail rejects energy > 1.0          validation fails for energy=1.5
TC08    ✓ PASS    RAG retrieves at least 1 doc for lofi   RAG returns ≥1 doc
========================================================================
  8/8 tests passed
  All checks passed.
========================================================================
```

**Confidence:** The system is reliable for its intended scope. The main fragility is the catalog size — genres with only one song produce a large score gap between rank 1 and rank 2 that looks like a strong recommendation but is really just the absence of competition.

## Design Decisions

**Why extend the Music Recommender?** It already had the data pipeline, scoring logic, and model card in place, which made it the cleanest base for adding RAG without rebuilding from scratch.

**Why not use vector embeddings for RAG?** The catalog is small enough that keyword tag-matching retrieves the right documents reliably. Adding embeddings would introduce setup complexity (API calls or a local model) without meaningfully improving retrieval quality at this scale.

**Why does the agent fall back gracefully?** The whole system is educational. If a grader doesn't have an Anthropic API key, all three modes still run and produce useful output — only the Claude-generated prose is replaced with deterministic text.

**Scoring mode tradeoff:** The balanced mode (genre 2x, mood 1x, energy 1x) was chosen as the default because it best mirrors the intuition that "I want pop" is a stronger signal than "I want upbeat energy." The genre-first mode shows how easily over-weighting one dimension produces a worse list.

## Reflection

See `model_card.md` for the full reflection on AI collaboration, limitations, and responsible design.
