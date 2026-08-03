# Model Card: VibeFinder 2.0

## Model Name

**VibeFinder 2.0** — RAG-Enhanced Agentic Music Recommender  
Built as an extension of the Module 3 VibeFinder 1.0 for the AI110 Applied AI System final project.

---

## Goal / Task

Given a listener's preferences — stated as a structured profile or a natural-language query — recommend the five most relevant songs from a 20-track catalog, explain why each was chosen, and provide a confidence score for how well the catalog matched the request.

---

## What's Different from Version 1.0

VibeFinder 1.0 took a hand-typed profile dictionary and returned a scored list. Version 2.0 adds:

- **RAG**: a 20-document knowledge base of genre and mood descriptions. Relevant documents are retrieved before explanation generation and injected into the Claude prompt so the output is grounded in musical context rather than just score arithmetic.
- **Agentic pipeline**: a 5-step workflow (parse → retrieve → score → critique → explain) that converts natural-language queries into structured profiles, checks its own output, and logs every step.
- **Guardrails**: input validation that catches missing fields and out-of-range values before they reach the scoring logic, plus a confidence score that tells the listener how confident the system is in its recommendations.
- **Evaluation harness**: 8 predefined test cases that run automatically and report pass/fail.

---

## Data Used

**Songs catalog:** 20 songs in `data/songs.csv`. Each song has 15 attributes: title, artist, genre, mood, energy (0–1), tempo_bpm, valence (0–1), danceability (0–1), acousticness (0–1), popularity (0–100), release_decade, instrumentalness, speechiness, loudness_norm. The catalog covers 15 genres and 6 moods. It was synthetically constructed for this course — no real streaming platform data was used.

**Knowledge base:** 20 documents in `data/knowledge_base.json`. Each document describes a genre, mood, or genre+mood combination in plain English with listening-context notes. Written by hand and informed by common music psychology literature.

---

## Algorithm Summary

**Scoring (unchanged from v1.0):**  
For each song, the system awards points based on how well the song matches the user's preferences. Genre match is worth 2 points. Mood match is worth 1 point. Energy proximity is `1 − |song_energy − target_energy|`, scaled by a mode-specific weight. Valence proximity works the same way. If the listener prefers acoustic music and the song is highly acoustic (>0.6), an additional bonus is added. A diversity penalty (0.4 points per repeat artist) prevents the same artist from filling the top results.

**RAG retrieval:**  
Tags on each knowledge-base document are matched against the user's genre and mood. Documents are ranked by overlap count. The top 3 documents are concatenated into a context string and passed to Claude as additional background for the explanation step.

**Agentic workflow:**  
Claude (claude-haiku-4-5) handles three steps: parsing a natural-language query into a profile dict, critiquing the top results for coherence, and writing a final explanation grounded in the retrieved context. If no API key is set, all three steps fall back to deterministic rule-based responses so the system still runs end-to-end.

**Confidence scoring:**  
`confidence = top_score / 5.5` where 5.5 is the theoretical maximum score in balanced mode (genre 2 + mood 1 + energy 1 + valence 0.5 + acoustic 0.5). Clamped to [0, 1].

---

## Limitations and Bias

**Exact-match genre labels.** "Pop" and "indie pop" are treated as completely different genres. A listener who wants pop will never receive a genre-match bonus for an indie pop track, even though those genres overlap heavily. This creates hard boundaries that do not reflect how listeners actually experience genre.

**Small catalog.** With 20 songs and 15+ genres, most genres have one or two entries. Users in underrepresented genres (hip-hop, metal, country, classical, latin) almost always see off-genre songs in positions 2–5. The system never suggests adjacent genres, so it reinforces narrow taste rather than expanding it.

**Genre-score dominance.** A genre match is worth 2.0 points — twice the mood match and twice the maximum energy bonus. In balanced mode, a poor-mood pop song will always rank above a perfect-mood non-pop song for a pop listener. This was a deliberate design choice for explainability but creates a structural bias toward whichever genre has the most catalog entries.

**No feedback loop.** The system cannot learn. Skipped recommendations have no effect on future scores. Real systems adjust continuously.

**RAG knowledge base is static and hand-written.** The 20 documents represent one person's characterization of each genre. Different musical backgrounds would produce different context, and the system has no way to update these descriptions based on user behavior or cultural change.

**Fallback mode loses nuance.** Without an API key, query parsing defaults to a fixed lofi/chill profile regardless of what the user typed. This is a meaningful degradation for the agentic feature.

---

## Could This Be Misused?

The primary misuse risk is presenting the system's recommendations as objective or authoritative. The score numbers look precise, but they are based on a 20-song catalog and a scoring formula designed for a classroom project. Anyone who deployed this as a real recommendation product without disclosing its limitations would be misleading users.

The Claude integration is low-risk — it only generates explanatory text and is constrained by a narrow system prompt. The system does not store user data, does not connect to external services beyond the Anthropic API, and cannot take actions on the user's behalf.

**Mitigation already in place:** The confidence score is shown alongside every recommendation. The model card is included in the repo. The README explicitly states this is an educational simulation.

---

## Evaluation Results

**Unit tests:** 24/24 pass (pytest). Tests cover scoring logic, guardrail validation, RAG retrieval, and data loading.

**Evaluation harness:** 8/8 predefined test cases pass. Cases cover: top-result genre correctness (TC01, TC02), minimum score thresholds (TC03), score ordering (TC04), explanation completeness (TC05), confidence range (TC06), guardrail rejection (TC07), and RAG retrieval (TC08).

**Surprising test result:** TC03 (EDM/intense top score > 3.0) was the case I was least sure about. Bass Drop Kingdom scored 4.49 because it was the only EDM track in the catalog — a near-perfect match. The score is high not because the catalog is rich but because there is no competition. This reinforces the catalog-thinness limitation described above.

**What failed during development:** An early version of the diversity penalty was applied before sorting instead of after, which caused the wrong songs to be penalized. The unit test for score ordering (TC04 / `test_recommend_songs_scores_descending`) caught this immediately.

---

## AI Collaboration: Helpful and Flawed Suggestions

**Helpful suggestion:** When designing the agentic pipeline, I asked Claude to suggest how to structure a multi-step workflow where each step's output feeds the next. It proposed using a `trace` list passed by reference through each step function — a pattern I hadn't considered. This became the `reasoning_trace` in `agent.py` and made debugging and logging significantly easier without adding a dedicated logging class.

**Flawed suggestion:** Claude initially suggested using cosine similarity with TF-IDF vectors for the RAG retrieval step. This would have required either a local sentence-transformer model or additional API calls just to retrieve from a 20-document knowledge base. The added complexity was not justified. I replaced it with simple tag-overlap counting, which retrieves the right documents reliably at this scale and requires zero additional dependencies. The lesson: Claude defaults to production-grade solutions even when the problem is small enough that a simpler approach works better.

---

## Ideas for Improvement

1. **Soft genre matching.** Replace the binary genre bonus with a similarity matrix (e.g., "indie pop" scores 1.5 for a pop listener, "R&B" scores 0.5 for a pop listener). This would eliminate the hard genre-boundary bias and produce more useful cross-genre suggestions.

2. **Larger, balanced catalog.** 200+ songs with proportional genre coverage would let the energy and valence proximity scoring actually differentiate within genres rather than defaulting to cross-genre picks. At 20 songs, most users see at least 2 off-genre songs in their top 5.

3. **Adaptive weights from implicit feedback.** Track which recommended songs the listener skips or plays again, and use that signal to slowly adjust the scoring weights. Even a simple "if skipped 3 times, halve that feature's weight" rule would make the system learn.

4. **Streaming RAG with embeddings.** Replace tag-matching with semantic similarity using sentence embeddings. This would allow the retrieval to find relevant context even for queries that use different vocabulary than the knowledge-base tags (e.g., "music to help me focus" retrieves the `mood_focused` document even though the word "focused" doesn't appear in the query).

5. **Structured agent output with tool use.** Instead of parsing Claude's text output with JSON.loads, use Claude's tool-use feature to enforce a schema at the API level. This would eliminate the JSON parsing fragility in `parse_query` and make the agent more robust to model output variation.
