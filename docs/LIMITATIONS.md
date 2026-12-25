# Known limitations and unresolved issues

## Model / infrastructure

- **Free-tier daily quota.** Google AI Studio's free tier caps `gemini-3.5-flash` at
  20 requests/day; this was hit mid-session during manual testing. `gemini-3.5-flash-lite`
  has a separate, larger quota pool and was used to run the bulk research experiment
  and evaluation suite. `app/agent/llm_router.py` raises a dedicated
  `QuotaExceededError` (distinct from a simulated `ToolFailure`) when this happens,
  and both `research/experiment.py` and `eval/run_eval.py` stop cleanly and record
  remaining cases as `not_run` rather than crashing or fabricating results. A
  production deployment would need a paid-tier key or a provider with a non-trivial
  rate limit.
- **The daily quota is per Google Cloud project, not per API key.** A second key was
  generated mid-session expecting a fresh quota; it hit the identical
  `gemini-3.5-flash` 20/day limit within a handful of calls. Both keys belong to the
  same underlying project, which is what the quota is actually tracked against --
  issuing a new key alone does not reset it. A genuinely separate quota pool would
  need a different Google account/project.
- **Gemini server-side slowness, observed and now bounded.** One manual call took
  ~215 seconds to return (not a quota error -- it eventually succeeded), which
  previously left the GUI showing "Thinking..." with no feedback and no way to
  know if it was stuck or just slow. `app/agent/llm_router.py` now runs every
  Gemini call (chat/tool-calling and vision/business-card) on a worker thread with
  a hard `GEMINI_CALL_TIMEOUT_SECONDS` (default 100s) via `run_with_timeout()`,
  raising a dedicated `LLMTimeoutError` if exceeded instead of hanging
  indefinitely. Trade-off: a legitimately slow-but-would-have-succeeded call
  (like the 215s one) is now cut off and reported as a timeout rather than
  waited out -- deliberately chosen so a live demo never sits frozen for
  minutes with zero feedback. Python cannot forcibly kill the worker thread, so
  an abandoned call may keep running in the background after we give up on it;
  this never affects correctness, it just wastes a bit of quota on a result
  nobody uses.
- **`flash` vs `flash-lite` reliability trade-off.** In manual testing, `flash-lite`
  was 5-10x faster per call but was observed, on one run, to skip the meeting
  approval-gate question and then exhaust the tool-loop iteration budget on a
  follow-up "yes" with no concrete pending proposal to confirm. `flash` (with
  `thinking_budget=0`) was reliable across the same scenarios at much higher latency.
  `flash` is the shipped default; `flash-lite` is documented as a measured,
  faster-but-less-reliable alternative (see `docs/research_report.md`).
- **Model/embedding names drift quickly.** `gemini-2.5-flash` and
  `text-embedding-004` -- both reasonable choices going in -- were already
  deprecated/unavailable for this key at implementation time. The actual available
  models were discovered live via `client.models.list()`. Re-verify current model
  names before reusing this code later.

## Fixed and re-verified during this session

- **Duplicate meeting on re-approval (found in eval case T08).** When asked to
  change an already-booked meeting's time, `gemini-3.5-flash-lite` omitted the
  existing `meeting_id` on its second `propose_meeting` call, creating a second,
  duplicate `Meeting` row instead of updating the first (confirmed by querying the
  DB directly after the run). The tool description and system prompt in
  `app/agent/orchestrator.py` were strengthened to explicitly require carrying
  `meeting_id` forward when modifying a previously booked meeting. **Re-verified**
  with a fresh live run of the same book-then-move-the-time scenario: exactly one
  `Meeting` row existed afterward, correctly updated to the new time (not a second,
  duplicate row).

## Feature-level

- **Business-card extraction (Feature 4)** is available both ways: `/upload-card
  <path>` in the CLI, and a drag-and-drop attach directly in the GUI's chat box
  (`app/gui.py`, `st.chat_input(accept_file=True)`). Either path extracts the image
  and injects the result into conversation history as a system-authored note so the
  next natural-language turn can act on it.
- **Duplicate-request prevention beyond the failure/retry path (Feature 7)** is
  best-effort, not structurally guaranteed. The approval+idempotency-ledger
  mechanism *guarantees* no duplicate from a retried confirmation after a failure.
  But if a user asks for the *same new meeting* twice in unrelated turns, the
  assistant is only prompted (via `check_availability`'s conflict list) to notice
  the existing meeting and ask instead of silently rebooking -- it is not blocked at
  the data layer. See eval case T19 for the measured, honest outcome.
- **Rule-based router (`app/agent/rule_router.py`)** is a comparison baseline only,
  not wired into the live orchestrator. It is brittle to phrasing variation (e.g.
  "check if I'm free" vs "am I free") and has no planning/disambiguation ability --
  this is intentional, to produce a real measured contrast with the LLM router
  rather than a second production path.
- **RAG retrieval quality depends on the embedding provider.** The offline hashing-
  trick fallback embedding (used only when no `GEMINI_API_KEY` is set) is
  low-quality and exists purely so ingestion/retrieval code paths remain exercisable
  without a key; it is not the evaluated retrieval approach.
- **No conversation summarization.** Conversation history sent to the model is a
  bounded recent window (last `HISTORY_WINDOW` messages), not an unbounded replay,
  per the brief's requirement -- but there's no long-term summarization of anything
  older than that window. For a long-running single session this means detail from
  far earlier in the conversation (outside structured state like Preferences/
  PendingAction) can fall out of context. Acceptable for this assessment's scope;
  flagged as a next step.
- **Single process, single SQLite file.** No concurrent-write handling beyond
  SQLAlchemy's defaults -- fine for a CLI demo, not a concurrency-tested production
  design.

## On the brief's "do not hardcode example conversations" rule

A few `eval/cases.py` utterances are close in style to the brief's own illustrative
examples (e.g. T01's "schedule a meeting... draft a follow-up... remind me" and
T04's preference wording) -- this is intentional, not an oversight: the brief's own
"Example test coverage" section explicitly lists these themes (multi-action
requests, conflicting preferences, etc.) as what to cover, and no code anywhere in
this repo special-cases any specific input string to produce a canned response --
every case is processed by the same general-purpose `Orchestrator` with no string
matching on the request text (verifiable by reading `app/agent/orchestrator.py`
end to end). For the live demo and technical review, different names/phrasing are
used from what's in `eval/cases.py` specifically to make that generalization
obvious rather than merely assert it (see `docs/SUBMISSION_CHECKLIST.md`'s demo
script).

## Explicitly out of scope (per the brief)

- No real email/calendar integration -- `draft_email` only persists a `Draft` row,
  and there is no "send" tool anywhere in the system.
- No production deployment, paid hosting, or real credentials.
