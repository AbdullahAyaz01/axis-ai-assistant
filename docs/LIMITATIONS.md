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

- **GUI reply now streams live instead of popping in after the entire wait.** The
  actual latency bottleneck turned out to be Gemini's own per-call response time
  (observed ~10-20s/call), not the SQLite layer -- app data (contacts, meetings,
  RAG embeddings) was already as fast as it can be, and policy-chunk embeddings
  were already computed once at ingest time, never recomputed per search (see
  `app/agent/rag.py`). Caching the database couldn't have addressed this. Added
  `llm_router.call_llm_stream()` (a generator twin of `call_llm()`, used only by
  the GUI's live chat turn via `Orchestrator.handle_turn_stream()`) so the
  model's final text reply renders word-by-word as Gemini produces it, matching
  Claude/ChatGPT's UX -- verified live: streamed chunks joined together exactly
  match the final saved reply. Total wall-clock time is unchanged (this is a
  perceived-responsiveness fix, not a real speedup); `app/cli.py` and the
  eval/research scripts still use the original, unchanged `call_llm`/
  `handle_turn` -- streaming only matters where a human is watching the reply
  arrive in real time.
  **Known trade-off (mitigated twice):** nothing streams during the tool-calling
  steps that happen BEFORE a turn's final reply (a function call isn't
  user-facing text), so a multi-action request still spends several seconds with
  no real content yet. First caught live when the bubble sat completely blank
  with zero feedback during that window (`st.write_stream` only shows anything
  once chunks arrive) -- fixed with a manually-driven `st.empty()` placeholder in
  `app/gui.py`'s `_run_turn_streaming` showing a generic "Thinking…" cue. Then
  improved further: `handle_turn_stream` now also yields a `StatusUpdate` (a
  small dataclass, distinguishable from real text chunks by type) right before
  each tool dispatch, carrying a short human-readable description from
  `_describe_tool_call` (e.g. "Looking up Ahmed Khan…", "Checking your
  calendar…") -- the same "Searching..."-style live progress Claude/ChatGPT show
  during tool use, instead of a static "Thinking..." the whole time. Purely
  cosmetic (verified live: exactly one status update is emitted per tool call,
  matching `metrics.tool_calls`) -- it never affects dispatch order or behavior,
  only what's displayed while waiting.
  **Known residual risk (shared with the pre-existing non-streaming path, not new
  here):** a transient Gemini 503 ("high demand") is retried with backoff
  (verified live -- hit one during development and confirmed the retry recovers),
  matching `_generate_with_retry`'s existing behavior; if all retries are
  exhausted, the raw `ServerError` is still re-raised uncaught, same as
  `call_llm()` already does today -- neither path wraps that specific exhausted-
  retry case into a clean, GUI-catchable exception type. Not fixed here since it
  equally pre-exists in the already-shipped non-streaming path; flagged as a
  follow-up if time allows.
- **Clicking the chat input's "stop" button left a blank, unexplained assistant
  bubble.** Streamlit's own stop mechanism interrupts the running script via
  `StopException` (a `BaseException`, deliberately not catchable by ordinary
  `except Exception` code) at the next rendering call -- which, combined with
  `get_session()` rolling back the whole in-progress transaction on any
  exception, meant stopping mid-generation silently erased the user's own
  message too, with zero visible indication anything had even happened. Fixed
  in `app/gui.py`'s `_run_turn_streaming`: explicitly catches `StopException`
  (importing it defensively -- Streamlit's internal path, not a guaranteed
  public API -- so a future version that moves it just reverts to the old
  behavior instead of crashing), shows "⏹ Stopped." plus whatever partial reply
  had streamed in so far as the last thing rendered before the exception
  unwinds, re-saves both the user's message and that partial reply in a fresh
  transaction, and always re-raises afterward so the stop button still
  actually halts execution (never swallowed).
- **A dropped internet connection mid-request crashed the GUI with a raw
  traceback instead of a clean error.** Observed live: losing wifi/DNS while
  a reply was generating surfaced an unhandled `httpx2.ConnectError:
  [Errno 11001] getaddrinfo failed` directly in the Streamlit page, because
  neither `_generate_with_retry` nor `call_llm_stream` had ever been built to
  expect a connection-level failure -- only Gemini's own error *responses*
  (quota, rate limit, 503) were handled; a failure to reach Gemini's servers
  at all was a different, unhandled case. `google-genai` depends on `httpx`
  and optionally falls back to a vendored fork, `httpx2` (confirmed both
  installed here; `google/genai/errors.py` itself imports `httpx2` as a
  fallback) -- both expose a shared `RequestError` base class covering the
  whole family of connection failures (`ConnectError`, `ReadTimeout`,
  `WriteTimeout`, `PoolTimeout`, ...). Added `llm_router.NetworkError` and a
  `_network_error_types()` helper (imports `httpx`/`httpx2` defensively,
  returns whichever `RequestError` base class(es) are actually installed) and
  wired it into both `_generate_with_retry` and `call_llm_stream`'s worker --
  a connection failure is now retried with backoff the same as a transient
  503 (network blips often self-heal), and only converted into a short,
  human-readable `NetworkError` ("Couldn't reach Gemini's servers -- check
  your internet connection and try again.") once retries are exhausted.
  `app/gui.py` and `app/cli.py` both now catch `NetworkError` alongside
  `QuotaExceededError`/`LLMTimeoutError`, re-saving the user's message the
  same way the other two failure types already did. Verified by mocking
  `generate_content`/`generate_content_stream` to raise `httpx.ConnectError`
  directly (no real network outage needed to reproduce this reliably) and
  confirming a clean `NetworkError` is raised on both the streaming and
  non-streaming paths, plus a full `pytest`/`AppTest` re-run (14 passed, no
  render exception).
- **A business-card upload that failed extraction silently made the assistant
  act on the wrong, unrelated prior contact instead.** Observed live: after a
  prior exchange about contact "Ahmed Khan," uploading a NEW business card
  (Sara Noor) along with "Save this contact and draft a follow-up" made the
  assistant ask clarifying questions about Ahmed Khan's email again, as if
  the image had never been attached. Root cause: `app/agent/vision.py`'s
  `extract_business_card` called Gemini's vision endpoint directly
  (`client.models.generate_content`) instead of through the shared
  `_generate_with_retry` every other Gemini call in this app goes through --
  so a transient 503 ("high demand", reproduced live while debugging this)
  propagated as a raw, un-retried exception straight out of extraction.
  `app/gui.py` caught it as a generic exception and set an error banner, but
  critically the "system note" containing the extracted fields was never
  saved to conversation history (the code only adds it on success) -- and
  the typed text ("Save this contact...") was still sent to the model
  regardless, now with absolutely no mention of any image anywhere in
  context, so the model fell back to the only contact actually in front of
  it: the one from the earlier, unrelated thread. Fixed in two parts: (1)
  `extract_business_card` now goes through `_generate_with_retry`, so a
  transient 503/429/network blip during extraction gets the same
  backoff-retry and clean-exception treatment (`QuotaExceededError` /
  `NetworkError` / `LLMTimeoutError`) as the text chat path, instead of
  surfacing raw; (2) `app/gui.py` no longer sends the typed text to the
  model at all if extraction still fails after retries -- the text is saved
  (nothing is lost) but withheld from the AI call, since sending it with
  zero image context risks exactly this wrong-contact confusion; the error
  banner tells the user to simply re-attach and resend. Verified live: with
  the fix, re-running the exact failing scenario (crafted DB history mimicking
  the real conversation + the same business-card image) now correctly
  extracts Sara Noor, saves her as a contact, and drafts her follow-up email
  -- `tool_calls == ['search_or_create_contact', 'draft_email']`, no mention
  of Ahmed Khan.
- **Cost-estimate pricing table had flash and flash-lite's prices effectively
  swapped/stale.** `app/agent/metrics.py`'s `PRICING_PER_1M` (used only for the
  informational `est_cost` figure shown in the GUI/CLI and recorded by eval/research
  runs -- this assessment runs on the real Gemini *free tier*, so no money actually
  changes hands) had `gemini-3.5-flash` priced at $0.30/$2.50 per 1M tokens and
  `gemini-3.5-flash-lite` at $0.10/$0.40. Re-checked live against
  https://ai.google.dev/gemini-api/docs/pricing on 2026-12-26: the real numbers are
  the reverse relationship -- `flash` is $0.75/$3.75 (rising to $1.50/$7.50 on
  2027-01-01), `flash-lite` is $0.30/$2.50. Fixed in `app/agent/metrics.py`. Token
  *counts* were never wrong (they come straight from Gemini's own `usage_metadata`
  on every response); only the per-token price constants were stale/swapped, so
  this only affected the dollar-amount estimate, not call counts or latency.
  **Not retroactively fixed:** `eval/evaluation_results.csv` and
  `research/experiment_results.csv` from earlier runs still show `est_cost` computed
  under the old table (understated for flash, overstated for flash-lite) -- re-run
  `eval/run_eval.py` / `research/experiment.py` if an up-to-date cost column matters
  for submission; not done here since it would spend real daily quota purely to
  refresh a derived display figure, not retest behavior.
- **Tool-loop iteration cap exhausted before the model's final summary (live, real
  Gemini call).** A genuine multi-action request ("set up a call with Ahmed next
  Thursday... draft a follow-up... remind me 20 minutes before") needed 6 tool-call
  round-trips on its own (two contact lookups, `check_availability`,
  `propose_meeting`, `draft_email`, `create_reminder`) -- with the old
  `MAX_TOOL_LOOP_ITERATIONS = 6` cap, that left no iteration free for the model's
  final plain-text confirmation, so the loop's safety-net fallback fired
  ("I wasn't able to finish..."). Confirmed via direct DB inspection that every
  staged side effect (the `PendingAction`, the `Draft`, the `Reminder`) had actually
  completed correctly -- only the wrap-up sentence was lost. Fixed two ways in
  `app/agent/orchestrator.py`: raised the cap to 10 for headroom, and the
  cap-exhausted fallback now checks for an awaiting-approval `PendingAction` and
  shows the user exactly what's staged and ready to confirm, instead of a generic
  dead-end message, in case a sufficiently complex request still exhausts it.
- **Typo'd name silently created a duplicate contact.** In the same live run, the
  user typed "Ahmad Khan" (a one-letter typo) for the existing contact "Ahmed Khan";
  `search_or_create_contact`'s exact/substring matching found no match for either
  string in the other and silently created a second, separate `Contact` row instead
  of recognizing the same person -- confirmed by querying the `Contact` table
  directly after the run. Fixed in `app/tools/contacts.py` with a `difflib`-based
  fuzzy-match fallback (similarity >= 0.82) tried before giving up and creating a
  new contact; still returns `ambiguous` rather than guessing if more than one
  existing contact is a close match. Re-verified live: searching "Ahmad Khan" now
  resolves directly to the existing "Ahmed Khan" contact.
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
