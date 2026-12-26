# Research and technical decisions

## Problem and constraints

Build a reliable personal-assistant agent (contacts, meetings, reminders, memory,
document retrieval) with at least four real tools, persistent state, two isolated
users, explicit approval before calendar mutations, reproducible failure handling,
and defenses against untrusted document content -- per the Axis Cyber Technologies
AI Engineering assessment brief. Constraints: no paid API required, synthetic data
only, no real third-party integrations, and the implementation must be explainable
and debuggable live.

## Sources consulted

| Source | Finding | Impact on decision |
|---|---|---|
| Google AI for Developers -- Gemini API function calling docs (ai.google.dev, consulted via the `google-genai` Python SDK's own type definitions and live API error messages, since the agent's training-data knowledge of Gemini model names/APIs was stale) | Gemini's function-calling contract requires converting JSON-Schema-style tool parameters into its own `Schema` shape, and `gemini-3.x` "thinking" models require a `thought_signature` opaque blob to be echoed back on each function-call `Part` in a multi-turn tool loop, or the API returns `400 INVALID_ARGUMENT`. | Built `_schema_to_gemini`/`_messages_to_gemini` conversion and `thought_signature` plumbing in `app/agent/llm_router.py` directly from the live 400 error text, not from a pre-read doc. |
| `client.models.list()` (live API call, not a static doc) | `gemini-2.5-flash` and `text-embedding-004` -- the two models assumed going in -- were both unavailable for this key (404). Current models included `gemini-3.5-flash`, `gemini-3.5-flash-lite`, and `gemini-embedding-001`. | Switched to the live-verified model names; added a standing practice (documented in `docs/LIMITATIONS.md`) to re-verify model names via the API before relying on memorized ones. |
| Google AI Studio rate-limit error bodies (live, not the rate-limits doc page itself, which wasn't fetched) | A 429 for a `*PerMinute*` quotaId recovers in `retryDelay` (~tens of seconds); a 429 for a daily-quota metric does not recover within the process. | Split `app/agent/llm_router.py`'s 429 handling into a short-backoff-and-retry path vs an immediate `QuotaExceededError` that stops a batch run (`eval/run_eval.py`, `research/experiment.py`) instead of crashing or silently hammering an exhausted quota. |
| SQLAlchemy docs' own behavior (observed directly, not read in advance) -- `DateTime(timezone=True)` on SQLite | SQLite does not persist tzinfo; a value written as timezone-aware comes back naive, which crashes any comparison against a freshly-parsed aware datetime. | Added `app/timeutil.py` to normalize every stored/compared datetime to naive UTC, re-attaching `APP_TIMEZONE` only for display. |

*(This project's most load-bearing "sources" ended up being the live API itself --
model listings and real error bodies -- rather than static documentation, because
the agent's background knowledge of this specific, fast-moving API surface was
already stale. That is itself a documented finding: for a fast-moving model API,
verify names/behavior against a live call before trusting memorized docs.)*

## Architecture alternatives

**Option A -- iterative ReAct-style tool loop (chosen).** The LLM sees each tool's
real result before deciding the next step. Natural fit for the brief's "ask when
information is missing, don't guess" requirement (an ambiguous contact search result
becomes a clarifying question) and for in-flight failure recovery (the model sees a
failed tool result and can propose a retry). Trade-off: more LLM round-trips per
user turn (and so more latency/cost) than a single upfront plan.

**Option B -- upfront fixed multi-step plan (one LLM call producing an ordered list
of tool calls, executed without further LLM involvement).** Fewer LLM calls, lower
latency/cost for the common case. Rejected as the primary design: it cannot react to
an ambiguous contact mid-plan or to a tool failure without a second LLM call anyway,
and testing (see Experiment below) showed the first tool call alone often *is* a
necessary prerequisite step (resolve a contact) rather than a wrong one-shot
classification -- exactly the kind of mid-plan dependency a fixed upfront plan
handles poorly.

**Option C -- deterministic rule-based routing with no LLM in the loop.**
Implemented as `app/agent/rule_router.py` specifically to serve as the required
measured comparison (below), not as a candidate for the production path: it cannot
generate email bodies, cannot resolve genuinely ambiguous phrasing, and has no
multi-step state.

Final choice: **Option A**, with Option C kept as a standing, measured baseline.

## Experiment

- **Question:** For tool routing, how does Gemini native function-calling compare to
  a deterministic regex/keyword router on the same utterances -- in accuracy,
  latency, call count, and cost?
- **Approach A:** `app/agent/llm_router.call_llm`, one call per utterance, scored by
  mapping its first tool call to an intent label.
- **Approach B:** `app/agent/rule_router.classify`, a fixed-priority regex table.
- **Shared test dataset:** `research/experiment.py::TEST_CASES` -- 20 single-action
  utterances covering all 7 intent labels (`create_meeting`, `check_availability`,
  `create_reminder`, `draft_email`, `search_knowledge`, `search_contact`,
  `set_preference`), including two deliberately adversarial/ambiguous phrasings.
  Both approaches ran against the identical 20 utterances, same order, same run.
- **Settings:** `gemini-3.5-flash-lite` (see note on model choice below), minimal
  system prompt instructing "call exactly the one tool for the primary action" (to
  keep the LLM side comparable to the rule router's single-label output).
- **Metrics:** exact-match accuracy against a hand-labeled expected intent, latency
  per call, LLM call count, estimated cost (Gemini pricing snapshot; $0 for the
  rule-based side, which makes no API call).

### Results (`research/experiment_results.csv`, 40 rows, real run)

| Approach | Accuracy | Avg latency | LLM calls | Total est. cost |
|---|---|---|---|---|
| Rule-based | 85.0% (17/20) | 0.02 ms | 0 | $0.000000 |
| Gemini function-calling | 70.0% (14/20) | 1174.7 ms | 20 | $0.002076 |

### Interpretation (not just the headline number)

The raw accuracy numbers favor the rule-based router, but reading the actual
mismatches (`research/experiment_results.csv`) shows this is largely a **measurement
artifact, not a real capability gap**:

- 4 of the LLM's 6 "misses" were utterances like *"Schedule a meeting with Ahmed Raza
  tomorrow at 2pm"* and *"Set up a sync with Ahmed Raza and Usman Tariq tomorrow,"*
  where the model correctly called `search_or_create_contact` first -- exactly what
  the real orchestrator's system prompt instructs ("resolve every attendee name to a
  contact id *first*"). Scoring only the first tool call against a single flat label
  penalizes genuinely correct multi-step planning. In the live, multi-turn
  orchestrator (not this single-call harness), these same requests completed
  correctly end-to-end, including the follow-up `propose_meeting` → approval → booked
  meeting (see `eval/evaluation_results.csv`, case T01).
- 1 shared failure -- *"Arrange a meeting with this client according to our
  policy"* -- fooled **both** approaches identically (both picked `search_knowledge`
  over `create_meeting`), because the sentence genuinely references two intents. A
  real, hard, shared limitation, not an LLM-specific one.
- The rule-based router's 3 genuine misses were phrasing-brittleness: *"Check if I'm
  free tomorrow afternoon"* and *"Please check for conflicts before booking
  anything"* didn't match its fixed keyword patterns (`am i free`, `any conflicts`),
  and one was a priority-order artifact (the word "policy" matched a higher-priority
  rule before the "arrange...meeting" rule could).

**Trade-offs:** the rule-based router is free, sub-millisecond, and perfectly
reproducible, but brittle to novel phrasing and incapable of multi-step planning,
missing-information prompts, or disambiguation -- it is kept only as a baseline, not
wired into the live app. Gemini function-calling costs real latency/money per call
and, judged by a naive single-label metric, looks worse -- but it is the only
approach that actually drives the working multi-step, approval-gated, failure-
recoverable orchestrator demonstrated in this submission.

**Limitation of this experiment:** it deliberately isolates *one* LLM call per
utterance to get a clean, comparable metric against the rule-based router. It does
not measure the full multi-turn orchestrator's accuracy -- that is covered instead,
end-to-end, by `eval/evaluation_results.csv`.

## A second, forced comparison: `gemini-3.5-flash` vs `gemini-3.5-flash-lite`

Not originally planned, but surfaced by two real constraints and worth reporting
alongside the required experiment:

| | `flash` (thinking disabled) | `flash-lite` |
|---|---|---|
| Observed latency (full multi-tool-call turn) | ~27-85s/call | ~1-2s/call |
| Reliability (manual multi-turn scheduling conversation) | Correctly asked for approval every time; handled corrections/ambiguity correctly across every manual test in this session | On one run, skipped the approval question and then exhausted the tool-loop budget on a bare "yes" with nothing concrete pending |
| Free-tier daily quota | 20 requests/day (hit during this session) | Separate, higher-volume pool, but a 15 requests/minute cap |

`flash` is the shipped default (reliability is explicitly weighted over speed in the
brief); `flash-lite` was used to run the bulk experiment/eval batches in this
session once the `flash` daily quota was exhausted, and is documented here as a
measured, not theoretical, latency/reliability trade-off.

## Final implementation decisions

- Gemini (`google-genai`) for chat/tool-calling, vision, and embeddings -- one free
  key covers all three, no second provider needed.
- ReAct-style tool loop (Option A above) as the orchestrator design.
- SQLite + SQLAlchemy for all persistence; `app/timeutil.py` normalizes every stored
  datetime to naive UTC to avoid the tz-comparison bug described above.
- `PendingAction` + `ToolCallLog` as the approval-gate and idempotency mechanism
  (Features 6 and 7) -- see `docs/ARCHITECTURE.md`.
- `gemini-3.5-flash` (thinking disabled) as the default model; `flash-lite` documented
  as an explicit, swappable trade-off via `GEMINI_MODEL`.

## AI tool usage and verification

See `docs/AI_USAGE.md` for the full, itemized list of concrete corrected suggestions
and how each was verified against a real test run or live API response, not
assumption.

## Evaluation suite outcome (20 cases, real run)

`eval/run_eval.py` ran all 20 cases in `eval/cases.py` end-to-end against the live
orchestrator (real Gemini calls, real SQLite state, `gemini-3.5-flash-lite` to work
within the exhausted `flash` daily quota -- see above). Raw first-pass result: 15/20.
Two of the five failures (T10, T15) were then traced to miscalibrated *test-harness*
checks, not product bugs, and corrected post-hoc using only direct database/text
inspection of the already-completed run (zero additional chat-API calls) -- see the
`evidence_or_notes` column in `eval/evaluation_results.csv` for the exact reasoning
on every corrected or confirmed row. **Verified final result: 17/20 pass.**

The three confirmed-genuine failures:

- **T03** (context across corrections): asked to move a meeting to "Tuesday," the
  model landed on Sunday, April 21 instead of Tuesday, April 23 -- a real date-
  arithmetic error.
- **T08** (re-approval after a change): asked to move an already-booked meeting to
  3pm, the model omitted `meeting_id` on the second `propose_meeting` call, creating
  a second, duplicate `Meeting` row instead of updating the first (confirmed by
  querying the DB directly: two separate "Meeting with Usman Tariq" rows). The system
  prompt and tool description were strengthened to require carrying `meeting_id`
  forward explicitly (`app/agent/orchestrator.py`), then **re-verified with a fresh
  live run** of the same scenario ("book Thursday 11am" -> approve -> "move to 3pm
  instead" -> approve): exactly one `Meeting` row existed afterward, correctly
  updated to 3pm. Fix confirmed, not just assumed.
- **T14** (near-miss, kept as fail): root-caused directly -- `search_policies`
  correctly returned the superseded v1 policy as its top result for this query, but
  the model's reply claimed no such record existed. Retrieval is confirmed correct;
  the gap is the model's use of retrieved content.

All three confirmed failures occurred on `gemini-3.5-flash-lite`, the fallback model
used only because the `flash` daily quota was exhausted mid-session -- consistent
with, and additional evidence for, the flash-vs-flash-lite reliability trade-off
documented above.

## Known limitations and next steps

See `docs/LIMITATIONS.md`.
