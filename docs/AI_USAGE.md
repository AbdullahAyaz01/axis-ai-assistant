# AI-assisted development

This entire implementation was built interactively with Claude Code (Anthropic),
used as a coding agent with direct shell/file access -- not as a one-shot code
generator. Every design decision below was made by the developer in the loop
(accepting, rejecting, or redirecting the agent's proposals), and every claim of
"it works" in this repo is backed by an actual command run in this session, not an
assumption.

## Concrete corrections made during development (with verification evidence)

1. **LLM backend pivoted from OpenAI to Gemini.** The initial plan (and first pass
   of code) used OpenAI's function-calling API, since it's the stack listed in the
   brief. There was no billed OpenAI or Anthropic API key available, only a free
   Google AI Studio key -- the code (`app/agent/llm_router.py`) was rewritten around
   `google-genai`'s function-calling, vision, and embeddings APIs instead.
   *Verification:* a direct `client.models.generate_content(...)` smoke test was run
   before touching any application code, and the model/embedding names
   (`gemini-2.5-flash`, `text-embedding-004`) initially assumed from training
   knowledge both turned out to be deprecated/unavailable -- caught by the API's own
   404 error, not assumed; corrected by calling `client.models.list()` live and
   re-testing.
2. **A DB uniqueness constraint was wrong and caught by the test suite, not
   inspection.** `ToolCallLog.idempotency_key` was first modeled as globally unique,
   on the assumption "one key = one log row." Running `pytest` on the
   failure/retry test (`tests/test_failure_and_retry.py`) immediately raised a real
   `sqlite3.IntegrityError` on the second (successful) attempt after a simulated
   failure, because the design intentionally logs a failed attempt *and* a later
   successful retry under the same key. The constraint was removed and the
   "never execute twice" guarantee was moved into application logic (checking for an
   existing `status='success'` row), with a comment explaining why. Verified by
   re-running the same test to a pass.
3. **A real SQLite timezone bug, found only by running the live CLI.** Unit tests
   alone didn't catch it (they used naive datetimes throughout). The first live,
   end-to-end CLI conversation crashed with
   `TypeError: can't compare offset-naive and offset-aware datetimes`, because
   SQLite silently drops tzinfo on round-trip. Fixed with a dedicated
   `app/timeutil.py` (normalize to naive UTC for storage/comparison, re-attach
   `APP_TIMEZONE` only for display) rather than patching each call site ad hoc.
   Verified by re-running the exact failing conversation to completion.
4. **An unreachable code path, found by a failing test assertion, not by reading
   the code.** `_handle_confirm`'s "already executed" branch looked correct on
   inspection, but a test asserting a *third* "yes" after a meeting was already
   booked got `no_pending_action` instead of `already_executed` -- because the
   lookup function filtered to `status in (awaiting_approval, failed)`, which can
   never match a row already flipped to `executed`. Split into two lookup
   functions (`_get_actionable_pending` for prompt context,
   `_get_latest_pending` for duplicate-confirmation detection) and re-verified via
   the same test.
5. **A latency/reliability trade-off that only showed up under real conversation
   load, not synthetic pings.** `gemini-3.5-flash-lite` looked like a clear win from
   trivial latency probes (~1s vs ~20-30s per call). Running the brief's actual
   multi-turn scheduling conversation against it showed it skipping the approval
   question on one turn and then looping out on a follow-up "yes." The default was
   reverted to `flash` (thinking disabled) based on that observed behavior, with
   `flash-lite`'s speed advantage kept as a documented, measured trade-off rather
   than silently adopted.
6. **Gemini's "thought signature" requirement was discovered from a live 400 error**,
   not from documentation read in advance: a multi-turn tool-calling exchange failed
   with "Function call is missing a thought_signature in functionCall parts."
   `thought_signature` plumbing was added to `llm_router.py` to carry it through the
   tool-result round trip, then re-verified with the same two-step tool-call test
   that had failed.

7. **Two of five eval failures were test-harness bugs, not product bugs -- found by
   re-inspecting raw DB state, not by assuming the lower pass rate was correct.**
   The first full `eval/run_eval.py` pass (20 real conversations against the live
   app) came back 15/20. Rather than reporting that number as-is, each failure was
   individually root-caused: T10's check compared reminder counts across the whole
   shared eval database (polluted by other cases' reminders) instead of a
   before/after delta for its own case; T15's check gated on a hard embedding-
   similarity threshold that turned out to be miscalibrated for short policy text.
   Both were confirmed via direct, zero-API-cost database/text inspection of the
   already-completed run, fixed in `eval/cases.py`, and documented in
   `eval/evaluation_results.csv`'s `evidence_or_notes` column rather than silently
   edited -- final verified result: 17/20 (3 genuine failures remained: T03, T08, T14).
8. **A genuine product bug, found the same way, got a real fix -- then re-verified,
   not assumed fixed.** The same root-causing process on case T08 found an actual
   duplicate-meeting bug: the model omitted `meeting_id` when re-approving a changed
   meeting time, creating a second `Meeting` row instead of updating the first
   (confirmed by querying for two same-named meeting rows directly). The system
   prompt was strengthened to require carrying `meeting_id` forward, and then a
   fresh live conversation (book -> approve -> change time -> approve) was run
   specifically to check it: the database afterward showed exactly one `Meeting`
   row, correctly updated.

9. **A silent extraction failure, found by reproducing the user's exact report, not
   by guessing at the cause.** The user reported that uploading a NEW business
   card (Sara Noor) right after a conversation about an unrelated contact (Ahmed
   Khan) made the assistant ask about Ahmed Khan's email again instead of acting
   on the new card. Rather than patching the prompt and hoping, the exact
   conversation history was reconstructed in a throwaway DB and replayed against
   the real `extract_business_card` function -- which immediately raised a raw,
   un-retried `google.genai.errors.ServerError: 503 UNAVAILABLE`. Root cause: this
   function (written earlier in the project) called Gemini's vision endpoint
   directly instead of through the shared `_generate_with_retry` wrapper every
   other Gemini call in the app uses, so a transient 503 silently aborted
   extraction, no "extracted fields" note was ever saved, and the user's typed
   text was still sent to the model with zero mention of any image -- so it
   reasonably fell back to the only contact actually in its context. Fixed by
   routing vision extraction through the same retry wrapper, and by having the
   GUI withhold the typed message from the model entirely (saving it, not
   discarding it) if extraction still fails after retries, instead of silently
   sending a now-contextless message. Verified by re-running the exact
   reconstructed scenario end-to-end: it now correctly extracts, saves, and
   drafts a follow-up for Sara Noor (`tool_calls == ['search_or_create_contact',
   'draft_email']`), with no mention of Ahmed Khan.

## Tools used

- Claude Code (agentic coding assistant) for the full implementation, test writing,
  and live debugging in this session.
- Google AI Studio (aistudio.google.com) to obtain the free Gemini API key used
  throughout.

## What was NOT auto-trusted

Every feature claimed as "Implemented" in the README was exercised with a real,
live conversation against the real Gemini API and real SQLite state at least once
in this session (not just unit-tested in isolation) before being marked done --
see the captured CLI transcripts referenced in `docs/research_report.md` and the
actual (not hypothetical) results in `eval/evaluation_results.csv`.
