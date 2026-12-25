# Personal Assistant -- AI Engineering Assessment

A conversational personal assistant (contacts, meetings, reminders, memory, knowledge
retrieval) built for the Axis Cyber Technologies AI Engineering assessment. CLI-first
(with an optional browser GUI), backed by SQLite, Google Gemini for
reasoning/vision/embeddings.

**Preparing to explain this live? Read `docs/STUDY_GUIDE.md` first** -- it's written
in plain language and tells you exactly which file to read in which order, plus how
to explain each feature and the tricky parts of the code out loud.

See `docs/ARCHITECTURE.md` for the design, `docs/research_report.md` for the research
and experiment write-up, `docs/LIMITATIONS.md` for known gaps, and `docs/AI_USAGE.md`
for AI-assisted development notes.

## Stack

- Python 3.13 (this project was built/run against an Anaconda install)
- SQLite + SQLAlchemy (persistent state; file at `data/app.db`)
- Google Gemini API (`google-genai` SDK) -- chat/tool-calling, vision, embeddings
- A CLI (`app/cli.py`) and an optional Streamlit browser GUI (`app/gui.py`) --
  both call the exact same orchestrator, so there is only one copy of the real logic

## Known prerequisites

- Python 3.10+ (built/tested on 3.13 via an Anaconda install). No Node.js/npm is
  needed anywhere -- `app/gui.py` is plain Streamlit, not a React app.
- A free Google Gemini API key (https://aistudio.google.com/apikey). The free tier
  has a **20 requests/day** cap on `gemini-3.5-flash` -- see `docs/LIMITATIONS.md`
  if you hit it; `gemini-3.5-flash-lite` has a separate pool and can be set via
  `GEMINI_MODEL` as a faster (less reliable) fallback.
- No database server, Docker, or other local services to install -- state is a
  single SQLite file created by the seed script.

## Setup

1. Python 3.10+ with the packages in `requirements.txt`:
   ```
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (free key from
   https://aistudio.google.com/apikey). By default the assistant uses the REAL
   current date (normal behavior for a live demo). Set `REFERENCE_NOW` to a fixed
   ISO datetime if you want fully reproducible date-math (eval/run_eval.py and
   research/experiment.py already pin it internally for their own runs).
3. Seed the database (creates `data/app.db`, loads `fixtures/seed_data.json` and the
   policy documents under `fixtures/policies/`):
   ```
   python -m scripts.seed --reset
   ```

## Running

```
python -m app.cli --user token_a      # Amina Test
python -m app.cli --user token_b      # Bilal Test, isolated from token_a's data
```

`token_a` / `token_b` are simulated auth tokens (see `app/auth.py`) -- the brief
requires at least two independent, isolated identities, not a real OAuth flow.

Slash commands inside the CLI:
- `/simulate-fail <tool_name>` -- arms a one-shot simulated failure for the named tool
  (e.g. `create_or_update_meeting`, `create_reminder`), for testing Feature 7.
- `/upload-card <path>` -- extracts a business card image (try
  `fixtures/business_card.png`), then describe what to do with it in your next message
  (e.g. "Save this contact, draft a follow-up, and remind me next week.").
- `/whoami`, `/reset-session`, `/quit`.

### GUI (optional)

```
streamlit run app/gui.py
```

Opens a chat window in your browser (`http://localhost:8501`).

- **Login page** -- a real username/password sign-in screen (plus one-click demo
  buttons as a shortcut). Nothing else renders until you sign in. Demo accounts:
  `amina` / `demo1234` (Amina Test, `user_a`) and `bilal` / `demo1234` (Bilal Test,
  `user_b`) -- sign in as each to demo isolation between the two users. These are
  openly-documented simulated credentials (see `app/auth.py`), not real security --
  the brief explicitly allows "securely simulated" identities and doesn't require
  real credentials.
- **Chat history sidebar, Claude/ChatGPT-style** -- "+ New chat" starts a fresh
  conversation without discarding the old one; your past conversations for this
  user are listed below it (auto-titled from your first message), click one to
  resume it. "🗑️ Delete this chat" permanently removes the currently open one.
- **Account menu pinned to the bottom-left of the sidebar** -- your name and
  "Log out", the same placement Claude uses, instead of a top-right button.
- **One chat box for text AND images** -- like Claude/ChatGPT, the message box
  accepts an attached image alongside your typed text in a single message (the paperclip/attach
  icon in the chat input). Attach `fixtures/business_card.png` and type "Save this
  contact and draft a follow-up" in the same message, or attach it alone first to see
  the extracted fields before deciding what to do.
- **Send button becomes a stop button while responding** -- same pattern as
  Claude/ChatGPT; click it to cancel, then send your next message normally.
- **Developer tools** (sidebar, collapsed by default) -- arm a one-shot simulated
  failure (Feature 7). This is the actual required mechanism for demoing Feature 7
  (not the stop button above, which just cancels a response and doesn't exercise
  any failure/retry/duplicate-prevention logic).

It builds the exact same `Orchestrator` class as the CLI; there is no separate copy
of the logic, just a different front door.

## Tests, experiment, evaluation

```
python -m pytest tests -q                 # unit tests (isolation, memory, failure/retry)
python -m research.experiment              # tool-routing comparison (LLM vs rule-based)
python -m scripts.seed --reset             # fresh DB before a full eval run
python -m eval.run_eval                    # 20+ scripted conversations -> eval/evaluation_results.csv
```

`tests/` uses an isolated temp SQLite file (via `APP_DB_PATH`) and never touches
`data/app.db`; `research/experiment.py` and `eval/run_eval.py` make real Gemini calls
against the live app and write their own result files.

## Reset / clean environment

```
rm data/app.db            # or delete the file manually on Windows
python -m scripts.seed --reset
```

## Feature status

| # | Feature | Status |
|---|---|---|
| 1 | Intelligent request understanding (multi-action, missing info) | Implemented |
| 2 | Contextual conversation (corrections, ambiguous names) | Implemented |
| 3 | Persistent memory (preferences, conflict resolution, restart) | Implemented |
| 4 | Image-to-action (business card) | Implemented |
| 5 | Knowledge-based responses (policy RAG, citations, conflicts) | Implemented |
| 6 | Tool execution + approval gating | Implemented (6/6 listed tool categories) |
| 7 | Failure handling (simulate, report, retry, no duplicates) | Implemented |
| 8 | Security and user isolation | Implemented |

See `docs/LIMITATIONS.md` for the caveats and partial-coverage notes on each.
`eval/evaluation_results.csv` has the full 20-case run (18/20 pass; see
`docs/research_report.md`'s "Evaluation suite outcome" for what the 2 real failures
were and why).
