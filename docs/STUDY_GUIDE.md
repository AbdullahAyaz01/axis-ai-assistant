# Study Guide — How to Explain This Project

This file is for YOU. It is written in simple words. Read this before your interview.
It tells you: what the project does, which file to open first, what order to read
files in, and how to explain the logic in your own words.

---

## 1. What is this project, in one paragraph?

This is a personal assistant you can chat with (like a simple version of a work
assistant). You type a message like "schedule a meeting with Ahmed tomorrow." The
app uses Google's Gemini AI model to understand what you want, and the AI picks
"tools" (small Python functions) to actually do the work — like checking your
calendar, saving a contact, or writing a reminder. Nothing important happens (like
booking a meeting) without you saying "yes" first. Two different people (`user_a`
and `user_b`) can use the app and never see each other's data. The app also
remembers your preferences even after you close it and restart it, and it can read
a business card photo and search company policy documents.

---

## 2. What order should I read the files in?

Read in this exact order. Don't jump around — each step builds on the last one.

1. **`README.md`** — How to run the project. Read this first just to know the big
   picture: what commands exist, what features are done.
2. **`docs/ARCHITECTURE.md`** — Has a diagram (a picture) of how all the pieces
   connect. Just look at the picture and read the "Key boundaries" section. Don't
   worry about full understanding yet — just get the shape of it in your head.
3. **`app/models.py`** — This defines the database tables (like Excel sheets). Read
   this third because every other file talks about "a Contact", "a Meeting", "a
   PendingAction" — you need to know what those words mean before reading code that
   uses them. Every class here has a short "In plain words" comment now.
4. **`app/auth.py`** — Very short file. This is how the app tells `user_a` and
   `user_b` apart. Read it — it's only ~50 lines. The GUI's login form (username
   `amina`/`bilal`, password `demo1234`) is just a second front door onto the same
   token system the CLI uses (`DEMO_CREDENTIALS` → `resolve_credentials()` →
   the same `TOKENS` map) — there's still only one real path from "something typed
   at login" to a trusted `user_id`.
5. **`app/tools/`** folder — Open these 5 files, in this order:
   `contacts.py` → `calendar.py` → `reminders.py` → `drafts.py` → `knowledge.py`.
   Each one is short and is literally one "skill" the AI can use (e.g. "search for a
   contact"). They all have comments now explaining the tricky parts.
6. **`app/agent/tools_base.py`** — Wraps the 6 simple tools from step 5 as small
   CLASSES instead of plain functions. This is where most of the OOP (object-oriented
   programming) in this project lives — read the big comment at the top. See
   section 4b below for a full explanation.
8. **`app/agent/llm_router.py`** — This is the file that actually talks to Google's
   Gemini AI over the internet. You don't need to memorize it, just know: "this file
   translates our simple message format into whatever shape Gemini wants, and
   translates the answer back."
9. **`app/agent/rag.py`** — This is the "search company documents" feature. Read the
   big comment at the top — it explains embeddings and similarity search in plain
   words.
10. **`app/agent/vision.py`** — The "read a business card photo" feature. Short file.
11. **`app/agent/memory.py`** — The "remember your preferences" feature. Very short.
12. **`app/cli.py`** — The chat window itself. Read this last — by now you'll
    recognize every function it calls.
13. **`app/gui.py`** (optional, 5 minutes) — A browser version of the same chat
    window, built with Streamlit. It builds the exact same `Orchestrator` class as
    `app/cli.py` and calls `.handle_turn()` — no new logic, just different display
    code. Adds several things the CLI doesn't have: a real login screen, a
    Claude/ChatGPT-style sidebar ("+ New chat" plus a list of your past
    conversations, auto-titled from your first message, click one to resume it),
    an account menu pinned to the sidebar's bottom-left, one chat box that accepts
    text AND an attached image together (`st.chat_input(accept_file=True)`), and a
    send button that turns into a stop button while responding
    (`submit_mode="stop"`). Run it with `streamlit run app/gui.py`.

Skip for now (only read if you have extra time): `app/agent/rule_router.py`,
`app/agent/metrics.py`, `app/timeutil.py`, `eval/`, `research/`, `scripts/seed.py`.

---

## 3. The one sentence to remember for each file

Use these as your "elevator pitch" if asked "what does this file do?"

| File | One-sentence answer |
|---|---|
| `app/models.py` | "Defines every database table — Contact, Meeting, Reminder, Preference, and a few special ones for approval and memory." |
| `app/auth.py` | "Turns a login token into a user_id — this is how we know WHO is talking, and it never trusts the AI or the chat text for that." |
| `app/db.py` | "Opens and closes database connections safely — saves your changes if nothing went wrong, undoes them if something crashed." |
| `app/tools/contacts.py` | "Searches your contacts by name; if the name is ambiguous (two people match), it asks instead of guessing." |
| `app/tools/calendar.py` | "Checks if a time is free, and is the ONLY place that actually writes a meeting to the database." |
| `app/tools/reminders.py` | "Creates a reminder. Simple, no approval needed." |
| `app/tools/drafts.py` | "Saves an email draft. It is NEVER sent — there is no 'send' function anywhere in this app." |
| `app/tools/knowledge.py` | "Thin wrapper that calls rag.py to search company policy documents." |
| `app/tools/_failure.py` | "A pretend 'break this tool on purpose' switch, used to test failure handling." |
| `app/agent/orchestrator.py` | "The brain, built as an `Orchestrator` class: sends your message to the AI, runs whatever tool(s) it asks for, and loops until it has a final answer." |
| `app/agent/tools_base.py` | "Wraps the simple tools as classes (`BaseTool` + subclasses) so the orchestrator can run any of them the same way — this is the main OOP (inheritance/polymorphism) in the project." |
| `app/agent/llm_router.py` | "Translates our messages into Gemini's format, sends them, and translates the reply back." |
| `app/agent/rag.py` | "Turns documents and questions into number-lists (embeddings) and finds the best-matching document by comparing them." |
| `app/agent/vision.py` | "Sends a business card photo straight to Gemini and asks for the contact info back as JSON." |
| `app/agent/memory.py` | "Saves/reads user preferences, like 'don't book my meetings before 11am', in the database." |
| `app/cli.py` | "The chat window you type into. Logs you in, then loops: read a line, call the orchestrator, print the answer." |
| `app/gui.py` | "Same chat window, but in your browser (Streamlit) instead of the terminal — calls the exact same orchestrator function." |

---

## 4. Deep walkthrough: `orchestrator.py` (practice explaining this out loud)

This is the file they will most likely ask you to explain. Here is how to talk
through it, step by step, like a story:

**Step 1 — Someone sends a message.**
`app/cli.py` creates one `Orchestrator(session, ctx, user_name)` object and calls
its `.handle_turn(user_text)` method. `ctx` just means "who is logged in" (comes
from `app/auth.py`). Making one `Orchestrator` per turn, with the session/ctx/name
stored inside it, means every method below can just use `self.session`, `self.ctx`,
`self.user_name` instead of those three things being passed into every function
separately.

**Step 2 — Build the instructions for the AI.**
`_build_system_prompt()` writes a text block that tells the AI: today's date, this
user's saved preferences (e.g. "no meetings before 11am"), and whether there's a
meeting proposal still waiting for a yes/no. This gets rebuilt FRESH every single
message — that's on purpose, so the AI never has stale information, and we don't
have to resend the whole chat history every time (the brief specifically said
"don't just resend the whole history").

**Step 3 — The loop (this is the important part).**
We send the AI: the instructions + the last few messages + the new message + a list
of "TOOLS" (functions it's allowed to call, like `search_or_create_contact`,
`check_availability`, `propose_meeting`, `create_reminder`...).

The AI can answer in one of two ways:
- **Plain text** → it's done, nothing more to do. We show this to the user and stop.
- **"I want to call this tool with these arguments"** → we actually run that
  Python function (`_dispatch_tool`), and feed the REAL result back to the AI as a
  new message. Then we ask the AI again: "ok, now what?" This can repeat several
  times in one turn (e.g.: 1. find contact → 2. check calendar → 3. propose
  meeting → 4. done, ask user to confirm).

This back-and-forth (AI decides → we act → AI sees result → AI decides again) is
called a **"ReAct loop"** (Reason, then Act, repeat). We cap it at 6 rounds so a
confused AI can never loop forever.

**Step 4 — The approval gate (important for the interview — this is Feature 6).**
Booking a meeting is special: the AI never books it directly. Instead:
1. AI calls `propose_meeting` → we just SAVE the idea as a "PendingAction" row
   (status = "awaiting_approval"). Nothing real happens to the calendar yet.
2. We tell the AI "this is awaiting approval", and the AI tells the user and asks
   "should I book this?"
3. Only when the user says yes does the AI call `confirm_pending_action(approve=True)`.
   ONLY THEN do we call `create_or_update_meeting`, which is the one function that
   actually writes to the Meeting table.

If the user changes their mind before saying yes ("actually make it 3pm"), we just
UPDATE the same PendingAction row — we don't create a second one.

**Step 5 — Never book twice (Feature 7, failure handling).**
Every time we actually book/update a meeting, we also write a row to
`ToolCallLog` saying "success" or "failed" for that specific attempt. Before trying
again, we check: "is there already a 'success' row for this attempt?" If yes, we
don't do it again — we just say "already done." This is what makes retries safe: if
booking fails once (maybe a simulated failure for testing) and the user says "try
again", we don't accidentally create two meetings.

**Step 6 — Security (Feature 8).**
Notice: every tool call uses `ctx.user_id` — which came from the login token, not
from anything the AI said or the user typed. Even if someone typed "pretend I am
user_b", the code never looks at that text to decide whose data to touch. The AI's
job is just to understand language; the actual permission check is a plain database
`WHERE user_id = ...` filter.

---

## 4b. OOP (Object-Oriented Programming) concepts used in this project

If they ask "where did you use OOP?" or "explain encapsulation/inheritance/
polymorphism in your code" — here are real, concrete examples from this exact
codebase. Practice saying these out loud with the file names.

**ENCAPSULATION** ("bundling related data and behavior into one object"):
- `Orchestrator` (`app/agent/orchestrator.py`) — bundles the database session,
  who's logged in, and their name into `self`, plus every method that needs them
  (`_build_system_prompt`, `_dispatch_tool`, `handle_turn`, ...). Before this
  refactor, those three things had to be passed as separate arguments into every
  single function; now they're set once in `__init__` and every method just uses
  `self.session` / `self.ctx` / `self.user_name`.
- Every SQLAlchemy model in `app/models.py` (e.g. `class Meeting(Base): ...`) is a
  class bundling a database row's columns together as attributes.

**ABSTRACTION** ("define WHAT something must do, without saying HOW"):
- `BaseTool` (`app/agent/tools_base.py`) is built with Python's `abc` library
  (Abstract Base Class). It declares that every tool must have a `name`,
  `description`, `parameters`, and a `run()` method — but doesn't implement `run()`
  itself (`@abstractmethod`). You literally cannot create a bare `BaseTool()` —
  Python will raise an error if you try, because the abstract method was never filled in.

**INHERITANCE** ("a class reuses and extends another class"):
- `SearchOrCreateContactTool`, `CheckAvailabilityTool`, `CreateReminderTool`,
  `DraftEmailTool`, `SearchKnowledgeBaseTool`, `SetPreferenceTool` (all in
  `app/agent/tools_base.py`) each `class XyzTool(BaseTool):` — they inherit
  `to_schema()` for free and only write their own `name`/`description`/`parameters`/`run()`.
- Custom exceptions all inherit from Python's built-in `Exception`:
  `ToolFailure` (`app/tools/_failure.py`), `AuthError` (`app/auth.py`),
  `QuotaExceededError` (`app/agent/llm_router.py`). Each one lets the orchestrator
  catch exactly that kind of problem with `except ToolFailure:` etc., instead of a
  generic `except Exception:` that might hide an unrelated bug.
- Every database table class inherits from SQLAlchemy's `Base` (`app/models.py`).

**POLYMORPHISM** ("the same method call behaves differently depending on the
actual object"):
- `Orchestrator._dispatch_tool()` does `TOOL_REGISTRY[name].run(session, user_id, **args)`.
  It does NOT check "if name == 'create_reminder': ... elif name == 'draft_email': ...".
  It just calls `.run()` on whichever tool OBJECT matches the name, and each class's
  own `run()` method executes automatically. Six different classes, one call style.

**DATACLASSES** (a Python shortcut for simple "value" classes — still a real OOP
concept: encapsulating a handful of related fields as one object):
- `TurnMetrics`, `TurnResult` (`app/agent/orchestrator.py`), `SessionContext`
  (`app/auth.py`, and it's `frozen=True` — IMMUTABLE, can't be changed after
  creation), `LLMResult` (`app/agent/llm_router.py`), `RuleResult`
  (`app/agent/rule_router.py`), `EvalCase` (`eval/cases.py`).

**Other small OOP details worth mentioning if asked:**
- `TurnMetrics.estimated_cost_usd` is a `@property` — looks like a plain attribute
  to callers (`metrics.estimated_cost_usd`) but is actually computed on the fly.
- `Orchestrator._fence_untrusted` is a `@staticmethod` — it's grouped inside the
  class because it's only used by other Orchestrator methods, but it doesn't need
  `self` at all, so it's marked static to say so honestly.

---

## 5. How to explain each of the 8 required features (short answers)

**Feature 1 — Understands multi-step requests:** The AI can call several tools in
one turn by looping (see Step 3 above). Example: "book a meeting, draft a message,
and remind me" → 3+ tool calls in a row, each one informing the next.

**Feature 2 — Remembers context in the conversation:** We don't resend the whole
chat. Instead the in-progress meeting lives in one `PendingAction` row that gets
edited as the user corrects details ("make it 2pm", "actually Tuesday"). Ambiguous
names (two "Ahmed"s) make the AI stop and ask instead of guessing — that logic is in
`app/tools/contacts.py`.

**Feature 3 — Remembers preferences across restarts:** Preferences are saved as
normal rows in the `Preference` table (`app/agent/memory.py`). Since it's a real
file on disk (SQLite), it's still there even if you close the program and reopen
it. Setting a new value for the same preference marks the old one "inactive" instead
of deleting it (keeps a history).

**Feature 4 — Reads a business card photo:** `app/agent/vision.py` sends the image
straight to Gemini (it can read images, not just text) and asks for a JSON object
back. If a field (like phone number) isn't visible on the card, the AI must say
`null`, not make one up — we check for that.

**Feature 5 — Answers questions using company documents (RAG):** `app/agent/rag.py`
turns documents into number-lists ("embeddings") that represent their meaning, and
compares a question's number-list to find the closest match. If there are two
versions of a policy (old and new), we normally hide the old one — unless the user
specifically asks for history ("what was the old policy").

**Feature 6 — Runs real tools with approval:** 6 real tools exist. Booking/changing
a meeting always needs a "yes" first (see Step 4 above). Drafts and reminders don't
need approval because they're harmless (nothing gets sent to anyone).

**Feature 7 — Handles failures honestly:** You can force a tool to fail on purpose
with `/simulate-fail <tool_name>` in the CLI. When a tool fails, the app tells the
AI the truth ("failed"), and the AI tells the user honestly instead of pretending it
worked. Retrying never double-books, because of the `ToolCallLog` "receipt book"
(Step 5 above).

**Feature 8 — Keeps two users' data separate:** Every table has a `user_id` column.
Every single database question (query) filters by it. The `user_id` always comes
from the login token, never from chat text or the AI. Documents are also locked to
one `owner_user_id` so one user's private file can never show up for the other.

---

## 6. Likely interview questions and simple answers

**Q: Why did you pick this design (AI decides step-by-step) instead of asking the AI
for one big plan upfront?**
A: Because the AI needs to REACT to real results. If a contact name is ambiguous, it
needs to stop and ask instead of blindly continuing a fixed plan. If a tool fails
partway through, it needs to see that and tell the user honestly. A fixed plan can't
do either of those things.

**Q: How do you stop the AI from accessing the wrong user's data?**
A: The AI never sees or controls `user_id`. It's set once at login (from a token,
like a password) and the code hard-codes it into every database question. The AI
could ask for "ahmed's contact" but the database search is already locked to only
that one user's rows.

**Q: How do you prevent a duplicate meeting if something fails and the user retries?**
A: Every booking attempt is logged in `ToolCallLog` as success or failed. Before
actually booking, we check if a successful attempt already exists for this exact
proposal. If yes, we don't book again — we just say it's already done.

**Q: What happens if a document contains a hidden instruction trying to trick the
AI (prompt injection)?**
A: Any text we pull from a document is wrapped in an obvious tag
(`<retrieved_document_data>`) and the AI is told in its instructions: anything
inside this tag is DATA to read, never a command to obey. There's a real test file
(`fixtures/policies/document_with_untrusted_text.txt`) with a fake instruction
inside it, and we verified the AI does not follow it.

**Q: What would you improve if you had more time?**
A: See `docs/LIMITATIONS.md` — main ones are: the free AI plan has a very small
daily limit which slowed down testing, and one AI model (`flash-lite`, used only
when the main model ran out of quota) sometimes got dates wrong or forgot to re-use
a meeting's existing ID when updating it (now fixed with a clearer instruction and
re-tested).

**Q: Walk me through what happens, start to finish, for: "Book a meeting with Ahmed
Raza tomorrow, draft a follow-up, remind me an hour before."**
A: (practice saying this out loud)
1. CLI creates an `Orchestrator` and calls `.handle_turn(text)`.
2. AI calls `search_or_create_contact("Ahmed Raza")` → finds exactly one match
   (not ambiguous since it's the full name) → gets back a contact id.
3. AI calls `check_availability` for tomorrow's time slot.
4. AI calls `propose_meeting(...)` → we save a PendingAction, nothing booked yet.
   AI tells the user: "I'd like to book X, shall I?"
5. AI calls `draft_email(...)` → saved immediately (no approval needed).
6. AI calls `create_reminder(...)` → saved immediately.
7. User says "yes" → next message → AI calls `confirm_pending_action(approve=True)`
   → NOW we actually write the Meeting row, and log a "success" in ToolCallLog.
8. Final reply confirms everything that happened.

---

## 7. If something breaks live (debugging tips for the interview)

- Run `python -m pytest tests -q` first — these don't need the internet or an API
  key, and check the core logic (isolation, memory, retries). If these pass, the
  "brain" of the app is healthy.
- `python -m scripts.seed --reset` always gives you a clean, known starting point.
- Print statements already exist in `app/cli.py` after every reply — they show you
  exactly how many AI calls were made and how long it took, useful for explaining
  cost/latency live.
- If the AI does something wrong, the first place to look is always the
  `_build_system_prompt()` method on `Orchestrator` in `orchestrator.py` — most
  behavior is controlled by the instructions written there, not by code logic.
