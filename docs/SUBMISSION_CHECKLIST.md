# Submission checklist (tracking the brief's deliverables)

- [x] Source code in a repo (local git repo initialized at project root; push to a
      private remote and share with the hiring contact before submitting)
- [x] README with setup, environment variables, run/test instructions, reset/seed
      steps (`README.md`)
- [x] Architecture and data-flow diagram with key boundaries and tool execution path
      (`docs/ARCHITECTURE.md`)
- [x] Research report with alternatives, sources, experiment design, measured
      results and final decisions (`docs/research_report.md`)
- [x] Working application (`app/cli.py`, plus an optional browser GUI at
      `app/gui.py` -- `streamlit run app/gui.py`) and the evaluation dataset with
      actual results, including failures (`eval/evaluation_results.csv`)
- [x] Known limitations and unresolved issues (`docs/LIMITATIONS.md`), plus a short
      record of AI-tool usage (`docs/AI_USAGE.md`)
- [ ] A 5-10 minute recorded demonstration covering a complete workflow, a failure
      and recovery, and user isolation -- **not yet recorded**; suggested script
      using the `app/gui.py` browser GUI (looks nicer on camera than the CLI; same
      underlying behavior either way):
      1. Show the login page, sign in as `token_a` (Amina Test).
      2. The brief's multi-action example end-to-end (book + draft + remind),
         showing the approval prompt.
      3. Sidebar -> Developer tools -> arm a failure for `create_reminder`, then
         repeat a multi-action request -- show the failure reported truthfully in
         the chat, then click "Regenerate response" (or ask again) to show the
         retry succeeding without a duplicate.
      4. Click "+ New chat", show the previous conversation still listed in the
         sidebar and resumable; Log out (bottom-left of the sidebar), sign in as
         `token_b` (Bilal Test) -- show it cannot see `token_a`'s
         contacts/meetings/preferences, and has its own separate chat list.
      5. Attach `fixtures/business_card.png` in the chat box alongside a typed
         message ("Save this contact, draft a follow-up, remind me next week") --
         same box, text + image together, like Claude's attach button -- and the
         policy-question flow citing the active vs superseded version.
- [ ] Remove credentials and personal information before sharing -- `.env` is
      gitignored and contains the only real secret (the Gemini key); verify it is
      NOT committed before pushing (`git status`, `.gitignore`).
- [ ] Identify completed / partial / unimplemented features -- done in `README.md`'s
      feature table and `docs/LIMITATIONS.md`; re-confirm against the final
      `eval/evaluation_results.csv` pass/fail/not_run counts before submitting.
- [ ] Share the repository and demo link with the hiring contact.
