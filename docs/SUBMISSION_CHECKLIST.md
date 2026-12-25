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
      (CLI or the `app/gui.py` browser GUI -- GUI will look nicer on camera, same
      underlying behavior either way):
      1. `token_a`: the brief's multi-action example end-to-end (book + draft +
         remind), showing the approval prompt.
      2. Simulate a failure (`/simulate-fail create_reminder` in the CLI, or the
         sidebar in the GUI) then repeat a multi-action request -- show the failure
         reported truthfully, then retry succeeding without a duplicate.
      3. `token_b`: show it cannot see `token_a`'s contacts/meetings/preferences.
      4. (Optional, time permitting) upload `fixtures/business_card.png` and the
         policy-question flow citing the active vs superseded version.
- [ ] Remove credentials and personal information before sharing -- `.env` is
      gitignored and contains the only real secret (the Gemini key); verify it is
      NOT committed before pushing (`git status`, `.gitignore`).
- [ ] Identify completed / partial / unimplemented features -- done in `README.md`'s
      feature table and `docs/LIMITATIONS.md`; re-confirm against the final
      `eval/evaluation_results.csv` pass/fail/not_run counts before submitting.
- [ ] Share the repository and demo link with the hiring contact.
