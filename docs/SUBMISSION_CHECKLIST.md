# Submission checklist (tracking the brief's deliverables)

- [x] Source code in a PRIVATE repo -- pushed to
      https://github.com/AbdullahAyaz01/axis-ai-assistant (private). **Still need
      to share it with the assessment team**: run
      `gh repo add-collaborator axis-ai-assistant <their-github-username>`
      (or add them manually via github.com -> repo -> Settings -> Collaborators)
      once you have their GitHub username, or use "Settings -> Collaborators ->
      Add people" if they don't use GitHub directly and you'd rather invite by email.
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
- [x] A 5-10 minute recorded demonstration covering a complete workflow, a failure
      and recovery, and user isolation -- **recorded**. Still needs to be
      **uploaded somewhere shareable** (e.g. a private/unlisted link) and the link
      added to the message when sharing with the hiring contact.
- [x] Remove credentials and personal information before sharing -- `.env` is
      gitignored and was confirmed NOT tracked by git (`git ls-files | grep .env`
      -> only `.env.example`); also confirmed no API key strings appear anywhere in
      tracked files (`git grep` for the key prefix came back empty) before pushing.
- [x] Identify completed / partial / unimplemented features -- done in `README.md`'s
      feature table and `docs/LIMITATIONS.md`; all 8 features are implemented (6
      core + both advanced), with caveats documented per-feature in
      `docs/LIMITATIONS.md` and the real 17/20 pass rate (3 confirmed genuine
      failures -- T03, T08, T14 -- not hidden) in `eval/evaluation_results.csv`.
- [ ] Share the repository and demo link with the hiring contact -- add them as a
      collaborator (see the first item above) and send them the repo URL plus the
      demo video link once uploaded.
