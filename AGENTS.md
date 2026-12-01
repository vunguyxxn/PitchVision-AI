# PitchVision AI agent rules

Start with docs/PROJECT_STATE.md, then read only the documents and source needed for the task. Do not repeatedly scan the entire repository.

- This is an independent project. Never import or copy the old Football Analyst project.
- Stay in the current phase. Phase 02 needs an explicit user instruction.
- Reuse audited upstream modules; keep adapters thin and responsibilities separate.
- Search for existing functionality before adding modules. Avoid duplicate code and empty Python placeholders.
- Never fabricate inference data, detections, metrics, match identities or license evidence.
- Label mocked unit tests separately from real inference. A skipped test is not an inference PASS.
- Do not alter upstream core algorithms without task authorization. Original baseline must pass before accepting the adapter.
- Pin upstream and dependencies; record actual devices, errors, versions and commands.
- Run appropriate tests after edits and update PROJECT_STATE, CHANGELOG and related docs.
- Do not spawn subagents unless explicitly requested; avoid unnecessary architectural changes.
- Do not change other projects or system drivers. Do not publish, create a remote or push without user authorization.
- Keep secrets, video and weights outside Git. Never bypass data access conditions.
- Do not assign a whole-project license while third-party obligations are unresolved.
