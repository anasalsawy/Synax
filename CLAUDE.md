# Synax: read first

1. Read [docs/architecture/README.md](docs/architecture/README.md) before changing roles, prompts,
   sharing, tools or lanes. It is authoritative; the owner's documents are in
   `docs/architecture/source/`.
2. Resume from [docs/architecture/PROGRESS.md](docs/architecture/PROGRESS.md) and update it after
   each milestone.
3. This repository holds only what the architecture runs on. Anything brought over from
   `sawii-persona` is adapted to it, never copied with its old design, and struck off
   [docs/MISSING.md](docs/MISSING.md) with its tests.
4. Sharing permissions (B and R share attention, never activation) are enforced by the engine. Run
   `tests/test_br_boundary.py`, `tests/test_neural_routes.py`, `tests/test_cognition.py` and
   `tools/persona_check.py` after touching them.
5. Never substitute mocks for production behaviour, remove a feature silently, expose credentials
   or bypass user approval. Do not start paid GPU work without approval; test on CPU first.
