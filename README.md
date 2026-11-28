# Synax

Persona's mind on one GPU box: L speaks, B lanes hold strategy, R lanes execute, C verifies and
scores, V perceives, all on one copy of the model with shared attention.

- Design: [docs/architecture/README.md](docs/architecture/README.md)
- State and test record: [docs/architecture/PROGRESS.md](docs/architecture/PROGRESS.md)
- What the earlier application had that is not here yet: [docs/MISSING.md](docs/MISSING.md)
- Serverless deployment: [docs/runpod_serverless.md](docs/runpod_serverless.md)

```bash
pip install -e '.[model,test]'
python -m pytest tests -n 4     # CPU, tiny random model, scripted words
python tools/persona_check.py   # what is wired; exits 1 while anything is missing
```

Proprietary - Copyright (c) Anas AlSawy.
