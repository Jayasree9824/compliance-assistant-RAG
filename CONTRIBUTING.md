# Contributing

Thanks for considering a contribution to this project.

## Development setup

```bash
git clone https://github.com/Jayasree9824/rag-compliance-assistant.git
cd rag-compliance-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python scripts/build_index.py
pytest -v
```

## Code style

- Formatting: [`black`](https://github.com/psf/black) (`black src app scripts tests`)
- Linting: [`ruff`](https://github.com/astral-sh/ruff) (`ruff check src app scripts tests`)
- Both run automatically in CI on every pull request.

## Making a change

1. Create a branch: `git checkout -b feature/my-change`
2. Make your change with accompanying tests in `tests/`
3. Run `pytest -v` and confirm everything passes locally
4. Open a pull request describing the change and why it's needed

## Adding a new document loader (e.g. .docx, .html)

Add a `_load_<ext>` function in `src/ingestion/loader.py` and register it in
the `_LOADERS` dict — no other file needs to change.

## Adding a new LLM provider

Implement `BaseGenerator` in `src/rag/generator.py` and add it to
`get_generator()`. The rest of the pipeline (guardrails, retrieval, API, UI)
is provider-agnostic and requires no changes.

## Reporting issues

Please open a GitHub issue with steps to reproduce, expected behavior, and
actual behavior.
