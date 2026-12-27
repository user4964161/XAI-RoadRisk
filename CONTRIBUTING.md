# Contributing to XAI-RoadRisk

Thank you for contributing to **XAI-RoadRisk** (*Explainable Deep Learning Framework for Dynamic Road Accident Risk Assessment in Intelligent Transportation Systems*).

## Branch Strategy

- `main` is the stable, verified branch.
- Create descriptive feature branches for substantial or experimental changes:
  - `feat/<short-description>` (new features)
  - `fix/<short-description>` (bug fixes)
  - `refactor/<short-description>` (code restructuring)
  - `docs/<short-description>` (documentation updates)
- Never force-push or rewrite existing commit history on `main`.

## Commit Message Convention (Conventional Commits)

Use concise, meaningful commit messages:

- `feat: add dynamic accident risk surge detection`
- `fix: prevent cross-cell rolling feature leakage`
- `feat(xai): integrate SHAP explanations`
- `feat(dashboard): add interactive risk monitoring page`
- `refactor: modularize risk assessment engine`
- `test: add temporal leakage validation tests`
- `docs: update project setup instructions`
- `chore: update Python dependencies`

Avoid generic messages like `update`, `changes`, `final code`, or `working`.

## Research Integrity & Data Hygiene Checklist

Before opening a PR or committing changes:

1. **Zero Data Leakage:** Never include post-accident columns (`injuries_*`, `damage`, `crash_type`, etc.) in model inputs. Fit scalers and historical priors on the training split only. Keep chronological splits intact.
2. **Zero Fabricated Results:** Never commit synthetic accident records or invented metrics.
3. **No Secrets or Large Binaries:** Never commit `.env`, API tokens, `.venv/`, raw/processed Parquet datasets, or large model binaries (`*.joblib`, `*.pt`). All data and models regenerate via `python scripts/run_pipeline.py`.
4. **Tests Pass:** Run `.venv/bin/pytest -v` and verify dashboard pages with zero exceptions before committing.
5. **Changelog Updated:** Append a new numbered entry to `PROJECT_CHANGES_REPORT.md` (never overwrite or delete previous entries).

## Running Checks Locally

```bash
source .venv/bin/activate
pytest -v
python -m py_compile $(find src dashboard scripts tests -name "*.py")
```
