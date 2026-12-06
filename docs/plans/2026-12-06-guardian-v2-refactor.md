# Guardian V2 Refactoring & Code Review Fixes Plan

**Goal:** Refactor Guardian backend, ML scripts, notebooks organization, and frontend ES modules to resolve all Important & Minor findings from the `CODE-REVIEW-NAGAH` audit without breaking trained `.pkl` compatibility.

**Target Branch:** `V2-refactor-architecture` -> merged into `main`.

## Summary of Changes
1. Move the 4 `.ipynb` files into `notebooks/` via `git mv`.
2. Centralize constants/paths/CORS in `backend/config.py` and Pydantic schemas in `backend/schemas.py`.
3. Fix SQLite connection closing + enable WAL mode in `backend/database.py`.
4. Split `DemoWaveformGenerator` into `backend/simulator.py` and add pure `parse_serial_line()` + bounded read loop in `backend/sensor.py`.
5. Add `auto_load` + `dismissed_until_ts` in `backend/prediction.py` so `acknowledge_fall()` suppresses lingering alerts cleanly.
6. Offload blocking Serial/ML/SQLite work in `backend/main.py` via `asyncio.to_thread()`, unify `_build_status()`, load models inside `lifespan`, and restrict CORS via `CORS_ORIGINS`.
7. Deduplicate ML plotting/reporting/SVC helpers into `ml/common.py`.
8. Fix WCAG 2.2 A11y landmarks (`skip-link`, `<nav>`), inline SVG favicon, and split `frontend/script.js` into Vanilla ES modules (`frontend/js/{api,chart,ui,app}.js`).
9. Expand `tests/test_pipeline.py` and update `README.md`.
