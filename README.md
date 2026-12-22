# orbitml — satellite conjunction screening and collision risk

orbitml checks every pair of tracked objects in a ~20,000-object public catalog for close approaches over the next 72 hours. It computes a collision probability for each close approach, tracks events across runs, and shows the results in a web dashboard with a 3-D globe, encounter-plane plots and Pc history. A separate machine-learning study uses the ESA Collision Avoidance Challenge data to ask whether a model can forecast a conjunction's final risk better than the latest estimate.

```
19,635 objects · 72 h horizon · 769 M coarse pair checks · 131,800 encounters < 5 km · 4.6 min on a laptop CPU
```

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [How the physics works](#how-the-physics-works)
- [Validation](#validation)
- [Machine-learning study](#machine-learning-study)
- [Quickstart](#quickstart)
- [API](#api)
- [Limitations](#limitations)
- [Project layout](#project-layout)

## What it does

1. **Ingests** the CelesTrak GP catalog (OMM JSON, with BSTAR) and SATCAT. The catalog is the active satellites plus four large debris clouds: Cosmos-1408, Fengyun-1C, Iridium-33 and Cosmos-2251. Each ingest is stored as a snapshot, with the element sets kept as history.
2. **Screens all pairs.** SGP4 propagates the full catalog on a 60 s grid, and a KD-tree sweep finds candidate pairs. A linear time-of-closest-approach filter, which includes a bound for orbital curvature, rejects most of them. Newton iteration then refines each remaining candidate to sub-millisecond time of closest approach (TCA).
3. **Assesses each encounter.** It builds a time-dependent covariance for each object, projects both into the encounter plane, and integrates the 2-D Foster probability of collision (Pc). It also computes the Alfano maximum Pc, flags dilution, and gives the miss components in the radial, in-track and cross-track (RTN) frame.
4. **Tracks events** across runs. An event is the same pair with a TCA within 10 minutes. This builds a Pc history per event, which is the data an operator would look at.
5. **Serves** it all through a FastAPI backend and a React + three.js dashboard.

## Architecture

```mermaid
flowchart LR
  CT[CelesTrak GP + SATCAT] -->|cached fetch| ING[ingest<br/>catalog snapshot]
  ING --> DB[(SQLite / SQLAlchemy)]
  DB --> SCR[screening<br/>SGP4 · KD-tree · TCA refine]
  SCR --> PC[assessment<br/>covariance · Foster Pc]
  PC --> DB
  CAC[ESA CAC dataset] --> ML[ML study<br/>gate · EM prior shift]
  ML --> MOD[(model artefacts)]
  DB --> API[FastAPI]
  MOD --> API
  API --> UI[React · three.js dashboard]
```

| Layer | Stack |
|---|---|
| Orbit mechanics | `sgp4` (vectorised `SatrecArray`), NumPy, SciPy `cKDTree` |
| Risk | Own implementation of Foster 2-D Pc with Gauss–Legendre quadrature, Alfano max Pc |
| Storage | SQLAlchemy 2.0 on SQLite (WAL); Postgres works through `ORBITML_DATABASE_URL` |
| ML | scikit-learn (HistGradientBoosting, Platt calibration), PyTorch GRU (optional) |
| API | FastAPI, Pydantic v2, background screening runs in a worker thread |
| Frontend | React 19, TypeScript, Vite, three.js / react-three-fiber, hand-written SVG charts |
| Ops | uv, ruff, pytest, GitHub Actions, multi-stage Docker, docker-compose with a 6-hourly screener |

## How the physics works

**Screening without missing events.** Sampling positions every 60 s and checking which pairs are close at each sample misses fast crossings. At 15 km/s, two objects move 900 km between samples. Instead, at each step the KD-tree returns every pair within

  R = D + v_max · Δt / 2  (D = 5 km threshold, v_max = 16 km/s)

which guarantees that any approach closer than D during the interval is captured. For each candidate pair, the linear closest approach within the interval is computed. A pair is kept if it comes within D plus a curvature margin. That margin is ½·(3μ/r³)·R·Δt², the worst-case difference in gravity-gradient acceleration, which is about 3.8 km at Δt = 60 s. Newton iteration on g(t) = Δr·Δv, using SGP4 itself, then refines the TCA. Co-orbital pairs, such as formation flyers and docked vehicles, move at less than 50 m/s relative to each other and are skipped, because they have no well-defined single encounter.

**Collision probability.** At TCA, the relative position and the combined covariance are projected onto the plane perpendicular to the relative velocity. Pc is the integral of that 2-D Gaussian over a disc whose radius is the combined hard-body radius. The radius comes from the radar cross-section in SATCAT, with a per-type default when it is missing. The integral is reduced to one dimension using the conditional normal and evaluated with 96-point Gauss–Legendre quadrature, where x = HBR·sin θ. The code also computes the Alfano maximum Pc over covariance scaling and flags *dilution*: when the uncertainty is so large that a lower Pc does not mean the event is safer.

**Covariance.** Two-line element sets (TLEs) carry no covariance, so each object gets a parametric error model in the RTN frame: σ = σ₀ + rate × age of element set, per orbital regime (LEO, MEO, HEO, GEO). The defaults are order-of-magnitude values from the literature. `orbitml calibrate` fits them from the system's own element-set history. It propagates older element sets to the epochs of newer ones, takes robust (MAD) residuals per RTN axis, and fits σ₀ and the growth rate with non-negative least squares.

Tiers: **red** Pc ≥ 1e-4 (the usual manoeuvre threshold), **amber** Pc ≥ 1e-6, otherwise **green**.

## Validation

The test suite has 39 tests. CI runs them on every push. They use a recorded 43-object catalog sample, which includes the ISS, so no network is needed.

| Check | Result |
|---|---|
| Screening vs brute force (2 s grid + 2 ms local refinement), 3 h window | every encounter found, none spurious; TCA within 0.01 s, miss distance within 1 m |
| TCA is a stationary point of range | normalised Δr·Δv < 1e-3 at every refined TCA |
| Step invariance | 60 s and 120 s steps find the same encounters |
| Pc vs closed form (centred isotropic case, `1 − exp(−R²/2σ²)`) | relative error < 1e-10 |
| Pc vs `scipy.integrate.dblquad` (offset, correlated covariance) | relative error < 1e-8 |
| Pc small-radius limit (πR²·pdf at the miss vector) | relative error < 1e-4 |
| Alfano max Pc and dilution | max Pc ≥ Pc; an inflated covariance is flagged as diluted |
| API | full ingest → screen → query cycle against a temporary database |

Full-catalog performance on a laptop CPU, run on 2026-12-21:

| Horizon | Steps | Coarse pairs | Encounters < 5 km | Red / amber | Wall time |
|---|---|---|---|---|---|
| 24 h | 1,441 | — | 35,381 | 1 / 1,722 | 92 s |
| 72 h | 4,321 | 769 M | 131,800 | 1 / 23,891 | 279 s |

The amber count grows with the horizon because propagated covariance grows: the Pc of a 3-day-out encounter is dominated by uncertainty, and the dilution flag shows this.

## Machine-learning study

**Question:** given the conjunction data messages (CDMs) issued up to 2 days before TCA, can a model predict the risk in the final CDM better than "it will stay what it is now"? The data and metric come from the [ESA Collision Avoidance Challenge](https://zenodo.org/records/4463683), held on Kelvins in 2019: 8,293 training events, of which 66 are high-risk, and 2,167 test events, of which 150 are high-risk. The metric is L = MSE over high-risk events ÷ F2, where lower is better. My implementation reproduces the published naive baseline exactly (0.694).

| Model | L (95 % bootstrap CI) | F2 | Recall | P(better than naive) |
|---|---|---|---|---|
| Naive — latest CDM risk | **0.694** (0.46 – 0.97) | 0.74 | 0.77 | — |
| Boosted-tree regression of risk change | ∞ (F2 = 0) | 0.00 | 0.00 | — |
| Learned high-risk gate | 1.543 (1.04 – 2.20) | 0.60 | 0.57 | 0.00 |
| **Gate + EM label-shift correction** | **0.714** (0.48 – 0.98) | 0.73 | 0.89 | 0.23 |
| GRU over raw CDM sequences + shift correction | 1.094 (0.75 – 1.51) | 0.54 | 0.77 | 0.00 |
| Portable model (6 fields this system computes) | 1.003 (0.67 – 1.40) | 0.51 | 0.98 | 0.00 |

What the study found:

- **The naive baseline is very strong.** Risk usually collapses to the −30 floor as tracking improves, so a regressor trained on all events learns "predict collapse" and misses every high-risk event.
- **There is label shift between train and test.** High-risk events are 0.8 % of training events but 6.9 % of test events, yet an adversarial classifier cannot tell train inputs from test inputs (AUC 0.53). This is prior shift, not covariate shift.
- **Correcting the shift fixes most of the gap.** The gate's probabilities are calibrated with Platt scaling, and the test prior is then estimated from the unlabelled test inputs with EM (Saerens et al., 2002). The estimate is 0.074, against a true value of 0.069. This takes the learned model from 2.2× worse than baseline to statistically indistinguishable from it.
- **No model beats the baseline significantly.** With 66 positive training events, the confidence intervals overlap. The results are reported as they are rather than tuned on the test set.

The *portable* model uses only the fields the live system computes: time to TCA, log Pc, miss distance, relative speed and RTN miss. The API applies it to tracked events that have been assessed at least 1 day before TCA. It was trained on ESA's operational Pc, which comes from precise covariances, and it is fed TLE-based Pc, so the API marks its output as indicative.

Reproduce the study: `uv run orbitml cac prepare && uv run orbitml cac train` (add `--deep` with `uv sync --extra deep` to include the GRU). The dataset is stored as about 66 MB of compressed Parquet, and the results are written to `data/models/cac_model_card.json`. The dashboard's **Model** page renders that file.

## Quickstart

Requirements: Python 3.12+ with [uv](https://docs.astral.sh/uv/), and Node 22+.

```bash
uv sync
uv run orbitml ingest                 # fetch catalog (cached for 2 h)
uv run orbitml screen --hours 24      # ~1.5 min for the full catalog
uv run orbitml serve                  # API on http://127.0.0.1:8000

cd frontend && npm install && npm run dev   # dashboard on http://localhost:5173
```

Other commands: `orbitml prune --keep-runs N`, `orbitml calibrate`, which needs a few days of ingests to build element-set history, and `orbitml cac prepare|train`.

**Docker:** `docker compose up --build` builds the frontend into the API image and serves both on port 8000. It also starts a screener that ingests and runs a 72 h screen every 6 hours. Data lives in a named volume.

Configuration is done with environment variables: `ORBITML_DATA_DIR`, `ORBITML_DATABASE_URL`, `ORBITML_CORS_ORIGINS`, `ORBITML_STATIC_DIR`.

```bash
uv run pytest        # 39 tests, ~2 s, offline
uv run ruff check .
```

## API

Interactive docs are served at `/docs` (OpenAPI).

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/stats` | status, catalog composition, latest run summary |
| GET / POST | `/api/runs`, `/api/runs/{id}` | list runs, start a screening run (409 while one is running), poll progress |
| GET | `/api/conjunctions` | filter by tier, min Pc, NORAD ID, name search, upcoming only; sort; paginate |
| GET | `/api/conjunctions/{id}` | full assessment, event Pc history, trajectories around TCA, ML forecast |
| GET | `/api/objects`, `/api/objects/{id}`, `/api/objects/{id}/track` | catalog search, object detail, ground track |
| GET | `/api/positions` | current position of every object, for the globe |
| GET | `/api/ml/model-card` | ML study results |
| POST | `/api/ml/forecast` | forecast final risk from a sequence of CDMs |

## Limitations

- **Public data only.** TLEs and SGP4 have errors of about 1 km at epoch, growing by kilometres per day. Operators screen with precise ephemerides and owner/operator covariances, so these Pc values show how the method works and are not for operational decisions.
- **Catalog coverage.** The catalog covers active satellites and four debris clouds, about 19.6k objects. CelesTrak's GP groups do not include the whole ~30k public catalog, and the Space-Track full catalog needs an account.
- **The covariance model is parametric.** It is calibrated from TLE-to-TLE consistency, which underestimates true error, because consecutive TLEs share fitting data.
- **The Pc is 2-D (short encounter).** It assumes linear relative motion through the encounter. Slow, long encounters (|Δv| below a few hundred m/s) need a 3-D Pc method; the co-orbital cut removes the worst of these.
- **Small ML dataset.** The ML conclusions rest on 66 positive training events; see the confidence intervals.

## Project layout

```
orbitml/
  catalog/       CelesTrak client, OMM → SGP4, SATCAT merge, hard-body radius
  propagation.py vectorised SGP4, RTN basis, TEME → geodetic
  screening.py   KD-tree sweep, linear TCA prefilter, Newton refinement
  risk/          covariance model, Foster Pc, Alfano max Pc, tiers
  assessment.py  per-encounter geometry and Pc
  pipeline.py    ingest → run → persist, event tracking across runs
  calibration.py covariance fit from element-set history
  ml/            ESA CAC dataset, features, metric, gate + EM, GRU, live service
  api/           FastAPI app and schemas
  cli.py         `orbitml` command
frontend/        React + three.js dashboard
tests/           physics, screening, Pc, ML and API tests with a recorded catalog fixture
```
