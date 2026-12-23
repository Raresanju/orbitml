# orbitml — satellite conjunction screening and collision risk

orbitml checks every pair of tracked objects in a ~20,000-object public catalog for close approaches over the next 72 hours. It computes a collision probability for each close approach, tracks events across runs, and shows the results in a web dashboard. The dashboard has a live 3-D view of every object, encounter-plane plots and Pc history.

![The live view: every tracked object propagated in the browser, the ISS with its orbit and visibility footprint, and the next close approaches](docs/images/live.jpg)

On top of that screening engine it runs three kinds of what-if analysis. **Congestion scenarios** add a hypothetical mega-constellation and measure the extra risk. **Breakup simulations** use the NASA Standard Breakup Model to ask what happens if a conjunction actually collides. The **avoidance-manoeuvre planner** finds the smallest burn that makes an event safe, then checks the new orbit against the catalog. A separate machine-learning study uses the ESA Collision Avoidance Challenge data to ask whether a model can forecast a conjunction's final risk better than the latest estimate.

```
19,635 objects · 72 h horizon · 769 M coarse pair checks · 131,800 encounters < 5 km · 4.6 min on a laptop CPU
```

## Contents

- [What it does](#what-it-does)
- [Live 3-D view](#live-3-d-view)
- [Architecture](#architecture)
- [How the physics works](#how-the-physics-works)
- [Validation](#validation)
- [What-if analyses: the questions it answers](#what-if-analyses-the-questions-it-answers)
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
5. **Answers what-if questions.** Constellation scenarios and size sweeps, breakup simulation, avoidance-manoeuvre planning and spatial density. These run as background analyses whose results are stored in the database.
6. **Serves** it all through a FastAPI backend and a React + three.js dashboard, which opens on a live 3-D view of the whole catalog.

## Live 3-D view

The dashboard opens on the sky as it is right now. Every catalogued object moves in real time, and the ISS and Tiangong are labelled. You can also replay or fast-forward any moment of the screening window, or play back the simulations.

| | |
|---|---|
| ![Riding along with the ISS](docs/images/live-iss.jpg) | ![A conjunction replayed: the two orbits and the live separation](docs/images/live-conjunction.jpg) |
| **Ride along with the ISS.** A model of the station is flown in its real attitude, local vertical/local horizontal, and its arrays turn to face the Sun. The model is shown 60× actual size. The panel shows live altitude, speed, position and sunlight, and lists the station's own close approaches. | **Replay a conjunction.** Pick any screened close approach and the clock jumps to 90 s before TCA. A line joins the two objects and shows their separation closing at, here, 15.4 km/s. |
| ![A breakup's debris cloud 39 minutes after impact](docs/images/live-breakup.jpg) | ![A hypothetical 20,000-satellite shell at 550 km](docs/images/live-constellation.jpg) |
| **Play back a breakup.** The two objects converge, there is a flash, and their catalog entries disappear. Then the 711 NASA-model fragments stream apart along the orbit, glowing hot at first and cooling to orange. | **See a scenario.** A what-if mega-constellation (green) is shown against everything already in orbit, with its risk numbers alongside. |

How it works:

- **Same SGP4 as the backend.** The API sends mean elements exported from the backend's own SGP4 models (`/api/live/catalog`). The browser propagates them with [satellite.js](https://github.com/shashwatak/satellite-js), the same WGS-72 SGP4. For all 19,634 objects, the browser's positions match the backend's to within the API's 0.1 km rounding (largest difference 88 m), and a test guards the export. Breakup fragments and constellation shells are rebuilt from the stored analysis (same random seed), so the replay shows exactly the objects that were screened.
- **Smooth at any speed.** A Web Worker propagates all ~20k objects (40k with a scenario loaded) as fast as it can. Each frame, the GPU extrapolates the latest states to the frame time with `p + v·dt + ½·a·dt²`, using two-body gravity, so motion is smooth from 1× to 1800×.
- **Physically lit.** The NASA Blue Marble and Black Marble textures are shaded by the true Sun direction at the simulated time, with a soft terminator, city lights on the night side, ocean glint and atmospheric scattering that turns red at dusk. Objects in Earth's shadow, using a cylindrical shadow model, are drawn dim. Earth turns by GMST under an inertial (TEME) frame, so orbits stay fixed ellipses.
- **Links you can share.** `/?follow=iss`, `/?object=25544`, `/?conjunction=963`, `/?sim=6&t=2026-12-21T14:38:00Z&speed=60`.

Controls: drag to orbit, scroll to zoom, click any dot to select it. Keys: <kbd>Space</kbd> play/pause, <kbd>L</kbd> back to live, <kbd>F</kbd> follow the selection, <kbd>Esc</kbd> release, <kbd>/</kbd> search, <kbd>,</kbd> <kbd>.</kbd> speed.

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
| Frontend | React 19, TypeScript, Vite, three.js with custom GLSL shaders and bloom, satellite.js SGP4 in a Web Worker, hand-written SVG charts |
| Ops | uv, ruff, pytest, GitHub Actions, multi-stage Docker, docker-compose with a 6-hourly screener |

## How the physics works

**Screening without missing events.** Sampling positions every 60 s and checking which pairs are close at each sample misses fast crossings. At 15 km/s, two objects move 900 km between samples. Instead, at each step the KD-tree returns every pair within

  R = D + v_max · Δt / 2  (D = 5 km threshold, v_max = 16 km/s)

which guarantees that any approach closer than D during the interval is captured. For each candidate pair, the linear closest approach within the interval is computed. A pair is kept if it comes within D plus a curvature margin. That margin is ½·(3μ/r³)·R·Δt², the worst-case difference in gravity-gradient acceleration, which is about 3.8 km at Δt = 60 s. Newton iteration on g(t) = Δr·Δv, using SGP4 itself, then refines the TCA. Co-orbital pairs, such as formation flyers and docked vehicles, move at less than 50 m/s relative to each other and are skipped, because they have no well-defined single encounter.

**Collision probability.** At TCA, the relative position and the combined covariance are projected onto the plane perpendicular to the relative velocity. Pc is the integral of that 2-D Gaussian over a disc whose radius is the combined hard-body radius. The radius comes from the radar cross-section in SATCAT, with a per-type default when it is missing. The integral is reduced to one dimension using the conditional normal and evaluated with 96-point Gauss–Legendre quadrature, where x = HBR·sin θ. The code also computes the Alfano maximum Pc over covariance scaling and flags *dilution*: when the uncertainty is so large that a lower Pc does not mean the event is safer.

**Covariance.** Two-line element sets (TLEs) carry no covariance, so each object gets a parametric error model in the RTN frame: σ = σ₀ + rate × age of element set, per orbital regime (LEO, MEO, HEO, GEO). The defaults are order-of-magnitude values from the literature. `orbitml calibrate` fits them from the system's own element-set history. It propagates older element sets to the epochs of newer ones, takes robust (MAD) residuals per RTN axis, and fits σ₀ and the growth rate with non-negative least squares.

Tiers: **red** Pc ≥ 1e-4 (the usual manoeuvre threshold), **amber** Pc ≥ 1e-6, otherwise **green**.

## Validation

The test suite has 52 tests. CI runs them on every push. They use a recorded 43-object catalog sample, which includes the ISS, so no network is needed.

| Check | Result |
|---|---|
| Screening vs brute force (2 s grid + 2 ms local refinement), 3 h window | every encounter found, none spurious; TCA within 0.01 s, miss distance within 1 m |
| TCA is a stationary point of range | normalised Δr·Δv < 1e-3 at every refined TCA |
| Step invariance | 60 s and 120 s steps find the same encounters |
| Pc vs closed form (centred isotropic case, `1 − exp(−R²/2σ²)`) | relative error < 1e-10 |
| Pc vs `scipy.integrate.dblquad` (offset, correlated covariance) | relative error < 1e-8 |
| Pc small-radius limit (πR²·pdf at the miss vector) | relative error < 1e-4 |
| Alfano max Pc and dilution | max Pc ≥ Pc; an inflated covariance is flagged as diluted |
| Focus screening (new objects vs catalog) | identical to the full screen restricted to pairs that involve the focus set; cross-only mode drops pairs inside it |
| State → SGP4 mean-element fit | reproduces the input state to < 1 m at epoch; stays within 0.5 km of the original orbit after 6 h |
| Clohessy–Wiltshire manoeuvre model vs exact two-body integration | < 2 % error, 10 cm/s burn, 3 h later |
| NASA breakup model | catastrophic threshold, fragment count formula, A/m and ejection-speed ranges, isotropy |
| Manoeuvre planner on the fixture's worst event | recommended burn brings Pc to within 2× of the target in the re-screened trajectory |
| API | full ingest → screen → query cycle against a temporary database |

Full-catalog performance on a laptop CPU, run on 2026-12-21:

| Horizon | Steps | Coarse pairs | Encounters < 5 km | Red / amber | Wall time |
|---|---|---|---|---|---|
| 24 h | 1,441 | — | 35,381 | 1 / 1,722 | 92 s |
| 72 h | 4,321 | 769 M | 131,800 | 1 / 23,891 | 279 s |

The amber count grows with the horizon because propagated covariance grows: the Pc of a 3-day-out encounter is dominated by uncertainty, and the dilution flag shows this.

## What-if analyses: the questions it answers

The screening engine is reused for four analyses. Each one runs in the background (`orbitml analyze …` or the dashboard), stores its result in the database, and appears on the dashboard's **Findings** page. All of them use one risk unit, the **expected number of collisions**: the sum of Pc over encounters. Unlike a count above a threshold, it adds up across events and compares directly between today's catalog and a what-if scenario. "Unmitigated" means *if nobody manoeuvred*.

Results below are from the live catalog on 2026-12-21 (19,635 objects, 72 h baseline run).

| Question | Answer |
|---|---|
| **Is the risk real?** | 43,900 close approaches under 5 km per day, 2,090 under 1 km, and 264 per day above Pc 1e-5. Unmitigated, that is ≈ 11.9 expected collisions per year among tracked objects. 9.1 of those are between satellites of the same constellation, which their operator coordinates; payload–debris pairs, where only one side can move, add 0.08 per year. Collisions are rare because operators dodge, not because space is empty. |
| **Where is LEO crowded?** | The densest 10 km band is 460–470 km, with ≈ 3,100 objects in it at any moment. Payloads dominate below 600 km; debris dominates 750–1,000 km (1,527 debris vs 493 payloads). |
| **What would a 20,000-satellite shell add?** (550 km, 53°, 100 planes) | 18,400 close approaches per day with existing objects (42 % of today's whole catalog), 794 per day above Pc 1e-5 (3× today) and ≈ 11.8 expected collisions per year with existing objects. That roughly **doubles** today's unmitigated rate. 379 existing objects come within 5 km of it. Its own satellites cross 2.4 million times a day within 5 km but never within 1 km: Walker phasing sets those distances, and they are reported separately, not as risk. |
| **Does risk grow faster than N?** (sweep, N = 1,250 … 40,000 at 550 km) | Against existing objects, no: risk is **linear** in N (fitted exponent 0.98 for close approaches, 1.00 for expected collisions). That is ≈ 0.6 unmitigated expected collisions per year per 1,000 satellites, and 1,378 manoeuvre decisions per day at 40,000. Inside the constellation, no power law fits: two of the six designs (1,250 and 5,000 satellites) have **zero** internal passes under 5 km, while the others have 75 k to 4.2 M per day. All of them have none under 1 km. The choice of planes and phasing matters more than the size. |
| **What if the riskiest conjunction collides?** (RASSVET-3 38 × 2026-281D, 15.4 km/s, 333 km) | Catastrophic (E* ≈ 1.2×10⁵ J/g, threshold 40). 912 fragments ≥ 10 cm, of which 711 stay in orbit and 201 re-enter at once. In 24 h they pass within 5 km of **857 working satellites** (2,400 approaches per day, 410 under 1 km). The cloud alone adds +23 % to the whole catalog's unmitigated collision rate, and **≈ 34×** the risk that all existing catalogued debris poses to payloads. |
| **Can it be avoided, and at what cost?** | 15.7 cm/s along-track, 5.3 h before TCA, ≈ 5 g of propellant for a 500 kg satellite with electric propulsion. Pc drops from 1.0e-4 to 9.2e-7. Re-screening the new orbit against 1,751 objects in its altitude band finds no new risky conjunction. The encounter is nearly head-on, so along-track drift alone does nothing; the burn works through the radial offset it creates half an orbit later. The trade curve shows this. |

**How each analysis works**

- **Congestion scenarios.** A Walker-delta shell (T/P/F) of SGP4 satellites is merged into the catalog and screened in *focus* mode: only pairs involving a new satellite, using a KD-tree query of the new satellites against all objects. New satellites get the catalog's median element-set age, so they are tracked no better than anything else. The size sweep repeats this for N = 1,250 … 40,000 and fits power laws.
- **Breakups.** The NASA Standard Breakup Model (Johnson et al., 2001) gives the fragment count N(>L) = 0.1 M^0.75 L^-1.71, the bimodal area-to-mass distribution and log-normal ejection speeds. Each fragment becomes an SGP4 object: osculating → mean elements by fixed-point iteration (position error < 1 mm at epoch, ≈ 10 m after 24 h), with B* from its area-to-mass ratio. The cloud is screened against the catalog, cross pairs only. The model predicts ≈ 1,210 fragments for Iridium 33 / Cosmos 2251, its published figure (≈ 2,000 were catalogued).
- **Avoidance manoeuvres.** Clohessy–Wiltshire relative motion gives the encounter-plane displacement per unit Δv for any burn time and direction. This is tested against exact two-body integration to within 2 % over 3 h. A bisection finds the smallest Δv reaching the target Pc at every lead time. The chosen burn is applied to the SGP4 trajectory, and the manoeuvred orbit is screened against every object whose apogee/perigee band overlaps it, before and after the burn.
- **Spatial density.** Every object is sampled at 48 random times over a day and binned by altitude, giving time-averaged residence per 10 km shell.

Caveats: public-data uncertainty everywhere; fragments are assumed tracked from the moment of breakup, though in reality it takes days to weeks; 24 h windows understate long-term exposure as a fragment cloud spreads into a shell; the breakup model does not conserve mass exactly.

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

If port 8000 is taken, run `orbitml serve --port 8001` and start the dashboard with `ORBITML_API=http://127.0.0.1:8001 npm run dev`.

What-if analyses:

```bash
uv run orbitml analyze density
uv run orbitml analyze constellation --sats 20000 --alt 550 --inc 53 --hours 24   # ~30 min
uv run orbitml analyze sweep --hours 12                                          # N = 1,250 … 40,000
uv run orbitml analyze breakup --conjunction ID                                  # ~1 min
uv run orbitml analyze maneuver --conjunction ID                                 # seconds
```

Other commands: `orbitml prune --keep-runs N`, `orbitml calibrate`, which needs a few days of ingests to build element-set history, and `orbitml cac prepare|train`.

**Docker:** `docker compose up --build` builds the frontend into the API image and serves both on port 8000. It also starts a screener that ingests and runs a 72 h screen every 6 hours. Data lives in a named volume.

Configuration is done with environment variables: `ORBITML_DATA_DIR`, `ORBITML_DATABASE_URL`, `ORBITML_CORS_ORIGINS`, `ORBITML_STATIC_DIR`.

```bash
uv run pytest        # 53 tests, ~4 s, offline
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
| GET | `/api/risk-summary` | today's catalog-vs-catalog risk per day, with a breakdown by object type and by same-constellation pairs |
| POST | `/api/analyses/{constellation,sweep,breakup,maneuver,density}` | queue a what-if analysis (202; 409 if three are already pending) |
| GET | `/api/analyses`, `/api/analyses/{id}`, `/api/analyses/latest/{kind}` | list, poll and fetch analysis results |
| GET | `/api/live/catalog` | mean elements of every object, for in-browser SGP4 (about 0.8 MB gzipped) |
| GET | `/api/live/analyses/{id}` | element sets of a breakup's fragment cloud or a scenario's constellation shell |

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
  synthetic.py   synthetic SGP4 objects: elements or state → mean elements
  analysis/      constellation scenarios and sweeps, NASA breakup model, CW manoeuvre
                 planner with re-screening, spatial density, shared risk summaries
  ml/            ESA CAC dataset, features, metric, gate + EM, GRU, live service
  live.py        element export for the live view; rebuilds fragment clouds and shells
  api/           FastAPI app and schemas
  cli.py         `orbitml` command
frontend/        React + three.js dashboard
  src/live/      3-D scene engine, GLSL shaders, SGP4 worker, ISS model
tests/           physics, screening, Pc, ML and API tests with a recorded catalog fixture
```

## Credits

Earth imagery: NASA Blue Marble and Earth at Night (public domain), by way of the example assets of [three-globe](https://github.com/vasturiano/three-globe) (MIT). See `frontend/public/textures/CREDITS.md`. Orbit data: [CelesTrak](https://celestrak.org).
