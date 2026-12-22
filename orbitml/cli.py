"""Command line entry point: ``orbitml <command>`` (or ``uv run orbitml <command>``)."""

from __future__ import annotations

import argparse
import logging
import sys

from orbitml.config import get_settings


def _cmd_ingest(args) -> None:
    from orbitml.db import session_factory
    from orbitml.pipeline import ingest_catalog

    settings = get_settings()
    with session_factory(settings.resolved_database_url)() as session:
        catalog, snap = ingest_catalog(session, settings, force=args.force)
    print(f"snapshot {snap}: {len(catalog)} objects")


def _cmd_screen(args) -> None:
    from orbitml.db import ScreeningRun, session_factory
    from orbitml.pipeline import create_run, execute_run
    from orbitml.screening import ScreeningConfig

    settings = get_settings()
    factory = session_factory(settings.resolved_database_url)
    cfg = ScreeningConfig(horizon_hours=args.hours, step_s=args.step, threshold_km=args.threshold)
    with factory() as session:
        run_id = create_run(session, cfg)
    execute_run(run_id, factory, settings)
    with factory() as session:
        run = session.get(ScreeningRun, run_id)
        print(f"run {run.id}: {run.status}; {run.n_encounters} encounters, "
              f"{run.n_persisted} stored; tiers={run.stats and run.stats.get('tiers')}")
        if run.status != "succeeded":
            print(run.error, file=sys.stderr)
            sys.exit(1)


def _cmd_prune(args) -> None:
    from orbitml.db import session_factory
    from orbitml.pipeline import prune

    settings = get_settings()
    with session_factory(settings.resolved_database_url)() as session:
        print(f"deleted {prune(session, args.keep_runs)} old assessments")


def _cmd_calibrate(args) -> None:
    from orbitml.calibration import calibrate_from_history
    from orbitml.db import session_factory

    settings = get_settings()
    with session_factory(settings.resolved_database_url)() as session:
        report = calibrate_from_history(session, settings, min_samples=args.min_samples)
    print(report)


def _cmd_serve(args) -> None:
    import uvicorn

    uvicorn.run("orbitml.api.app:app", host=args.host, port=args.port, reload=args.reload)


def _cmd_cac(args) -> None:
    from orbitml.ml import cac

    if args.action == "prepare":
        print(cac.prepare_dataset(get_settings(), keep_zip=args.keep_zip))
    elif args.action == "train":
        print(cac.train_and_evaluate(get_settings(), deep=args.deep))


def _cmd_analyze(args) -> None:
    import json

    from orbitml.analysis.service import create_analysis, execute_analysis
    from orbitml.db import Analysis, session_factory

    settings = get_settings()
    factory = session_factory(settings.resolved_database_url)
    if args.kind == "constellation":
        params = {"horizon_hours": args.hours, "shells": [{
            "n_sats": args.sats, "altitude_km": args.alt, "inclination_deg": args.inc,
            "planes": args.planes or max(1, round((args.sats / 2) ** 0.5)),
            "altitude_spread_km": args.spread, "hbr_m": args.hbr, "name": args.name}]}
        title = f"{args.sats:,} satellites at {args.alt:g} km, {args.inc:g} deg"
    elif args.kind == "sweep":
        params = {"n_values": args.sizes, "altitude_km": args.alt, "inclination_deg": args.inc,
                  "horizon_hours": args.hours}
        title = f"Size sweep at {args.alt:g} km: {', '.join(map(str, args.sizes))}"
    elif args.kind in ("breakup", "maneuver"):
        if args.conjunction is None:
            raise SystemExit("--conjunction ID is required (see /api/conjunctions)")
        params = {"conjunction_id": args.conjunction, "horizon_hours": args.hours}
        title = f"{args.kind.capitalize()} for conjunction {args.conjunction}"
    else:
        params, title = {}, "Catalog spatial density"
    with factory() as session:
        analysis_id = create_analysis(session, args.kind, params, title)
    execute_analysis(analysis_id, factory, settings)
    with factory() as session:
        row = session.get(Analysis, analysis_id)
        print(f"analysis {row.id} ({row.kind}): {row.status}")
        if row.status != "succeeded":
            print(row.error, file=sys.stderr)
            sys.exit(1)
        print(json.dumps(row.summary, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="orbitml", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="download the catalog and store a snapshot")
    p.add_argument("--force", action="store_true", help="ignore the 2 h CelesTrak cache")
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("screen", help="ingest the catalog and run a screening job")
    p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--step", type=float, default=60.0, help="coarse grid step in seconds")
    p.add_argument("--threshold", type=float, default=5.0, help="miss-distance threshold, km")
    p.set_defaults(func=_cmd_screen)

    p = sub.add_parser("prune", help="drop assessments of old runs")
    p.add_argument("--keep-runs", type=int, default=14)
    p.set_defaults(func=_cmd_prune)

    p = sub.add_parser("calibrate", help="fit the TLE error model from stored element-set history")
    p.add_argument("--min-samples", type=int, default=200)
    p.set_defaults(func=_cmd_calibrate)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("cac", help="ESA Collision Avoidance Challenge: data prep and training")
    p.add_argument("action", choices=["prepare", "train"])
    p.add_argument("--keep-zip", action="store_true")
    p.add_argument("--deep", action="store_true", help="also train the GRU sequence model")
    p.set_defaults(func=_cmd_cac)

    p = sub.add_parser("analyze", help="what-if studies: constellation, sweep, breakup, "
                                       "maneuver, density")
    p.add_argument("kind", choices=["constellation", "sweep", "breakup", "maneuver", "density"])
    p.add_argument("--sats", type=int, default=20_000)
    p.add_argument("--alt", type=float, default=550.0, help="shell altitude, km")
    p.add_argument("--inc", type=float, default=53.0, help="inclination, deg")
    p.add_argument("--planes", type=int, default=0, help="orbital planes (default sqrt(N/2))")
    p.add_argument("--spread", type=float, default=0.0, help="altitude spread across planes, km")
    p.add_argument("--hbr", type=float, default=5.0, help="hard-body radius of new satellites, m")
    p.add_argument("--name", default="shell")
    p.add_argument("--sizes", type=int, nargs="+",
                   default=[1250, 2500, 5000, 10000, 20000, 40000])
    p.add_argument("--hours", type=float, default=24.0, help="screening window")
    p.add_argument("--conjunction", type=int, help="conjunction id for breakup / maneuver")
    p.set_defaults(func=_cmd_analyze)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
