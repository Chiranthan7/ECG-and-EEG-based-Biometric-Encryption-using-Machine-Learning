"""Command-line interface: ``ecgauth <command>`` (or ``python -m ecgauth <command>``)."""

from __future__ import annotations

import argparse
import os
import sys
import warnings


def _cmd_download(a):
    from .data.physionet import download_ecgid, download_eegmmidb_baseline

    if a.what in ("ecgid", "all"):
        print(download_ecgid(a.dest_ecgid))
    if a.what in ("eeg-reference", "all"):
        print(download_eegmmidb_baseline(a.dest_eeg, range(1, a.eeg_subjects + 1)))
    if a.what in ("eeg-heldout", "all"):        # subjects never used for calibration (realism validation)
        print(download_eegmmidb_baseline(a.dest_eeg, range(31, 61)))
    if a.what in ("slpdb", "all"):              # real paired ECG + EEG, sleep (Track D1)
        from .data.slpdb import download_slpdb

        print(download_slpdb(a.dest_slpdb))
    if a.what in ("eegmat", "all"):             # real paired ECG + EEG, awake (Track D2)
        from .data.eegmat import download_eegmat

        print(download_eegmat(a.dest_eegmat))


def _cmd_calibrate(a):
    from .synthetic_eeg.calibration import calibrate, estimate_generator_correction
    from .utils.io import write_json

    st = calibrate(a.reference)
    for state in st["states"]:
        st = estimate_generator_correction(st, state)
    write_json(a.out, st)
    print(f"wrote {a.out}")


def _cmd_generate(a):
    from .synthetic_eeg.generator import GeneratorConfig, SyntheticEEGGenerator, export_dataset

    cfg = GeneratorConfig.scenario(a.scenario, duration_s=a.duration, fs=a.fs, noise_scale=a.noise_scale,
                                   artefact_scale=a.artefact_scale)
    if a.identity_strength is not None:
        cfg.identity_strength = a.identity_strength
    recs, labels = SyntheticEEGGenerator(cfg, a.seed).generate_dataset(a.subjects, a.sessions, a.recordings)
    print(f"wrote {len(recs)} recordings to {export_dataset(recs, labels, cfg, a.seed, a.out)}")


def _cmd_validate(a):
    from .synthetic_eeg.validation import validate
    from .utils.io import write_json

    write_json(a.out, validate(a.subjects, a.sessions, a.seed))
    print(f"wrote {a.out}")


def _cmd_experiments(a):
    from .experiments.run import run_from_config

    run_from_config(a.config, a.out, tuple(a.stages.split(",")) if a.stages else None)


def _cmd_stage2(a):
    from .experiments.data import build_ecg_corpus
    from .utils.io import write_json

    corpus = build_ecg_corpus(a.ecgid, ("waveform",), a.cache_dir)
    seeds = tuple(int(x) for x in a.seeds.split(","))
    if a.study in ("enrollment", "all"):
        from .experiments.enrollment import run_enrollment_study

        write_json(f"{a.out}/enrollment.json", run_enrollment_study(corpus, a.splits, seeds[0]))
        print(f"wrote {a.out}/enrollment.json")
    if a.study in ("scoring", "all"):
        from .experiments.scoring_profiles import run_scoring_study

        write_json(f"{a.out}/scoring.json", run_scoring_study(corpus, a.splits, seeds, n_jobs=a.jobs))
        print(f"wrote {a.out}/scoring.json")
    if a.study in ("multiseed", "all"):
        from .experiments.stage2 import run_stage2

        run_stage2(corpus, f"{a.out}/stage2.json", a.splits, seeds, a.jobs)
        print(f"wrote {a.out}/stage2.json")


def _cmd_paired(a):
    from .experiments.paired_real import run_eegmat, run_paired_real
    from .utils.io import write_json

    res = {}
    if a.dataset in ("slpdb", "all"):
        res["D1_slpdb"] = run_paired_real(a.slpdb_root)
    if a.dataset in ("eegmat", "all"):
        res["D2_eegmat"] = run_eegmat(a.eegmat_root)
    write_json(a.out, res)
    print(f"wrote {a.out}")


def _cmd_validate_heldout(a):
    from .synthetic_eeg.realism import run_realism
    from .utils.io import write_json

    write_json(a.out, run_realism(a.reference, a.seed))
    print(f"wrote {a.out}")


def _cmd_security(a):
    from .security.evaluation import run_security_evaluation

    run_security_evaluation(a.ecgid, a.out, a.artifacts)


def _cmd_figures(a):
    from .reporting.figures import make_all

    make_all(a.results, a.out, a.ecgid)


def _cmd_report(a):
    from pathlib import Path

    from .reporting import report_stage2
    from .reporting.report import write

    print(write(a.results, a.out))
    print(report_stage2.write(a.results, Path(a.out).with_name("results_stage2.md")))


def _cmd_diagram(a):
    from .reporting.diagrams import draw

    print(draw(a.out))


def _cmd_artifacts(a):
    from .application.artifacts import build

    build(a.ecgid, a.out, a.demo, a.feature_set, a.ecg_verifier, a.eeg_verifier, a.scenario, a.seed)


def _cmd_app(a):
    from .application.ui import launch

    launch(a.artifacts, a.data_dir, a.host, a.port, a.share, os.environ.get("ECGAUTH_VAULT_PASSPHRASE"), a.profile)


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)
    p = argparse.ArgumentParser(prog="ecgauth", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download PhysioNet data (checksum-verified)")
    d.add_argument("what", choices=["ecgid", "eeg-reference", "eeg-heldout", "slpdb", "eegmat", "all"])
    d.add_argument("--dest-slpdb", default="data/raw/slpdb")
    d.add_argument("--dest-eegmat", default="data/raw/eegmat")
    d.add_argument("--dest-ecgid", default="data/raw/ecgiddb")
    d.add_argument("--dest-eeg", default="data/raw/eegmmidb")
    d.add_argument("--eeg-subjects", type=int, default=30)
    d.set_defaults(fn=_cmd_download)

    c = sub.add_parser("calibrate-eeg", help="re-derive generator reference statistics from real EEG")
    c.add_argument("--reference", default="data/raw/eegmmidb")
    c.add_argument("--out", default="src/ecgauth/synthetic_eeg/reference_stats.json")
    c.set_defaults(fn=_cmd_calibrate)

    g = sub.add_parser("generate-eeg", help="generate a synthetic EEG dataset")
    g.add_argument("--scenario", default="C", choices=list("ABCD"))
    g.add_argument("--identity-strength", type=float, default=None, help="override the scenario's lambda")
    g.add_argument("--subjects", type=int, default=20)
    g.add_argument("--sessions", type=int, default=3)
    g.add_argument("--recordings", type=int, default=1)
    g.add_argument("--duration", type=float, default=40.0)
    g.add_argument("--fs", type=float, default=160.0)
    g.add_argument("--noise-scale", type=float, default=1.0)
    g.add_argument("--artefact-scale", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="data/generated/eeg")
    g.set_defaults(fn=_cmd_generate)

    v = sub.add_parser("validate-eeg", help="validate the generator (spectra, ICC, re-identification)")
    v.add_argument("--subjects", type=int, default=30)
    v.add_argument("--sessions", type=int, default=3)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--out", default="experiments/results/eeg_validation.json")
    v.set_defaults(fn=_cmd_validate)

    e = sub.add_parser("experiments", help="run experiments E1-E7")
    e.add_argument("--config", default="experiments/configs/full.yaml")
    e.add_argument("--out", default="experiments/results")
    e.add_argument("--stages", default=None, help="comma-separated subset, e.g. E1,E3")
    e.set_defaults(fn=_cmd_experiments)

    s2 = sub.add_parser("stage2", help="enrollment, attempt-scoring and multi-seed / identity-strength / control studies")
    s2.add_argument("study", choices=["enrollment", "scoring", "multiseed", "all"])
    s2.add_argument("--ecgid", default="data/raw/ecgiddb")
    s2.add_argument("--cache-dir", default=".cache")
    s2.add_argument("--splits", type=int, default=10)
    s2.add_argument("--seeds", default="0,1,2,3,4")
    s2.add_argument("--jobs", type=int, default=4)
    s2.add_argument("--out", default="experiments/results")
    s2.set_defaults(fn=_cmd_stage2)

    pr = sub.add_parser("paired-real", help="Track D: real paired ECG + EEG (slpdb: sleep; eegmat: awake)")
    pr.add_argument("dataset", nargs="?", default="all", choices=["slpdb", "eegmat", "all"])
    pr.add_argument("--slpdb-root", default="data/raw/slpdb")
    pr.add_argument("--eegmat-root", default="data/raw/eegmat")
    pr.add_argument("--out", default="experiments/results/paired_real.json")
    pr.set_defaults(fn=_cmd_paired)

    vh = sub.add_parser("validate-eeg-heldout", help="compare synthetic EEG with held-out real EEG (S031-S060)")
    vh.add_argument("--reference", default="data/raw/eegmmidb")
    vh.add_argument("--seed", type=int, default=0)
    vh.add_argument("--out", default="experiments/results/eeg_realism.json")
    vh.set_defaults(fn=_cmd_validate_heldout)

    s = sub.add_parser("security", help="security evaluation (replay detection, vault, manipulations)")
    s.add_argument("--ecgid", default="data/raw/ecgiddb")
    s.add_argument("--artifacts", default="artifacts/ecgauth_artifacts.joblib")
    s.add_argument("--out", default="experiments/results/security.json")
    s.set_defaults(fn=_cmd_security)

    f = sub.add_parser("figures", help="render figures from experiment results")
    f.add_argument("--results", default="experiments/results")
    f.add_argument("--out", default="docs/figures")
    f.add_argument("--ecgid", default="data/raw/ecgiddb")
    f.set_defaults(fn=_cmd_figures)

    rp = sub.add_parser("report", help="render docs/results.md from experiment results")
    rp.add_argument("--results", default="experiments/results")
    rp.add_argument("--out", default="docs/results.md")
    rp.set_defaults(fn=_cmd_report)

    dg = sub.add_parser("diagram", help="draw the architecture diagram")
    dg.add_argument("--out", default="docs/figures/architecture.png")
    dg.set_defaults(fn=_cmd_diagram)

    b = sub.add_parser("build-artifacts", help="fit background models for the app and export demo samples")
    b.add_argument("--ecgid", default="data/raw/ecgiddb")
    b.add_argument("--out", default="artifacts")
    b.add_argument("--demo", default="demo_samples")
    b.add_argument("--feature-set", default="waveform")
    b.add_argument("--ecg-verifier", default="lda")
    b.add_argument("--eeg-verifier", default="lda")
    b.add_argument("--scenario", default="C", choices=list("ABCD"))
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(fn=_cmd_artifacts)

    ap = sub.add_parser("app", help="launch the local Gradio demo")
    ap.add_argument("--artifacts", default="artifacts/ecgauth_artifacts.joblib")
    ap.add_argument("--data-dir", default="app_data")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a PUBLIC Gradio link (uploads are biometric data!)")
    ap.add_argument("--profile", choices=["standard", "hardened"], default="standard",
                    help="security profile (see docs/security_profiles.md); fixed for the whole session")
    ap.set_defaults(fn=_cmd_app)

    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
