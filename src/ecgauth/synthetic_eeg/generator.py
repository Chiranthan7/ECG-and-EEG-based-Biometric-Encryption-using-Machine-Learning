"""Configurable, reproducible, subject-specific synthetic multichannel EEG.

Signal model (per recording, C channels, sampling rate fs)
----------------------------------------------------------
1. **Spectral targets.** For channel c the PSD is an aperiodic component plus
   Gaussian oscillatory peaks (theta, alpha, beta, gamma), parameterised like the
   specparam/FOOOF model::

       log10 P_ap,c(f) = offset_c - chi * log10 f
       P_c(f) = P_ap,c(f) * (1 + sum_b (10^(g_b,c / 10) - 1) * exp(-(f - f_b)^2 / (2 w_b^2)))

   so ``g_b,c`` is the peak height in dB above the aperiodic background.
2. **Correlated channels (volume conduction).** Fourier coefficients are drawn as
   ``X_c(f) = sqrt(P_c(f) fs N / 2) * (L w(f))_c`` with ``w`` i.i.d. complex Gaussian and
   ``L`` the Cholesky factor of ``R_ij = exp(-d_ij / l)`` (inter-electrode distance d).
   Each channel then has exactly its target PSD in expectation and channel coherence R.
3. **Temporal variation.** Aperiodic and each oscillatory band are synthesised
   separately; alpha and beta are multiplied by slowly varying log-normal envelopes
   (waxing and waning rhythms, normalised to unit mean power).
4. **Recording disturbances.** Per-channel gain (electrode impedance), white sensor noise,
   50 Hz mains interference, slow electrode drift, eye blinks (frontal, decaying with
   distance from the eyes), muscle (EMG) bursts (20-70 Hz, frontal/occipital weighted)
   and electrode pops (step + exponential decay on one channel).

Hierarchy and identity strength
-------------------------------
``population -> subject -> session -> recording``. A subject parameter is
``mu + lambda * sigma_between * z`` with z ~ N(0, 1), where ``sigma_between`` is the
between-subject SD measured on real EEG (``reference_stats.json``). ``lambda`` is the
*identity strength*: 0 gives no stable subject information (all subjects share the
population parameters), 1 reproduces the between-subject spread of the real reference.
Session jitter (``sigma_within``, from half-recording variability of the real data) is
independent of lambda, so lambda alone moves the identity-to-noise ratio.

Shortcut prevention
-------------------
All disturbance parameters are drawn from the *same* population distributions for every
subject; recordings get random UUIDs; every recording is generated from its own RNG
stream derived from (seed, subject, session, recording); labels live in a separate
table. Durations and sampling rates are identical for all subjects.

The output is a simulation calibrated to summary statistics of real EEG. It is **not**
equivalent to human EEG and must not be presented as such.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend

from ..utils.io import read_json, write_json
from ..utils.seeding import child_rng
from . import montage

SCENARIOS = {"A": 0.0, "B": 0.25, "C": 0.5, "D": 1.0}
SCENARIO_LABELS = {"A": "no identity", "B": "weak identity", "C": "moderate identity", "D": "strong identity"}


def reference_stats(state: str = "eyes_closed") -> dict:
    path = resources.files("ecgauth.synthetic_eeg") / "reference_stats.json"
    stats = read_json(path)
    if state not in stats["states"]:
        raise ValueError(f"state {state!r} not calibrated; available: {list(stats['states'])}")
    return stats["states"][state]


@dataclass
class GeneratorConfig:
    """All knobs of the generator. Defaults are calibrated (where stated) or documented assumptions."""

    fs: float = 160.0
    duration_s: float = 40.0
    channels: list[str] = field(default_factory=lambda: list(montage.CHANNELS))
    state: str = "eyes_closed"
    identity_strength: float = 0.5           # lambda; scenario C by default
    session_variability: float = 1.0         # x real within-recording SD (assumption: day-to-day ~ half-split)
    recording_variability: float = 0.35      # x real within-recording SD between recordings of one session
    noise_scale: float = 1.0                 # scales sensor noise, mains, drift
    sensor_noise_uv: float = 2.0             # white noise SD per channel (assumption)
    mains_hz: float = 50.0
    mains_uv_max: float = 3.0                # mains amplitude ~ U(0, max) per recording (assumption)
    drift_uv: float = 8.0                    # slow drift SD (assumption)
    channel_gain_db_sd: float = 1.0          # per-session electrode impedance gain (assumption)
    artefact_scale: float = 1.0              # scales all artefact rates
    blink_rate_per_min: float = 4.0          # eyes closed; eyes open ~15/min (assumption)
    blink_uv: tuple[float, float] = (60.0, 150.0)
    emg_rate_per_min: float = 2.0
    emg_uv: tuple[float, float] = (5.0, 20.0)
    pop_rate_per_min: float = 0.3
    pop_uv: tuple[float, float] = (20.0, 80.0)
    alpha_modulation: float = 0.35           # SD of log alpha envelope (assumption)
    beta_modulation: float = 0.25
    theta_freq: tuple[float, float] = (6.0, 0.7)    # mean, between-subject SD (assumption)
    beta_freq: tuple[float, float] = (20.0, 2.0)    # mean, between-subject SD (assumption)
    gamma_db: float = 0.5                    # small fixed gamma bump at 40 Hz, no identity (assumption)
    peak_width_hz: dict = field(default_factory=lambda: {"theta": 1.0, "alpha": 1.0, "beta": 3.0, "gamma": 4.0})

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> GeneratorConfig:
        d = dict(d)
        for k in ("blink_uv", "emg_uv", "pop_uv", "theta_freq", "beta_freq"):
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        return cls(**d)

    @classmethod
    def scenario(cls, name: str, **overrides) -> GeneratorConfig:
        if name not in SCENARIOS:
            raise ValueError(f"unknown scenario {name!r}; choose from {list(SCENARIOS)}")
        return cls(**{"identity_strength": SCENARIOS[name], **overrides})   # an explicit lambda overrides the scenario


@dataclass
class SubjectParams:
    """Stable, subject-specific parameters (what identity means in this simulation)."""

    iaf: float
    theta_f: float
    beta_f: float
    exponent: float
    offset: np.ndarray          # (C,) log10 uV^2/Hz at 1 Hz
    osc_db: dict                # band -> (C,) dB above aperiodic


@dataclass
class EEGRecording:
    data: np.ndarray            # (C, N) float32, microvolts
    fs: float
    ch_names: list[str]
    uid: str
    events: list[dict] = field(default_factory=list)   # artefact ground truth (for validation only)

    @property
    def duration_s(self) -> float:
        return self.data.shape[1] / self.fs


class SyntheticEEGGenerator:
    def __init__(self, config: GeneratorConfig | None = None, seed: int = 0):
        self.cfg = config or GeneratorConfig()
        self.seed = int(seed)
        self.ref = reference_stats(self.cfg.state)
        all_ch = montage.CHANNELS
        corr = self.ref.get("generator_correction_db", {})
        self._ch_idx = [all_ch.index(c) for c in self.cfg.channels]
        # estimator-matched correction: added to oscillatory targets so that the *measured*
        # peak heights (same Welch estimator as used on the real reference) match the reference
        self._osc_corr = {b: np.asarray(v)[self._ch_idx] for b, v in corr.items() if b != "offset"}
        self._offset_corr = np.asarray(corr["offset"])[self._ch_idx] if "offset" in corr else 0.0
        self._corr_chol = np.linalg.cholesky(
            np.exp(-montage.distance_matrix(self.cfg.channels) / self.ref["correlation"]["length_scale"])
            + 1e-9 * np.eye(len(self.cfg.channels)))
        eye_d = montage.eye_distance(self.cfg.channels)
        self._blink_w = np.exp(-(eye_d - eye_d.min()) / 0.35)
        self._emg_w = np.array([1.0 if c.startswith(("Fp", "F")) else 0.8 if c.startswith("O") else 0.4
                                for c in self.cfg.channels])

    # --------------------------------------------------------------- hierarchy
    def subject_params(self, subject: int) -> SubjectParams:
        rng = child_rng(self.seed, "subject", subject)
        lam = self.cfg.identity_strength
        r, ix = self.ref, self._ch_idx

        def draw(mean, sd, size=None):
            return np.asarray(mean) + lam * np.asarray(sd) * rng.standard_normal(size)

        offset = draw(r["offset"]["mean"], r["offset"]["between_sd"]) + \
            draw(np.asarray(r["offset"]["channel_pattern"])[ix], np.asarray(r["offset"]["channel_between_sd"])[ix], len(ix))
        osc = {}
        for b in ("theta", "alpha", "beta"):
            o = r["osc_db"][b]
            osc[b] = draw(np.asarray(o["channel_mean"])[ix], np.asarray(o["channel_between_sd"])[ix], len(ix)) + \
                lam * o["between_sd"] * rng.standard_normal()
        return SubjectParams(
            iaf=float(draw(r["iaf"]["mean"], r["iaf"]["between_sd"])),
            theta_f=float(draw(*self.cfg.theta_freq)), beta_f=float(draw(*self.cfg.beta_freq)),
            exponent=float(draw(r["exponent"]["mean"], r["exponent"]["between_sd"])),
            offset=offset, osc_db=osc)

    def _jitter(self, p: SubjectParams, rng: np.random.Generator, scale: float) -> SubjectParams:
        """Session- or recording-level variation around the subject parameters."""
        r = self.ref
        n = len(self._ch_idx)
        return SubjectParams(
            iaf=float(np.clip(p.iaf + scale * r["iaf"]["within_sd"] * rng.standard_normal(), 7.0, 13.5)),
            theta_f=float(np.clip(p.theta_f + scale * 0.3 * rng.standard_normal(), 4.0, 8.0)),
            beta_f=float(np.clip(p.beta_f + scale * 1.0 * rng.standard_normal(), 14.0, 28.0)),
            exponent=float(np.clip(p.exponent + scale * r["exponent"]["within_sd"] * rng.standard_normal(), 0.4, 2.8)),
            offset=p.offset + scale * r["offset"]["within_sd"] * rng.standard_normal(n),
            osc_db={b: v + scale * r["osc_db"][b]["within_sd"] * rng.standard_normal(n) for b, v in p.osc_db.items()})

    def session_params(self, subject: int, session: int) -> tuple[SubjectParams, np.ndarray]:
        rng = child_rng(self.seed, "session", subject, session)
        p = self._jitter(self.subject_params(subject), rng, self.cfg.session_variability)
        gain_db = self.cfg.channel_gain_db_sd * rng.standard_normal(len(self._ch_idx))
        return p, gain_db

    # --------------------------------------------------------------- synthesis
    def _band_psds(self, p: SubjectParams, f: np.ndarray) -> dict[str, np.ndarray]:
        lf = np.log10(np.maximum(f, 1.0))
        ap = 10 ** ((p.offset + self._offset_corr)[:, None] - p.exponent * lf[None, :])   # (C, F)
        ap[:, f < 0.5] = 0.0
        w = self.cfg.peak_width_hz
        out = {"aperiodic": ap}
        centres = {"theta": p.theta_f, "alpha": p.iaf, "beta": p.beta_f, "gamma": 40.0}
        for b, fc in centres.items():
            g = p.osc_db[b] + self._osc_corr.get(b, 0.0) if b != "gamma" else np.full(len(self._ch_idx), self.cfg.gamma_db)
            shape = np.exp(-((f - fc) ** 2) / (2 * w[b] ** 2))
            out[b] = ap * (10 ** (np.maximum(g, 0.0)[:, None] / 10) - 1.0) * shape[None, :]
        return out

    def _correlated_noise(self, psd: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        c, nf = psd.shape
        w = (rng.standard_normal((c, nf)) + 1j * rng.standard_normal((c, nf))) / np.sqrt(2)
        z = self._corr_chol @ w
        amp = np.sqrt(psd * self.cfg.fs * n / 2.0)
        return np.fft.irfft(amp * z, n=n, axis=1)

    def _envelope(self, n: int, sd: float, rng: np.random.Generator, cutoff_hz: float = 0.3) -> np.ndarray:
        f = np.fft.rfftfreq(n, 1 / self.cfg.fs)
        spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * (f <= cutoff_hz) * (f > 0)
        s = np.fft.irfft(spec, n=n)
        s = s / (s.std() + 1e-12) * sd
        e = np.exp(s)
        return e / np.sqrt(np.mean(e**2))

    def _artefacts(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
        cfg, fs = self.cfg, self.cfg.fs
        c = len(self._ch_idx)
        x = np.zeros((c, n))
        events: list[dict] = []
        minutes = n / fs / 60
        t = np.arange(n) / fs
        for _ in range(rng.poisson(cfg.blink_rate_per_min * cfg.artefact_scale * minutes)):
            t0, amp = rng.uniform(0, n / fs), rng.uniform(*cfg.blink_uv)
            rise, fall = rng.uniform(0.03, 0.06), rng.uniform(0.08, 0.14)
            shape = np.where(t < t0, np.exp(-((t - t0) ** 2) / (2 * rise**2)), np.exp(-((t - t0) ** 2) / (2 * fall**2)))
            x += amp * self._blink_w[:, None] * shape[None, :]
            events.append({"type": "blink", "t": float(t0), "amp_uv": float(amp)})
        for _ in range(rng.poisson(cfg.emg_rate_per_min * cfg.artefact_scale * minutes)):
            dur, amp = rng.uniform(0.3, 1.5), rng.uniform(*cfg.emg_uv)
            i0 = int(rng.uniform(0, max(1, n - dur * fs)))
            m = int(dur * fs)
            f = np.fft.rfftfreq(m, 1 / fs)
            spec = (rng.standard_normal((c, len(f))) + 1j * rng.standard_normal((c, len(f)))) * ((f >= 20) & (f <= 70))
            burst = np.fft.irfft(spec, n=m, axis=1)
            burst = burst / (burst.std(axis=1, keepdims=True) + 1e-12) * amp * np.hanning(m)[None, :]
            x[:, i0:i0 + m] += self._emg_w[:, None] * burst[:, : max(0, min(m, n - i0))]
            events.append({"type": "emg", "t": float(i0 / fs), "dur_s": float(dur), "amp_uv": float(amp)})
        for _ in range(rng.poisson(cfg.pop_rate_per_min * cfg.artefact_scale * minutes)):
            ch, t0, amp = int(rng.integers(c)), rng.uniform(0, n / fs), rng.uniform(*cfg.pop_uv) * rng.choice([-1, 1])
            x[ch] += amp * np.exp(-np.maximum(t - t0, 0.0) / 0.3) * (t >= t0)
            events.append({"type": "pop", "t": float(t0), "channel": self.cfg.channels[ch], "amp_uv": float(amp)})
        return x, events

    def generate_recording(self, subject: int, session: int, recording: int = 0) -> EEGRecording:
        cfg = self.cfg
        n = int(round(cfg.duration_s * cfg.fs))
        sess, gain_db = self.session_params(subject, session)
        rng = child_rng(self.seed, "recording", subject, session, recording)
        p = self._jitter(sess, rng, cfg.recording_variability)
        f = np.fft.rfftfreq(n, 1 / cfg.fs)
        comps = self._band_psds(p, f)
        x = self._correlated_noise(comps["aperiodic"], n, rng)
        for b in ("theta", "alpha", "beta", "gamma"):
            comp = self._correlated_noise(comps[b], n, rng)
            mod = {"alpha": cfg.alpha_modulation, "beta": cfg.beta_modulation}.get(b, 0.15)
            x += comp * self._envelope(n, mod, rng)[None, :]
        x *= (10 ** (gain_db / 20))[:, None]
        c = len(self._ch_idx)
        t = np.arange(n) / cfg.fs
        ns = cfg.noise_scale
        x += ns * cfg.sensor_noise_uv * rng.standard_normal((c, n))
        x += ns * rng.uniform(0, cfg.mains_uv_max) * np.sin(2 * np.pi * cfg.mains_hz * t + rng.uniform(0, 2 * np.pi))[None, :] \
            * rng.uniform(0.5, 1.0, c)[:, None]
        drift = detrend(np.cumsum(rng.standard_normal((c, n)), axis=1), axis=1)   # random walk, linear trend removed
        drift = drift / (drift.std(axis=1, keepdims=True) + 1e-12) * ns * cfg.drift_uv
        x += drift
        art, events = self._artefacts(n, rng)
        x += art
        uid = uuid.UUID(bytes=rng.bytes(16), version=4).hex   # deterministic but carries no label information
        return EEGRecording(x.astype(np.float32), cfg.fs, list(cfg.channels), uid, events)

    # --------------------------------------------------------------- datasets
    def generate_dataset(self, n_subjects: int, n_sessions: int = 3, recordings_per_session: int = 1,
                         subject_offset: int = 0) -> tuple[list[EEGRecording], pd.DataFrame]:
        """All recordings (in shuffled order) and a separate label table."""
        recs, rows = [], []
        for s in range(subject_offset, subject_offset + n_subjects):
            for ses in range(n_sessions):
                for r in range(recordings_per_session):
                    rec = self.generate_recording(s, ses, r)
                    recs.append(rec)
                    rows.append({"uid": rec.uid, "subject": s, "session": ses, "recording": r})
        order = child_rng(self.seed, "shuffle").permutation(len(recs))
        recs = [recs[i] for i in order]
        labels = pd.DataFrame([rows[i] for i in order])
        labels["identity_strength"] = self.cfg.identity_strength
        labels["generator_seed"] = self.seed
        return recs, labels


# ------------------------------------------------------------------- persistence
def save_recording(rec: EEGRecording, path: str | Path) -> None:
    """``.npz`` with data (uV), fs and channel names. Labels are never stored in the file."""
    np.savez_compressed(path, data=rec.data, fs=np.array(rec.fs), ch_names=np.array(rec.ch_names))


def load_recording(path: str | Path) -> EEGRecording:
    with np.load(path, allow_pickle=False) as z:
        data = z["data"].astype(np.float32)
        fs = float(z["fs"])
        ch = [str(c) for c in z["ch_names"]]
    if data.ndim != 2 or data.shape[0] != len(ch):
        raise ValueError("EEG file must hold data of shape (channels, samples) matching ch_names")
    return EEGRecording(data, fs, ch, Path(path).stem)


def export_dataset(recs: list[EEGRecording], labels: pd.DataFrame, cfg: GeneratorConfig, seed: int,
                   out_dir: str | Path) -> Path:
    out = Path(out_dir)
    (out / "recordings").mkdir(parents=True, exist_ok=True)
    for rec in recs:
        save_recording(rec, out / "recordings" / f"{rec.uid}.npz")
    labels.to_csv(out / "labels.csv", index=False)
    write_json(out / "generation.json", {"generator": "ecgauth.synthetic_eeg", "seed": seed, "config": cfg.to_dict(),
                                         "n_recordings": len(recs),
                                         "events": {r.uid: r.events for r in recs}})
    return out
