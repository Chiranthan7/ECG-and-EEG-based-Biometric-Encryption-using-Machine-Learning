"""Regenerates docs/system_architecture.png, docs/authentication_activity_flow.png and docs/use_case.png.

The diagrams describe exactly what ecg_eeg_biometric_pipeline.ipynb does.
Run from the repository root:  python docs/make_diagrams.py
"""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Polygon

OUT = os.path.dirname(os.path.abspath(__file__))

INK = "#191919"
MUTED = "#666666"
PROC = "#e8f0fc"      # processing steps (light blue fill, dark text)
PROC_EDGE = "#257de0"
DATA = "#e6f6f1"
DATA_EDGE = "#00a37f"
SYNTH = "#fff4e0"
SYNTH_EDGE = "#d28e05"
DECIDE = "#fdeee6"
DECIDE_EDGE = "#f47230"
OK = "#e5f3e7"
OK_EDGE = "#008a17"
BAD = "#fde8e8"
BAD_EDGE = "#c62828"
GREY = "#f2f2f2"
GREY_EDGE = "#8a8a8a"


def box(ax, x, y, w, h, text, fill, edge, size=10, bold=False, style="round,pad=0.02,rounding_size=0.12"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style,
                                fc=fill, ec=edge, lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def diamond(ax, x, y, w, h, text, size=9.5):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                         closed=True, fc=DECIDE, ec=DECIDE_EDGE, lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, label=None, lx=0.0, ly=0.0, color=INK):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=14))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=9.5, color=INK,
                fontweight="bold", ha="center", va="center")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


# --------------------------------------------------------------------------- architecture
def architecture():
    fig, ax = canvas(16, 11.5)
    ax.text(8, 11.05, "System architecture: ECG + EEG biometric lock / unlock", ha="center",
            fontsize=16, fontweight="bold", color=INK)

    box(ax, 8, 10.15, 9.5, 0.7, "Presentation layer: Gradio web UI  (claimed ID + probe ZIP)  →  LOCKED / UNLOCKED",
        GREY, GREY_EDGE, size=11, bold=True)

    box(ax, 3.2, 8.55, 5.2, 0.95, "ECG: WFDB records (.dat / .hea)\n500 Hz, lead I, 20 s per recording",
        DATA, DATA_EDGE)
    box(ax, 9.2, 8.55, 5.6, 0.95, "EEG: 38 pre-computed features per row (CSV)\nSYNTHETIC, not time-aligned with ECG",
        SYNTH, SYNTH_EDGE)
    arrow(ax, 4.6, 9.8, 3.6, 9.03, color=MUTED)
    arrow(ax, 10.6, 9.8, 9.8, 9.03, color=MUTED)

    # processing column
    box(ax, 3.2, 7.05, 5.2, 1.0, "1. Preprocessing\n1–40 Hz band-pass · R-peak detection\nbeat window 0.25 s before + 0.45 s after R",
        PROC, PROC_EDGE, size=9.5)
    box(ax, 3.2, 5.55, 5.2, 1.0, "2. ECG features (50 per beat)\ntime 15 · frequency 10 · wavelet db4 20\nnon-linear 3 · RR intervals 2",
        PROC, PROC_EDGE, size=9.5)
    box(ax, 9.2, 5.55, 5.6, 1.0, "EEG row pairing\nbeat i ↔ EEG row i mod 20\n(enrollment rows 1–20, verification rows 21–40)",
        SYNTH, SYNTH_EDGE, size=9.5)
    box(ax, 6.2, 4.05, 7.2, 0.8, "3. Feature-level fusion  →  88-D vector  (50 ECG + 38 EEG)", PROC, PROC_EDGE,
        size=10.5, bold=True)
    box(ax, 6.2, 2.85, 7.2, 0.9, "4. Random Forest (300 trees)\nscore = mean P(claimed ID) over 5 beats", PROC, PROC_EDGE,
        size=10)
    diamond(ax, 6.2, 1.55, 3.6, 1.0, "score ≥ τ ?\n(τ from enrollment data)")

    arrow(ax, 3.2, 8.07, 3.2, 7.55)
    arrow(ax, 3.2, 6.55, 3.2, 6.05)
    arrow(ax, 9.2, 8.07, 9.2, 6.05)
    arrow(ax, 3.2, 5.05, 4.6, 4.45)
    arrow(ax, 9.2, 5.05, 7.8, 4.45)
    arrow(ax, 6.2, 3.65, 6.2, 3.30)
    arrow(ax, 6.2, 2.40, 6.2, 2.05)

    box(ax, 2.0, 0.55, 3.6, 0.85, "LOCKED\nkey is not released", BAD, BAD_EDGE, size=10, bold=True)
    box(ax, 10.6, 0.55, 4.4, 0.85, "Vault releases random AES-256 key\nAES-GCM decrypt → UNLOCKED", OK, OK_EDGE,
        size=10, bold=True)
    arrow(ax, 4.4, 1.55, 2.6, 0.98, "No", ly=0.18)
    arrow(ax, 8.0, 1.55, 9.8, 0.98, "Yes", ly=0.18)

    # enrollment side panel
    ax.add_patch(FancyBboxPatch((12.55, 2.4), 3.2, 4.0, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="white", ec=GREY_EDGE, lw=1.2, ls="--"))
    ax.text(14.15, 6.05, "Enrollment (offline)", ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(14.15, 4.3,
            "ECG rec_1 + EEG rows 1–20\n↓\nsteps 1–3, train model\n↓\nchoose τ from 5-fold\nout-of-fold scores\n↓\nlock each secret with\na random AES-256-GCM key",
            ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.35)
    ax.text(14.15, 2.0, "Verification uses the\nheld-out rec_2 + EEG rows 21–40", ha="center", fontsize=9,
            color=MUTED, style="italic")

    fig.savefig(os.path.join(OUT, "system_architecture.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- activity
def activity():
    fig, ax = canvas(12, 15)
    ax.text(6, 14.55, "Authentication activity flow (unlock attempt)", ha="center", fontsize=16,
            fontweight="bold", color=INK)
    x = 4.6
    ax.add_patch(Ellipse((x, 13.85), 0.45, 0.45, color=INK))
    steps = [
        (12.95, "User enters claimed ID and uploads probe ZIP"),
        None,
        (10.25, "Band-pass 1–40 Hz, detect R-peaks, cut beat windows"),
        (9.05, "Extract 50 ECG features per beat"),
        (7.85, "Pair EEG rows with beats, fuse to 88-D vectors"),
        (6.65, "Random Forest: P(claimed ID) for every beat"),
        (5.45, "Score = mean P(claimed ID)"),
        None,
        (2.75, "Vault releases the key, AES-256-GCM decrypts"),
        (1.55, "UNLOCKED: show the secret"),
    ]
    arrow(ax, x, 13.62, x, 13.35)
    for item in steps:
        if item is None:
            continue
        y, t = item
        fill, edge = (OK, OK_EDGE) if t.startswith("UNLOCKED") else (PROC, PROC_EDGE)
        box(ax, x, y, 6.6, 0.75, t, fill, edge, size=11, bold=t.startswith("UNLOCKED"))
    diamond(ax, x, 11.6, 5.2, 1.4, "Valid input?\nWFDB record at 500 Hz +\none EEG CSV with 38 columns")
    diamond(ax, x, 4.1, 5.2, 1.4, "Claimed ID enrolled\nand score ≥ τ ?")
    arrow(ax, x, 12.57, x, 12.3)
    arrow(ax, x, 10.9, x, 10.63, "Yes", lx=0.4)
    for y1, y2 in ((9.87, 9.43), (8.67, 8.23), (7.47, 7.03), (6.27, 5.83)):
        arrow(ax, x, y1, x, y2)
    arrow(ax, x, 5.07, x, 4.8)
    arrow(ax, x, 3.4, x, 3.13, "Yes", lx=0.4)
    arrow(ax, x, 2.37, x, 1.93)
    ax.add_patch(Ellipse((x, 0.5), 0.5, 0.5, fc="white", ec=INK, lw=1.6))
    ax.add_patch(Ellipse((x, 0.5), 0.3, 0.3, color=INK))
    arrow(ax, x, 1.17, x, 0.77)

    box(ax, 9.9, 11.6, 2.9, 0.75, "Show input error", GREY, GREY_EDGE, size=11)
    arrow(ax, 7.2, 11.6, 8.45, 11.6, "No", ly=0.22)
    box(ax, 9.9, 4.1, 2.9, 0.95, "LOCKED\nkey not released", BAD, BAD_EDGE, size=11, bold=True)
    arrow(ax, 7.2, 4.1, 8.45, 4.1, "No", ly=0.22)
    for yy in (11.6, 4.1):
        top = yy - (0.375 if yy == 11.6 else 0.475)
        arrow(ax, 9.9, top, 9.9, top - 0.5)
        ax.add_patch(Ellipse((9.9, top - 0.75), 0.5, 0.5, fc="white", ec=INK, lw=1.6))
        ax.add_patch(Ellipse((9.9, top - 0.75), 0.3, 0.3, color=INK))

    fig.savefig(os.path.join(OUT, "authentication_activity_flow.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- use case
def actor(ax, x, y, name):
    ax.add_patch(Ellipse((x, y + 0.95), 0.5, 0.5, color=INK))
    ax.plot([x, x], [y + 0.7, y - 0.1], color=INK, lw=2.5)
    ax.plot([x - 0.45, x + 0.45], [y + 0.45, y + 0.45], color=INK, lw=2.5)
    ax.plot([x, x - 0.35], [y - 0.1, y - 0.7], color=INK, lw=2.5)
    ax.plot([x, x + 0.35], [y - 0.1, y - 0.7], color=INK, lw=2.5)
    ax.text(x, y - 1.05, name, ha="center", fontsize=12, fontweight="bold", color=INK)


def use_case():
    fig, ax = canvas(15, 9)
    ax.text(7.5, 8.6, "Use case diagram", ha="center", fontsize=16, fontweight="bold", color=INK)
    ax.add_patch(FancyBboxPatch((2.6, 0.5), 9.8, 7.5, boxstyle="round,pad=0.02,rounding_size=0.2",
                                fc="white", ec=INK, lw=1.6))
    ax.text(7.5, 7.6, "ECG + EEG Biometric Lock / Unlock System", ha="center", fontsize=13,
            fontweight="bold", color=INK)

    def uc(x, y, t, w=2.9):
        ax.add_patch(Ellipse((x, y), w, 0.85, fc=PROC, ec=PROC_EDGE, lw=1.6))
        ax.text(x, y, t, ha="center", va="center", fontsize=10.5, color=INK, linespacing=1.2)

    actor(ax, 1.2, 4.6, "User")
    actor(ax, 13.8, 4.6, "Administrator")
    user_cases = [(4.6, 6.6, "Claim identity"), (4.6, 5.3, "Upload probe\n(ECG + EEG)"),
                  (4.6, 4.0, "Unlock secret"), (4.6, 2.7, "View result")]
    for x, y, t in user_cases:
        uc(x, y, t, w=2.6)
        ax.plot([1.65, x - 1.3], [5.0, y], color=INK, lw=1.1)
    admin_cases = [(10.4, 6.6, "Enroll person\n(train model, set τ)"), (10.4, 5.0, "Lock secret\n(AES-256-GCM)"),
                   (10.4, 3.4, "Evaluate FAR / FRR")]
    for x, y, t in admin_cases:
        uc(x, y, t, w=2.9)
        ax.plot([13.35, x + 1.45], [5.0, y], color=INK, lw=1.1)
    inc = [(7.5, 4.8, "Preprocess &\nextract features"), (7.5, 3.2, "Verify claim\n(score ≥ τ)")]
    for x, y, t in inc:
        uc(x, y, t, w=2.6)

    def include(x1, y1, x2, y2, dx, dy):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, ls="--", mutation_scale=12))
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, "«include»", fontsize=8.5, style="italic",
                ha="center", color=MUTED)

    include(5.9, 3.85, 6.25, 3.3, -0.35, -0.3)      # unlock -> verify
    include(7.5, 4.37, 7.5, 3.63, 0.5, 0.0)         # preprocess -> verify
    include(5.9, 4.2, 6.25, 4.6, -0.35, 0.3)        # unlock -> preprocess
    include(8.95, 6.3, 8.3, 5.2, 0.65, 0.0)         # enroll -> preprocess
    ax.text(7.5, 1.0, "The key is random and held by the vault; it is released only when verification passes.",
            ha="center", fontsize=9.5, color=MUTED, style="italic")
    fig.savefig(os.path.join(OUT, "use_case.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    activity()
    use_case()
    print("diagrams written to", OUT)
