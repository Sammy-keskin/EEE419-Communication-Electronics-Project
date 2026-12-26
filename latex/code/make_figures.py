"""
EEE419 Communication Electronics - Topic 6: Bandwidth and Information Theory
Figure and simulation script (Python 3, NumPy, SciPy, Matplotlib).

Run:  python3 make_figures.py   (writes PNG files to ../figs and prints numerical results)
The ngspice result files (../spice/*.txt) must exist; run the .cir netlists first.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.special import erfc
from scipy.optimize import brentq
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figs")
SPICE = os.path.join(HERE, "..", "spice")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 450,
    "savefig.bbox": "tight",
    "lines.linewidth": 1.1,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})
C = ["#1f4e79", "#c0392b", "#2e8b57", "#d68910", "#6c3483", "#555555"]
RESULTS = {}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def Q(x):
    return 0.5 * erfc(x / np.sqrt(2))


# ---------------------------------------------------------------- block diagram
def fig_block_diagram():
    fig, ax = plt.subplots(figsize=(3.45, 3.1))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10.4); ax.axis("off")
    w, h = 2.6, 1.15
    xs = (0.2, 3.7, 7.2)
    boxes = [("Analog\nsource", 0, 8.4), ("Anti-alias\nLPF", 1, 8.4), ("Sampler\n(S/H)", 2, 8.4),
             ("Modulator", 0, 6.3), ("Channel\nencoder", 1, 6.3), ("Quantizer\n+ encoder", 2, 6.3),
             ("Channel\n$B$, $N_0$", 0, 4.55),
             ("Demodulator", 0, 2.8), ("Channel\ndecoder", 1, 2.8), ("Source\ndecoder", 2, 2.8),
             ("Analog\noutput", 0, 0.7), ("Reconstr.\nLPF", 1, 0.7), ("DAC", 2, 0.7)]
    for txt, c, y in boxes:
        ch = txt.startswith("Channel\n$B")
        ax.add_patch(FancyBboxPatch((xs[c], y), w, h, boxstyle="round,pad=0.04", fc="#fbeee6" if ch else "#eaf1f8", ec=C[1] if ch else C[0], lw=0.9))
        ax.text(xs[c] + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.5)
    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="k", lw=0.8, shrinkA=0, shrinkB=0))
    e = 0.06
    for y, d in ((8.4, 1), (6.3, -1), (2.8, 1), (0.7, -1)):
        for k in (0, 1):
            a, b = (xs[k] + w + e, y + h / 2), (xs[k + 1] - e, y + h / 2)
            arrow(a, b) if d > 0 else arrow(b, a)
    x2, x0 = xs[2] + w / 2, xs[0] + w / 2
    arrow((x2, 8.4 - e), (x2, 6.3 + h + e)); arrow((x0, 6.3 - e), (x0, 4.55 + h + e))
    arrow((x0, 4.55 - e), (x0, 2.8 + h + e)); arrow((x2, 2.8 - e), (x2, 0.7 + h + e))
    ax.text(5, 9.95, "Transmitter: sampling rate $f_s\\geq 2W$ (Nyquist)", ha="center", fontsize=7.5, style="italic")
    ax.text(3.7, 5.12, "Capacity $C = B\\log_2(1+S/N)$\nlimits the reliable bit rate", va="center", fontsize=7.5, style="italic")
    ax.text(5, 0.1, "Receiver", ha="center", fontsize=7.5, style="italic")
    save(fig, "fig_block_diagram.png")


# ---------------------------------------------------------------- bandwidth definitions
def fig_bandwidth_defs():
    T = 1.0
    f = np.linspace(-4, 4, 40001)
    S = np.sinc(f * T) ** 2  # normalized PSD of rectangular pulse
    fpos = f[f >= 0]
    Spos = S[f >= 0]
    # half power
    f3 = brentq(lambda x: np.sinc(x) ** 2 - 0.5, 0.01, 0.99)
    # fractional power containment (integrate sinc^2 numerically over wide range)
    ff = np.linspace(0, 200, 2_000_001)
    ss = np.sinc(ff) ** 2
    cum = np.cumsum(ss) * (ff[1] - ff[0])
    total = 0.5  # integral 0..inf of sinc^2 = 1/2
    f90 = ff[np.searchsorted(cum, 0.90 * total)]
    f99 = ff[np.searchsorted(cum, 0.99 * total)]
    RESULTS["bw_3dB"] = f3
    RESULTS["bw_90"] = f90
    RESULTS["bw_99"] = f99
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.plot(f, 10 * np.log10(S + 1e-12), color=C[0])
    ax.set_ylim(-40, 3)
    ax.set_xlim(-4, 4)
    for x, lab, col in ((f3, f"half-power: {f3:.3f}/T", C[1]), (1.0, "null-to-null: 1/T", C[2]),
                        (f99, f"99 % power: {f99:.2f}/T", C[3])):
        ax.axvline(x, color=col, ls="--", lw=1)
        ax.axvline(-x, color=col, ls="--", lw=1)
    ax.text(0, -36, f"$\\pm${f3:.3f}/T\n(3 dB)", color=C[1], fontsize=7, ha="center", bbox=dict(fc="white", ec="none", pad=0.8))
    ax.text(1.08, -9, "$\\pm$1/T\n(first null)", color=C[2], fontsize=7)
    ax.text(f99 - 1.15 if f99 > 4 else f99 + 0.05, -10, "", color=C[3])
    ax.set_xlabel("Normalized frequency $fT$")
    ax.set_ylabel("$S(f)/S(0)$ [dB]")
    save(fig, "fig_bandwidth_defs.png")


# ---------------------------------------------------------------- sampled spectra
def fig_sampled_spectra():
    W = 1.0
    f = np.linspace(-5.5, 5.5, 4001)

    def X(f):
        return np.clip(1 - np.abs(f) / W, 0, None)

    fig, axs = plt.subplots(3, 1, figsize=(3.45, 3.3), sharex=True)
    cases = [(3.0, "Oversampling: $f_s = 3W > 2W$"), (2.0, "Nyquist rate: $f_s = 2W$"),
             (1.4, "Undersampling: $f_s = 1.4W < 2W$ (aliasing)")]
    for ax, (fs, title) in zip(axs, cases):
        total = np.zeros_like(f)
        for k in range(-5, 6):
            rep = X(f - k * fs)
            total += rep
            ax.fill_between(f, rep, color=C[0] if k == 0 else C[5], alpha=0.25 if k else 0.45, lw=0)
        ax.plot(f, total, color=C[1] if fs < 2 else C[0], lw=1.3)
        ax.set_ylim(0, 1.45)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylabel("$|X_s(f)|$")
        ax.set_yticks([0, 1])
        if fs >= 2:
            ax.axvspan(-W, W, color=C[2], alpha=0.07)
    axs[-1].set_xlabel("Frequency (in units of signal bandwidth $W$)")
    fig.tight_layout()
    save(fig, "fig_sampled_spectra.png")


# ---------------------------------------------------------------- aliasing time domain + FFT
def fig_aliasing():
    fs = 10e3
    f1, f2 = 3e3, 7e3
    t = np.linspace(0, 1.2e-3, 4000)
    n = np.arange(0, 13)
    tn = n / fs
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.plot(t * 1e3, np.cos(2 * np.pi * f2 * t), color=C[1], label="7 kHz input")
    ax.plot(t * 1e3, np.cos(2 * np.pi * f1 * t), color=C[0], ls="--", label="3 kHz alias")
    ax.stem(tn * 1e3, np.cos(2 * np.pi * f2 * tn), linefmt="k-", markerfmt="ko", basefmt=" ", label="samples, $f_s$ = 10 kHz")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Amplitude")
    for ln in ax.lines[2:]:
        ln.set_markersize(3.5)
    ax.legend(loc="upper center", fontsize=6.5, ncol=3, columnspacing=0.8, handlelength=1.6)
    ax.set_ylim(-1.2, 1.75)
    save(fig, "fig_aliasing_time.png")

    # FFT experiment: sweep input frequencies, observe apparent frequency
    N = 1000
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.5))
    nn = np.arange(N)
    win = np.hanning(N)
    for fin, col, lw in ((3e3, C[0], 5), (7e3, C[1], 3), (13e3, C[2], 1.2)):
        x = np.cos(2 * np.pi * fin * nn / fs)
        Xf = np.abs(np.fft.rfft(x * win))
        fr = np.fft.rfftfreq(N, 1 / fs)
        axs[0].plot(fr / 1e3, 20 * np.log10(Xf / Xf.max() + 1e-9), color=col, lw=lw, label=f"$f_{{in}}$ = {fin/1e3:.0f} kHz")
        RESULTS[f"alias_peak_{int(fin)}"] = fr[np.argmax(Xf)]
    axs[0].set_xlabel("Frequency [kHz]")
    axs[0].set_ylabel("Normalized FFT [dB]")
    axs[0].set_ylim(-80, 5)
    axs[0].legend(fontsize=6.5)
    axs[0].set_title("Spectra after sampling at 10 kHz", fontsize=8)
    fin = np.linspace(0, 25e3, 1001)
    fa = np.abs(fin - fs * np.round(fin / fs))
    axs[1].plot(fin / 1e3, fa / 1e3, color=C[0])
    axs[1].axhline(fs / 2e3, color=C[1], ls="--", lw=1)
    axs[1].text(0.3, fs / 2e3 + 0.2, "$f_s/2$", color=C[1])
    axs[1].set_xlabel("Input frequency [kHz]")
    axs[1].set_ylabel("Apparent frequency [kHz]")
    axs[1].set_title("Frequency folding", fontsize=8)
    axs[1].set_ylim(0, 6.2)
    fig.tight_layout()
    save(fig, "fig_aliasing_fft.png")


# ---------------------------------------------------------------- sinc reconstruction
def fig_reconstruction():
    fs = 8.0
    Ts = 1 / fs
    t = np.linspace(0, 2, 3000)

    def x(t):
        return np.sin(2 * np.pi * 1.0 * t) + 0.5 * np.cos(2 * np.pi * 3.0 * t + 0.4)

    n = np.arange(-40, 57)
    xn = x(n * Ts)
    xr = np.sum(xn[:, None] * np.sinc((t[None, :] - n[:, None] * Ts) / Ts), axis=0)
    err = np.max(np.abs(xr - x(t))[(t > 0.2) & (t < 1.8)])
    RESULTS["recon_max_err"] = err
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    sel = (n >= 0) & (n * Ts <= 2)
    for k in np.where(sel)[0][3:6]:
        ax.plot(t, xn[k] * np.sinc((t - n[k] * Ts) / Ts), color=C[5], lw=0.8, alpha=0.7)
    ax.plot(t, x(t), color=C[0], label="original $x(t)$ ($W$ = 3 Hz)")
    ax.plot(t, xr, color=C[1], ls="--", label="sinc interpolation")
    ax.plot(n[sel] * Ts, xn[sel], "ko", ms=3.5, label="samples, $f_s$ = 8 Hz")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Amplitude")
    ax.legend(fontsize=6.5, loc="lower center", ncol=2, columnspacing=0.8)
    ax.set_ylim(-2.9, 1.9)
    save(fig, "fig_reconstruction.png")


# ---------------------------------------------------------------- raised cosine
def fig_raised_cosine():
    T = 1.0
    f = np.linspace(-1.2, 1.2, 2001)
    t = np.linspace(-4, 4, 4001)
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.5))
    for a, col in ((0.0, C[0]), (0.5, C[1]), (1.0, C[2])):
        Hf = np.zeros_like(f)
        af = np.abs(f)
        f1 = (1 - a) / (2 * T)
        f2 = (1 + a) / (2 * T)
        Hf[af <= f1] = T
        if a > 0:
            m = (af > f1) & (af <= f2)
            Hf[m] = T / 2 * (1 + np.cos(np.pi * T / a * (af[m] - f1)))
        axs[0].plot(f, Hf, color=col, label=f"$\\alpha$ = {a}")
        with np.errstate(divide="ignore", invalid="ignore"):
            ht = np.sinc(t / T) * np.cos(np.pi * a * t / T) / (1 - (2 * a * t / T) ** 2)
        if a > 0:
            sing = np.isclose(np.abs(t), T / (2 * a), atol=1e-3)
            ht[sing] = np.pi / 4 * np.sinc(1 / (2 * a))
        axs[1].plot(t, ht, color=col, label=f"$\\alpha$ = {a}")
    axs[0].set_xlabel("$fT$")
    axs[0].set_ylabel("$H(f)/T$")
    axs[0].set_title("Raised-cosine spectrum", fontsize=8)
    axs[0].legend(fontsize=7)
    nz = np.array([-4, -3, -2, -1, 1, 2, 3, 4])
    axs[1].plot(nz, np.zeros(8), "ko", ms=3)
    axs[1].plot([0], [1], "ko", ms=3)
    axs[1].set_xlabel("$t/T$")
    axs[1].set_ylabel("$h(t)$")
    axs[1].set_title("Pulse: zero crossings at $t = nT$", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_raised_cosine.png")


# ---------------------------------------------------------------- entropy
def fig_entropy():
    p = np.linspace(1e-6, 1 - 1e-6, 2000)
    H = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    Cbsc = 1 - H
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    ax.plot(p, H, color=C[0], label="Binary entropy $H(p)$")
    ax.plot(p, Cbsc, color=C[1], ls="--", label="BSC capacity $1-H(p)$")
    ax.set_xlabel("Probability $p$")
    ax.set_ylabel("bits")
    ax.legend(fontsize=6.5, loc="upper center", ncol=2)
    ax.set_ylim(-0.05, 1.3)
    save(fig, "fig_entropy.png")


# ---------------------------------------------------------------- capacity vs SNR
def fig_capacity_snr():
    snr_db = np.linspace(-10, 40, 501)
    snr = 10 ** (snr_db / 10)
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.plot(snr_db, np.log2(1 + snr), color=C[0], lw=1.5, label="Shannon: $C/B=\\log_2(1+\\mathrm{SNR})$")
    ax.plot(snr_db[snr_db > 10], np.log2(snr[snr_db > 10]), color=C[5], ls=":", label="high-SNR slope: 1 bit/s/Hz per 3 dB")
    for M, name, col in ((2, "BPSK", C[1]), (4, "QPSK", C[2]), (16, "16-QAM", C[3]), (64, "64-QAM", C[4])):
        ax.axhline(np.log2(M), color=col, ls="--", lw=1)  # band-pass: B complex symbols/s
        ax.text(40, np.log2(M) + 0.12, f"{name}: {np.log2(M):.0f} bit/s/Hz", color=col, fontsize=6.5, ha="right")
    ax.set_xlabel("SNR [dB]")
    ax.set_ylabel("Spectral efficiency [bit/s/Hz]")
    ax.set_ylim(0, 14)
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "fig_capacity_snr.png")


# ---------------------------------------------------------------- capacity vs bandwidth (fixed S/N0)
def fig_capacity_bw():
    S_N0 = 1.0  # normalize: S/N0 = 1 Hz
    B = np.logspace(-2, 2, 500)
    Cap = B * np.log2(1 + S_N0 / B)
    lim = S_N0 / np.log(2)
    RESULTS["C_inf"] = lim
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    ax.semilogx(B, Cap, color=C[0], lw=1.5, label="$C = B\\log_2(1+S/N_0B)$")
    ax.axhline(lim, color=C[1], ls="--", label="$C_\\infty = 1.44\\,S/N_0$")
    ax.semilogx(B[B < 0.3], B[B < 0.3] * np.log2(S_N0 / B[B < 0.3]), color=C[5], ls=":", label="bandwidth-limited asymptote")
    ax.axvline(S_N0, color=C[2], ls=":", lw=1)
    ax.text(S_N0 * 1.2, 0.65, "$B = S/N_0$", color=C[2], fontsize=7)
    ax.set_xlabel("Bandwidth $B$ (normalized to $S/N_0$)")
    ax.set_ylabel("Capacity (normalized to $S/N_0$)")
    ax.set_ylim(0, 1.7)
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "fig_capacity_bw.png")


# ---------------------------------------------------------------- bandwidth-efficiency plane
def ebn0_req(pb_fun, target=1e-5):
    return 10 * np.log10(brentq(lambda g: pb_fun(g) - target, 1e-3, 1e5))


def fig_efficiency_plane():
    eta = np.logspace(-2, np.log10(16), 600)
    ebn0 = (2 ** eta - 1) / eta
    pts = {}
    pts["BPSK"] = (ebn0_req(lambda g: Q(np.sqrt(2 * g))), 1.0)
    pts["QPSK"] = (ebn0_req(lambda g: Q(np.sqrt(2 * g))), 2.0)
    for M in (8, 16):
        k = np.log2(M)
        pts[f"{M}-PSK"] = (ebn0_req(lambda g, k=k, M=M: 2 / k * Q(np.sqrt(2 * k * g) * np.sin(np.pi / M))), k)
    for M in (16, 64, 256):
        k = np.log2(M)
        pts[f"{M}-QAM"] = (ebn0_req(lambda g, k=k, M=M: 4 / k * (1 - 1 / np.sqrt(M)) * Q(np.sqrt(3 * k * g / (M - 1)))), k)
    for M in (2, 4, 8, 16, 64):
        k = np.log2(M)
        pts[f"{M}-FSK"] = (ebn0_req(lambda g, k=k, M=M: M / 2 * Q(np.sqrt(k * g))), k / M)
    RESULTS["eff_points"] = pts
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    ax.semilogy(10 * np.log10(ebn0), eta, color="k", lw=1.5, label="Shannon limit $R=C$")
    ax.axvline(-1.59, color=C[5], ls=":", lw=1)
    ax.text(-1.4, 0.012, "$-1.59$ dB", fontsize=7, color=C[5])
    for name, (x, y) in pts.items():
        col = C[0] if "PSK" in name else (C[1] if "QAM" in name else C[2])
        mk = "o" if "PSK" in name else ("s" if "QAM" in name else "^")
        ax.semilogy(x, y, mk, color=col, ms=4)
        dx, dy, ha = {"16-QAM": (-0.6, 1.0, "right"), "64-QAM": (-0.6, 1.0, "right"), "256-QAM": (0.7, 0.85, "left"),
                      "4-FSK": (-0.6, 1.0, "right"), "8-FSK": (-0.6, 0.9, "right"), "BPSK": (0.7, 1.3, "left")}.get(name, (0.7, 0.92, "left"))
        ax.text(x + dx, y * dy, name, fontsize=6.5, color=col, ha=ha, va="center")
    ax.fill_between(10 * np.log10(ebn0), eta, 30, color=C[1], alpha=0.06)
    ax.text(0.5, 6, "unattainable\nregion $R > C$", fontsize=7, color=C[1])
    ax.axhline(1.0, color=C[5], lw=0.8, ls="--")
    ax.text(26, 1.6, "bandwidth-limited\n($R/B > 1$)", fontsize=7, ha="center")
    ax.text(26, 0.35, "power-limited\n($R/B < 1$)", fontsize=7, ha="center")
    ax.set_xlim(-3, 30)
    ax.set_ylim(0.01, 20)
    ax.set_xlabel("$E_b/N_0$ [dB]")
    ax.set_ylabel("Spectral efficiency $R/B$ [bit/s/Hz]")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "fig_efficiency_plane.png")


# ---------------------------------------------------------------- Monte Carlo BER
def gray_pam4(bits2):
    # Gray mapping 00->-3, 01->-1, 11->+1, 10->+3
    lut = {0: -3, 1: -1, 3: 1, 2: 3}
    idx = bits2[:, 0] * 2 + bits2[:, 1]
    return np.vectorize(lut.get)(idx)


def demod_pam4(y):
    b0 = (y > 0).astype(int)
    b1 = (np.abs(y) < 2).astype(int)
    return np.stack([b0, b1], axis=1)


def fig_ber():
    rng = np.random.default_rng(419)
    nbits = 1_200_000
    ebn0_db = np.arange(0, 15, 1.0)
    res = {"BPSK": [], "QPSK": [], "16-QAM": []}
    for e in ebn0_db:
        g = 10 ** (e / 10)
        # BPSK
        b = rng.integers(0, 2, nbits)
        s = 2 * b - 1
        y = s + rng.normal(0, np.sqrt(1 / (2 * g)), nbits)
        res["BPSK"].append(np.mean((y > 0) != b))
        # QPSK (Gray, Es = 2Eb, unit amplitude per rail)
        b = rng.integers(0, 2, (nbits // 2, 2))
        s = (2 * b[:, 0] - 1) + 1j * (2 * b[:, 1] - 1)
        sigma = np.sqrt(2 / (2 * 2 * g))
        n = rng.normal(0, sigma, s.size) + 1j * rng.normal(0, sigma, s.size)
        y = s + n
        bh = np.stack([(y.real > 0), (y.imag > 0)], axis=1).astype(int)
        res["QPSK"].append(np.mean(bh != b))
        # 16-QAM (Gray per rail), average Es = 10, Eb = 2.5
        b = rng.integers(0, 2, (nbits // 4, 4))
        I = gray_pam4(b[:, :2])
        Qd = gray_pam4(b[:, 2:])
        Eb = 10 / 4
        sigma = np.sqrt(Eb / (2 * g))
        yI = I + rng.normal(0, sigma, I.size)
        yQ = Qd + rng.normal(0, sigma, Qd.size)
        bh = np.concatenate([demod_pam4(yI), demod_pam4(yQ)], axis=1)
        res["16-QAM"].append(np.mean(bh != b))
    g = 10 ** (ebn0_db / 10)
    eb = np.linspace(0, 14, 200)
    gg = 10 ** (eb / 10)
    th_b = Q(np.sqrt(2 * gg))
    th_16 = 3 / 4 * Q(np.sqrt(4 / 5 * gg))
    RESULTS["ber_table"] = {k: dict(zip(ebn0_db, v)) for k, v in res.items()}
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    ax.semilogy(eb, th_b, color=C[0], label="BPSK/QPSK theory $Q(\\sqrt{2E_b/N_0})$")
    ax.semilogy(eb, th_16, color=C[1], label="16-QAM theory")
    ax.semilogy(ebn0_db, res["BPSK"], "o", color=C[0], mfc="none", label="BPSK simulated")
    ax.semilogy(ebn0_db, res["QPSK"], "x", color=C[2], label="QPSK simulated")
    ax.semilogy(ebn0_db, res["16-QAM"], "s", color=C[1], mfc="none", label="16-QAM simulated")
    ax.axvline(-1.59, color="k", ls=":")
    ax.axvline(0.0, color=C[5], ls="--", lw=1)
    ax.axvline(10 * np.log10(15 / 4), color=C[3], ls="--", lw=1)
    ax.text(0.15, 2e-6, "Shannon\n$\\eta$=1", fontsize=6.5, color=C[5])
    ax.text(10 * np.log10(15 / 4) + 0.15, 2e-6, "Shannon\n$\\eta$=4", fontsize=6.5, color=C[3])
    ax.set_xlim(-4, 14.5)
    ax.set_xticks(range(-4, 15, 2))
    ax.set_ylim(1e-6, 60)
    ax.set_xlabel("$E_b/N_0$ [dB]")
    ax.set_ylabel("Bit error rate")
    ax.text(-1.8, 2e-6, "$-1.59$\ndB", fontsize=6.5, ha="right")
    ax.legend(fontsize=6.3, loc="upper center", ncol=2, columnspacing=0.8)
    save(fig, "fig_ber.png")


# ---------------------------------------------------------------- quantization SQNR
def fig_sqnr():
    rng = np.random.default_rng(1)
    N = 200000
    fs = 48000
    t = np.arange(N) / fs
    x = 0.999 * np.sin(2 * np.pi * 997 * t + 0.3)
    bits = np.arange(2, 17)
    sq = []
    for b in bits:
        L = 2 ** b
        d = 2 / L
        xq = d * (np.floor(x / d) + 0.5)
        xq = np.clip(xq, -1 + d / 2, 1 - d / 2)
        e = x - xq
        sq.append(10 * np.log10(np.mean(x ** 2) / np.mean(e ** 2)))
    RESULTS["sqnr"] = dict(zip(bits, sq))
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    ax.plot(bits, 6.02 * bits + 1.76, color=C[0], label="theory: $6.02N + 1.76$ dB")
    ax.plot(bits, sq, "o", color=C[1], mfc="none", label="simulated (full-scale sine)")
    ax.set_xlabel("ADC resolution $N$ [bits]")
    ax.set_ylabel("SQNR [dB]")
    ax.legend(fontsize=7)
    save(fig, "fig_sqnr.png")


# ---------------------------------------------------------------- SPICE: AAF
def fig_spice_aaf():
    d = np.loadtxt(os.path.join(SPICE, "aaf_ac.txt"))
    f, g5, g2 = d[:, 0], d[:, 1], d[:, 3]
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.semilogx(f, g5, color=C[0], lw=1.5, label="5th-order Butterworth (ngspice)")
    ax.semilogx(f, g2, color=C[1], ls="--", label="2nd-order Butterworth (ngspice)")
    ax.axvline(20e3, color=C[5], ls=":", lw=1)
    ax.axvline(28e3, color=C[2], ls=":", lw=1)
    ax.axvspan(28e3, 1e6, color=C[2], alpha=0.06)
    ax.text(12.5e3, -58, "$f_c$ = 20 kHz", fontsize=7, rotation=90, color=C[5])
    ax.text(42e3, -13, "$f > f_s - f_c$ = 28 kHz\n(aliases into passband)", fontsize=7, color=C[2])
    ax.axhline(-3, color="k", lw=0.6, ls=":")
    ax.set_xlim(1e2, 1e6)
    ax.set_ylim(-100, 5)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Gain [dB]")
    ax.legend(fontsize=7, loc="lower left")
    save(fig, "fig_spice_aaf_ac.png")
    for fx in (10e3, 20e3, 28e3, 40e3, 100e3):
        RESULTS[f"aaf5_{int(fx)}"] = np.interp(np.log10(fx), np.log10(f), g5)
        RESULTS[f"aaf2_{int(fx)}"] = np.interp(np.log10(fx), np.log10(f), g2)

    d = np.loadtxt(os.path.join(SPICE, "aaf_tran.txt"))
    t, vin, vout = d[:, 0], d[:, 1], d[:, 3]
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.5))
    m = t > 1e-3
    axs[0].plot(t[m] * 1e3, vin[m], color=C[5], lw=0.9, label="input: 1 kHz + 30 kHz")
    axs[0].plot(t[m] * 1e3, vout[m], color=C[0], label="filter output")
    axs[0].set_xlabel("Time [ms]")
    axs[0].set_ylabel("Voltage [V]")
    axs[0].legend(fontsize=6.5, loc="upper right")
    axs[0].set_ylim(-1.0, 1.7)
    # sample both at 48 kHz and look at spectrum
    fs = 48e3
    ts = np.arange(1e-3, 4e-3, 1 / fs)
    xs_in = np.interp(ts, t, vin)
    xs_out = np.interp(ts, t, vout)
    N = len(ts)
    w = np.hanning(N)
    fr = np.fft.rfftfreq(N, 1 / fs)
    for xs, col, lab in ((xs_in, C[1], "sampled without AAF"), (xs_out, C[0], "sampled after AAF")):
        X = np.abs(np.fft.rfft(xs * w)) * 2 / np.sum(w)
        axs[1].plot(fr / 1e3, 20 * np.log10(X + 1e-6), color=col, label=lab)
        RESULTS[f"alias18k_{lab}"] = 20 * np.log10(X[np.argmin(np.abs(fr - 18e3))] + 1e-9)
    axs[1].annotate("alias of 30 kHz\nat 48 - 30 = 18 kHz", xy=(18, -12), xytext=(5, -45), fontsize=6.5,
                    arrowprops=dict(arrowstyle="->", lw=0.8))
    axs[1].set_xlabel("Frequency [kHz]")
    axs[1].set_ylabel("Amplitude [dBV]")
    axs[1].set_ylim(-80, 22)
    axs[1].legend(fontsize=6.5, loc="upper center", ncol=2)
    fig.tight_layout()
    save(fig, "fig_spice_aaf_tran.png")


# ---------------------------------------------------------------- SPICE: S/H
def fig_spice_sh():
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
    for ax, fn, title in ((axs[0], "sh_1k.txt", "$f_{in}$ = 1 kHz, $f_s$ = 20 kHz (oversampled)"),
                          (axs[1], "sh_19k.txt", "$f_{in}$ = 19 kHz, $f_s$ = 20 kHz (undersampled)")):
        d = np.loadtxt(os.path.join(SPICE, fn))
        t, vin, vout, clk = d[:, 0], d[:, 1], d[:, 3], d[:, 5]
        ax.plot(t * 1e3, vin, color=C[5], lw=0.8, label="input")
        ax.plot(t * 1e3, vout, color=C[0], lw=1.4, label="S/H output")
        if "19k" in fn:
            ax.plot(t * 1e3, np.cos(2 * np.pi * 1e3 * t), color=C[1], ls="--", lw=1, label="1 kHz alias")
        th = np.arange(0, 40) / 20e3 + 12.5e-6
        ax.plot(th * 1e3, np.interp(th, t, vout), "o", color=C[1] if "19k" in fn else C[0], ms=3, label="held samples")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylabel("Voltage [V]")
        ax.set_ylim(-1.3, 2.0)
        ax.legend(fontsize=6, loc="upper center", ncol=4, columnspacing=0.8, handlelength=1.3)
        # measure output fundamental
        fs = 20e3
        idx = (np.arange(1, 40) / fs * 1e7).astype(int)
    axs[1].set_xlabel("Time [ms]")
    fig.tight_layout()
    save(fig, "fig_spice_sh.png")
    # droop / tracking check on 1 kHz case
    d = np.loadtxt(os.path.join(SPICE, "sh_1k.txt"))
    t, vin, vout = d[:, 0], d[:, 1], d[:, 3]
    fs = 20e3
    tk = np.arange(1, 39) / fs + 12e-6  # just before switch opens (track 0..12.5 us)
    err = np.max(np.abs(np.interp(tk, t, vout) - np.interp(tk, t, vin)))
    RESULTS["sh_track_err_mV"] = err * 1e3


# ---------------------------------------------------------------- adaptive modulation (illustrative)
def fig_adaptive():
    snr_db = np.linspace(-5, 35, 801)
    shannon = np.log2(1 + 10 ** (snr_db / 10))
    # Illustrative MCS ladder (not the thresholds of any particular standard):
    # threshold = Es/N0 needed by uncoded M-QAM for Pb = 1e-5, minus an assumed coding gain that grows as the code rate falls
    ladder = []
    for name, M, r in (("BPSK 1/2", 2, 0.5), ("QPSK 1/2", 4, 0.5), ("QPSK 3/4", 4, 0.75), ("16-QAM 1/2", 16, 0.5),
                       ("16-QAM 3/4", 16, 0.75), ("64-QAM 2/3", 64, 2 / 3), ("64-QAM 5/6", 64, 5 / 6),
                       ("256-QAM 5/6", 256, 5 / 6), ("1024-QAM 5/6", 1024, 5 / 6)):
        k = np.log2(M)
        if M == 2:
            eb = ebn0_req(lambda g: Q(np.sqrt(2 * g)))
        else:
            eb = ebn0_req(lambda g, k=k, M=M: 4 / k * (1 - 1 / np.sqrt(M)) * Q(np.sqrt(3 * k * g / (M - 1))))
        eff = k * r
        gain = {0.5: 5.0, 2 / 3: 4.0, 0.75: 3.5, 5 / 6: 3.0}[r]  # assumed coding gain of the FEC code [dB]
        snr_req = eb + 10 * np.log10(k) - gain  # uncoded Es/N0 at Pb = 1e-5 minus coding gain
        ladder.append((name, eff, snr_req))
        assert eff < np.log2(1 + 10 ** (snr_req / 10)), name
    RESULTS["ladder"] = ladder
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.plot(snr_db, shannon, color="k", lw=1.5, label="Shannon bound")
    rate = np.zeros_like(snr_db)
    for name, eff, sr in ladder:
        rate[snr_db >= sr] = eff
    ax.plot(snr_db, rate, color=C[0], drawstyle="steps-post", label="adaptive modulation and coding")
    for name, eff, sr in ladder:
        if name == "BPSK 1/2":
            ax.text(sr - 0.4, 0.1, name, fontsize=5.8, color=C[0], ha="right")
        else:
            ax.text(sr + 0.4, eff - 0.62, name, fontsize=5.8, color=C[0])
    ax.set_xlim(-6, 43)
    ax.set_xlabel("Received SNR [dB]")
    ax.set_ylabel("Spectral efficiency [bit/s/Hz]")
    ax.set_ylim(0, 11)
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "fig_adaptive.png")


if __name__ == "__main__":
    fig_block_diagram()
    fig_bandwidth_defs()
    fig_sampled_spectra()
    fig_aliasing()
    fig_reconstruction()
    fig_raised_cosine()
    fig_entropy()
    fig_capacity_snr()
    fig_capacity_bw()
    fig_efficiency_plane()
    fig_ber()
    fig_sqnr()
    fig_spice_aaf()
    fig_spice_sh()
    fig_adaptive()
    for k, v in RESULTS.items():
        print(k, ":", v)