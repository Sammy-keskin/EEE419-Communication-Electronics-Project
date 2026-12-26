"""
EEE419 Communication Electronics - Topic 6: Bandwidth and Information Theory
Additional simulations (Sections II-J, III-D3, III-F and III-G).
Run:  python3 extra_studies.py   (writes PNG files to ../figs and prints numerical results)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(419)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
os.makedirs(OUT, exist_ok=True)
NAVY, RED, GREEN, ORANGE, PURPLE, GREY = "#1f4e79", "#c0392b", "#2e8b57", "#d68910", "#7d3c98", "#7f7f7f"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "legend.fontsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e3e3", "lines.linewidth": 1.1, "axes.linewidth": 0.6, "savefig.dpi": 450, "savefig.bbox": "tight"})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("saved", name)

# ---------------------------------------------------------------------------
# Section II-J: mutual information of finite constellations over AWGN
# ---------------------------------------------------------------------------
def constellation(name):
    if name == "BPSK":
        return np.array([-1.0, 1.0]) + 0j
    m = {"QPSK": 2, "16-QAM": 4, "64-QAM": 8, "256-QAM": 16}[name]
    lv = np.arange(-(m - 1), m, 2)
    X = (lv[:, None] + 1j * lv[None, :]).ravel()
    return X / np.sqrt(np.mean(np.abs(X) ** 2))            # unit average symbol energy

def mutual_information(X, snr_db, n=40000):
    """I(X;Y) in bit/symbol for equiprobable X, complex AWGN, Es/N0 = snr (Monte Carlo)."""
    s2 = 10 ** (-snr_db / 10)                                # N0 (Es = 1)
    x = X[rng.integers(0, len(X), n)]
    z = (rng.normal(size=n) + 1j * rng.normal(size=n)) * np.sqrt(s2 / 2)
    if np.all(np.isreal(X)):                                 # BPSK: only the in-phase noise matters
        z = z.real + 0j
    y = x + z
    total = np.zeros(n)
    for xj in X:                                             # loop keeps memory small for 256-QAM
        total += np.exp(-(np.abs(y - xj) ** 2 - np.abs(z) ** 2) / s2)
    return np.log2(len(X)) - np.mean(np.log2(total))

names = ["BPSK", "QPSK", "16-QAM", "64-QAM", "256-QAM"]
colors = [NAVY, RED, GREEN, ORANGE, PURPLE]
snr = np.arange(-10, 36, 1.0)
MI = {nm: np.array([mutual_information(constellation(nm), s) for s in snr]) for nm in names}
fig, ax = plt.subplots(figsize=(3.45, 2.7))
ax.plot(snr, np.log2(1 + 10 ** (snr / 10)), color="k", lw=2.2, label=r"Shannon: $\log_2(1+\mathrm{SNR})$")
for nm, c in zip(names, colors):
    ax.plot(snr, MI[nm], color=c, label=nm)
ax.set_xlabel(r"SNR $=E_s/N_0$ [dB]"); ax.set_ylabel("Mutual information [bit/symbol]")
ax.set_ylim(0, 9); ax.set_xlim(-10, 35); ax.legend(loc="upper left", framealpha=0.95)
save(fig, "fig_mutual_information.png")
print("\nSNR required for a given rate (bit/symbol):")
for rate, nm in [(1, "QPSK"), (2, "16-QAM"), (3, "16-QAM"), (4, "64-QAM"), (5, "64-QAM"), (6, "256-QAM"), (7, "256-QAM")]:
    req = np.interp(rate, MI[nm], snr); sh = 10 * np.log10(2 ** rate - 1)
    print(f"  R={rate}: Shannon {sh:6.2f} dB, {nm} {req:6.2f} dB, gap {req - sh:5.2f} dB")
for s in (10, 20):
    i = list(snr).index(s)
    print(f"  at {s} dB: Shannon {np.log2(1+10**(s/10)):.2f};", {nm: round(MI[nm][i], 2) for nm in names})

# ---------------------------------------------------------------------------
# Section III-D3: oversampling and first-order sigma-delta modulation
# ---------------------------------------------------------------------------
def inband_sqnr(v, x, osr):
    """SQNR inside the band 0..fs/(2*OSR): error = output - input, ideal brick-wall decimation filter."""
    e = v - x
    E = np.fft.rfft(e * np.hanning(len(e))); X = np.fft.rfft(x * np.hanning(len(x)))
    k = int(len(E) / osr)                                    # number of in-band bins
    return 10 * np.log10(np.sum(np.abs(X[1:k]) ** 2) / np.sum(np.abs(E[1:k]) ** 2))

N = 2 ** 18
osr_list = 2 ** np.arange(2, 10)
plain, sd = [], []
for osr in osr_list:
    f0 = (np.floor(N / (2 * osr) / 7) + 0.5) / N          # test tone well inside the signal band
    n = np.arange(N); A = 0.5
    x = A * np.sin(2 * np.pi * f0 * n)
    # (a) 4-bit quantizer with subtractive dither -> white error, plain oversampling
    D = 2.0 / 2 ** 4; d = rng.uniform(-D / 2, D / 2, N)
    q = D * (np.floor((x + d) / D) + 0.5) - d
    plain.append(inband_sqnr(q, x, osr))
    # (b) first-order sigma-delta modulator with a 1-bit quantizer (+-1)
    v = np.empty(N); integ = 0.0; prev = 0.0
    for i in range(N):
        integ += x[i] - prev
        prev = 1.0 if integ >= 0 else -1.0
        v[i] = prev
    sd.append(inband_sqnr(v, x, osr))
plain, sd = np.array(plain), np.array(sd)
amp_db = 20 * np.log10(0.5)                                   # input level relative to full scale
th_plain = 6.02 * 4 + 1.76 + amp_db + 10 * np.log10(osr_list)
th_sd = 6.02 * 1 + 1.76 + amp_db - 5.17 + 30 * np.log10(osr_list)
fig, ax = plt.subplots(figsize=(3.45, 2.6))
ax.semilogx(osr_list, th_plain, color=NAVY, label="theory: 4-bit + oversampling (3 dB/octave)")
ax.semilogx(osr_list, plain, "o", color=NAVY, mfc="white", ms=4, mew=0.9, label="simulated")
ax.semilogx(osr_list, th_sd, color=RED, label=r"theory: 1-bit first-order $\Sigma\Delta$ (9 dB/octave)")
ax.semilogx(osr_list, sd, "s", color=RED, mfc="white", ms=4, mew=0.9, label="simulated")
ax.set_xscale("log", base=2); ax.set_xlabel("Oversampling ratio OSR"); ax.set_ylabel("In-band SQNR [dB]")
ax.legend(loc="upper left", framealpha=0.95, fontsize=6.5)
save(fig, "fig_oversampling_sigma_delta.png")
print("\nOSR:", osr_list.tolist())
print("plain 4-bit sim:", np.round(plain, 1).tolist(), " theory:", np.round(th_plain, 1).tolist())
print("SD 1-bit   sim:", np.round(sd, 1).tolist(), " theory:", np.round(th_sd, 1).tolist())

# ---------------------------------------------------------------------------
# Section III-F: receiver noise budget (Friis) and capacity
# ---------------------------------------------------------------------------
def db2lin(x): return 10 ** (x / 10)
stages = [("LNA", 1.0, 20.0), ("Mixer", 8.0, 10.0), ("IF amplifier", 10.0, 30.0)]
def friis(st):
    F, G = 0.0, 1.0
    for i, (_, nf, g) in enumerate(st):
        F += db2lin(nf) if i == 0 else (db2lin(nf) - 1) / G
        G *= db2lin(g)
    return 10 * np.log10(F)
nf_lna, nf_nolna = friis(stages), friis(stages[1:])
B = 20e6
print(f"\nFriis: NF with LNA = {nf_lna:.2f} dB, without LNA = {nf_nolna:.2f} dB")
pr = np.linspace(-110, -60, 300)
fig, ax = plt.subplots(figsize=(3.45, 2.2))
for nf, c, lab in [(nf_lna, NAVY, f"with LNA (NF = {nf_lna:.1f} dB)"), (nf_nolna, RED, f"without LNA (NF = {nf_nolna:.1f} dB)")]:
    snr_db = pr - (-174 + 10 * np.log10(B) + nf)
    ax.plot(pr, B * np.log2(1 + db2lin(snr_db)) / 1e6, color=c, label=lab)
    s90 = -90 - (-174 + 10 * np.log10(B) + nf)
    print(f"  NF={nf:.2f} dB: Pr=-90 dBm -> SNR={s90:.2f} dB, C={B*np.log2(1+db2lin(s90))/1e6:.1f} Mbit/s")
ax.axvline(-90, color=GREY, ls=":", lw=1)
ax.set_xlabel(r"Received power $P_r$ [dBm]"); ax.set_ylabel("Capacity [Mbit/s]")
ax.legend(loc="upper left", framealpha=0.95); ax.text(-89.3, 5, r"$P_r=-90$ dBm", fontsize=6.5, color="#444")
save(fig, "fig_receiver_capacity.png")

# ---------------------------------------------------------------------------
# Section III-G: Monte Carlo tolerance analysis of the fifth-order filter (Fig. 14)
# ---------------------------------------------------------------------------
R = 10e3
design = dict(C0=795.8e-12, C11=983.6e-12, C12=643.8e-12, C21=2575e-12, C22=245.9e-12)
e24 = dict(C0=820e-12, C11=1000e-12, C12=620e-12, C21=2700e-12, C22=240e-12)
f = np.logspace(3, 5.3, 1500); s = 2j * np.pi * f
def H(p, r):
    """p: capacitor dict, r: list of 5 resistor values (first-order R, R1/R2 of each SK stage)."""
    h0 = 1 / (1 + s * r[0] * p["C0"])
    sk = lambda R1, R2, C1, C2: 1 / (s ** 2 * R1 * R2 * C1 * C2 + s * C2 * (R1 + R2) + 1)
    return h0 * sk(r[1], r[2], p["C11"], p["C12"]) * sk(r[3], r[4], p["C21"], p["C22"])
def metrics(h):
    g = 20 * np.log10(np.abs(h))
    f3 = f[np.argmax(g < -3)]
    return f3, g[(f < 15e3)].max(), np.interp(28e3, f, g), g
Rn = [R] * 5
f3_d, pk_d, a28_d, g_d = metrics(H(design, Rn))
f3_e, pk_e, a28_e, g_e = metrics(H(e24, Rn))
runs = []
for _ in range(1000):
    p = {k: v * (1 + rng.uniform(-0.05, 0.05)) for k, v in e24.items()}       # 5 % capacitors
    r = [R * (1 + rng.uniform(-0.01, 0.01)) for _ in range(5)]                 # 1 % resistors
    runs.append(metrics(H(p, r)))
f3s = np.array([m[0] for m in runs]); pks = np.array([m[1] for m in runs]); a28s = np.array([m[2] for m in runs])
G = np.array([m[3] for m in runs])
print(f"\nDesign values: f-3dB={f3_d/1e3:.2f} kHz, max passband gain={pk_d:.3f} dB, A(28k)={a28_d:.2f} dB")
print(f"E24 values:    f-3dB={f3_e/1e3:.2f} kHz, max passband gain={pk_e:.3f} dB, A(28k)={a28_e:.2f} dB")
print(f"MC (1000): f-3dB {f3s.min()/1e3:.2f}-{f3s.max()/1e3:.2f} kHz (std {f3s.std()/1e3:.2f}), "
      f"peak gain max {pks.max():.2f} dB, A(28k) {a28s.max():.2f} to {a28s.min():.2f} dB")
print(f"  fraction with f-3dB within +-5 %: {np.mean(np.abs(f3s-20e3)<1e3)*100:.1f} %")
fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.8))
for ax, lim in zip(axs, [(1e3, 2e5, -60, 3), (8e3, 3.2e4, -18, 2)]):
    m = (f >= lim[0]) & (f <= lim[1])
    ax.fill_between(f[m] / 1e3, G.min(0)[m], G.max(0)[m], color=NAVY, alpha=0.18, lw=0, label="1000 MC runs (envelope)")
    ax.semilogx(f[m] / 1e3, g_d[m], color="k", lw=1.4, label="design values")
    ax.semilogx(f[m] / 1e3, g_e[m], color=RED, lw=1.3, ls="--", label="E24 values")
    ax.set_xlim(lim[0] / 1e3, lim[1] / 1e3); ax.set_ylim(lim[2], lim[3]); ax.set_xlabel("Frequency [kHz]")
axs[0].set_ylabel("Gain [dB]"); axs[1].set_ylabel("Gain [dB]"); axs[0].legend(loc="lower left", fontsize=6.5, framealpha=0.95)
axs[1].axhline(-3, color=GREY, ls=":", lw=1); axs[1].axvline(28, color=GREY, ls=":", lw=1)
axs[0].set_title("(a) overall response", fontsize=8, loc="left"); axs[1].set_title("(b) band edge", fontsize=8, loc="left")
from matplotlib.ticker import ScalarFormatter, NullFormatter
for ax in axs:
    ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
axs[1].set_xticks([10, 15, 20, 28])
fig.tight_layout(); save(fig, "fig_filter_tolerance.png")

# alias rejection of the same filter if the converter oversamples 4x (fs = 192 kHz)
for fs_ in (48e3, 192e3):
    fa = fs_ - 20e3
    print(f"alias band edge for fs={fs_/1e3:.0f} kHz: {fa/1e3:.0f} kHz, attenuation "
          f"{10*np.log10(1+(fa/20e3)**10):.1f} dB (ideal 5th-order Butterworth)")