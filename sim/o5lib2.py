"""simulator v2, following system specification The default path reproduces o5lib.run (same random draws).
Adds:
  run(..., est='rms')      random-max sampling: keep the probe with the best statistic (RMS-RSRP with stat='rsrp')
  run(..., est='map')      E17: same ACK probing as CSM, but the final configuration comes from a MAP fit of the
                           cascaded channel to the probe ACKs under the true FBL model (fit_map)
  run(..., stat='vote')    RFocus vote: bit = 1{RSRP > running median (dB tracker)}
  run_search(...)          ACK-only incumbent search: each probe changes m elements of the incumbent (m = N: RMS-ACK,
                           small m: ACK hill climbing) and is sent at the incumbent's certified rate + delta; ACK -> adopt
  cfg tau_c                AR(1) channel, correlation time tau_c slots (None: quasi-static)
  cfg delay                feedback reaches the learner / rate control D slots late (parallel HARQ processes)
  cfg rician               Rician factor of the cascaded channel (LoS part with unknown random phases)
  cfg r0_off_db            error of the long-term SNR used for the first rate
  outputs                  tpp (mean transmissions per completed packet), bins (goodput per bin), curve (SNR gain of
                           the current estimate after given numbers of probes)"""
import numpy as np
from collections import deque
from scipy.stats import norm

DEF = dict(N=64, K=4, n_cu=500, beta0=1.0, beta1=0.05, snr0=0.75, L=4, T_tot=3000, n_ch=200, d=0.5,
           mcs=None, e_a2n=0.0, e_n2a=0.0, rsrp_sigma=1.0, tau_c=None, delay=0, rician=None, r0_off_db=0.0, bin=100, q_data=0.1)
MCS_256 = np.array([0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.6953, 1.9141, 2.1602, 2.4063, 2.5703,
                    2.7305, 3.0293, 3.3223, 3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152, 5.3320, 5.5547,
                    5.8906, 6.2266, 6.5703, 6.9141, 7.1602, 7.4063])


def cfg_of(**kw):
    c = dict(DEF); c.update(kw); return c


def align(h0, h, ph, K, beta0):
    ref = np.angle(h0)[:, None] if beta0 > 0 else np.angle(h.sum(1))[:, None]
    th = np.mod(np.round((ref - np.angle(h)) / (2 * np.pi / K)), K).astype(int)
    for _ in range(3):
        tot = h0 + (h * ph[th]).sum(1)
        th = np.mod(np.round((np.angle(tot)[:, None] - np.angle(h)) / (2 * np.pi / K)), K).astype(int)
    return th


def make_env(cfg, seed):
    rng = np.random.default_rng(seed)
    N, K, n_ch, b0, b1 = cfg["N"], cfg["K"], cfg["n_ch"], cfg["beta0"], cfg["beta1"]
    h0 = np.sqrt(b0 / 2) * (rng.standard_normal(n_ch) + 1j * rng.standard_normal(n_ch))
    hs = np.sqrt(b1 / 2) * (rng.standard_normal((n_ch, N)) + 1j * rng.standard_normal((n_ch, N)))
    hl = np.zeros_like(hs)
    if cfg["rician"] is not None:
        kr = cfg["rician"]
        hl = np.sqrt(b1 * kr / (kr + 1)) * np.exp(1j * 2 * np.pi * rng.random((n_ch, N)))
        hs = hs / np.sqrt(kr + 1)
    ph = np.exp(1j * 2 * np.pi * np.arange(K) / K)
    mean_rand = cfg["snr0"] * (b0 + N * b1)
    env = dict(h0=h0, hs=hs, hl=hl, h=hl + hs, ph=ph, mean_rand=mean_rand,
               r0=np.log2(1 + mean_rand * 10 ** (cfg["r0_off_db"] / 10)))
    env["theta_csi"] = align(h0, env["h"], ph, K, b0)
    return env


def gain(cfg, env, theta):
    return cfg["snr0"] * np.abs(env["h0"] + (env["h"] * env["ph"][theta]).sum(-1)) ** 2


def ack_prob(n_cu, g, r):
    c = np.log2(1 + g)
    v = (1 - 1 / (1 + g) ** 2) * np.log2(np.e) ** 2
    return norm.cdf((c - r) / np.sqrt(v / n_cu + 1e-12))


class Channel:
    """Local copy of the environment; evolves as AR(1) when cfg['tau_c'] is set (separate random stream)."""

    def __init__(self, cfg, env, seed):
        self.cfg, self.e = cfg, dict(env)
        self.e["h0"], self.e["hs"] = env["h0"].copy(), env["hs"].copy()
        self.e["h"] = self.e["hl"] + self.e["hs"]
        self.tv = cfg["tau_c"] is not None
        if self.tv:
            self.a = np.exp(-1.0 / cfg["tau_c"]); self.rng = np.random.default_rng(seed + 999)
            kr = cfg["rician"]; self.vs = cfg["beta1"] / (kr + 1) if kr is not None else cfg["beta1"]

    def step(self):
        if not self.tv:
            return False
        a, b, rng, e = self.a, np.sqrt(1 - self.a ** 2), self.rng, self.e
        n_ch, N = e["hs"].shape
        e["h0"] = a * e["h0"] + b * np.sqrt(self.cfg["beta0"] / 2) * (rng.standard_normal(n_ch) + 1j * rng.standard_normal(n_ch))
        e["hs"] = a * e["hs"] + b * np.sqrt(self.vs / 2) * (rng.standard_normal((n_ch, N)) + 1j * rng.standard_normal((n_ch, N)))
        e["h"] = e["hl"] + e["hs"]
        return True

    def gain(self, theta):
        return gain(self.cfg, self.e, theta)

    def csi(self):
        return align(self.e["h0"], self.e["h"], self.e["ph"], self.cfg["K"], self.cfg["beta0"])


def _rate(mcs, r):
    if mcs is None:
        return r
    return mcs[np.clip(np.searchsorted(mcs, r, "right") - 1, 0, len(mcs) - 1)]


def _rate_up(mcs, r):
    """Smallest table rate >= r (the probe of the ACK search must sit strictly above the certified rate, so with a
    discrete table the increment is rounded up to the next MCS instead of down to the certified one)."""
    if mcs is None:
        return r
    return mcs[np.clip(np.searchsorted(mcs, r - 1e-9, "left"), 0, len(mcs) - 1)]


_GT = {}


def genie_rate(cfg, g):
    """Full-CSI rate choice: for a known SNR g, the rate (continuous grid or MCS table) maximising the renewal goodput of
    HARQ-CC with L transmissions, ACK->NACK / NACK->ACK feedback errors included. Table over the SNR in dB."""
    key = (cfg["n_cu"], cfg["L"], cfg["e_a2n"], cfg["e_n2a"], None if cfg["mcs"] is None else tuple(cfg["mcs"]))
    if key not in _GT:
        gdb = np.arange(-20.0, 45.0, 0.05)
        rr = np.arange(0.01, 12.0, 0.01) if cfg["mcs"] is None else np.asarray(cfg["mcs"])
        G = 10 ** (gdb[:, None] / 10); R = rr[None, :]
        ea, en = cfg["e_a2n"], cfg["e_n2a"]
        a = np.ones_like(G * R); b = np.zeros_like(a); slots = np.zeros_like(a); dlv = np.zeros_like(a)
        for k in range(1, cfg["L"] + 1):
            slots += a + b
            p = ack_prob(cfg["n_cu"], k * G, R)
            last = k == cfg["L"]
            dec = a * p
            dlv += b * (1 - ea) + dec * (1 - ea) + ((b * ea + dec * ea) if last else 0)
            nb = (b * ea + dec * ea) if not last else 0 * a
            na = (a * (1 - p) * (1 - en)) if not last else 0 * a
            a, b = na, nb
        thr = R * dlv / slots
        _GT[key] = (gdb, rr[thr.argmax(1)])
    gdb, rt = _GT[key]
    return rt[np.clip(np.round((10 * np.log10(np.maximum(g, 1e-6)) - gdb[0]) / 0.05).astype(int), 0, len(gdb) - 1)]


def fit_map(cfg, env, TH, RR, YY, MM, iters=300, lr=0.05):
    """E17 ACK-fed channel estimation. Given probe configurations TH (B, P, N) (phase indices), their
    rates RR (B, P), the observed first-transmission bits YY (B, P) and a validity mask MM (B, P), fit the cascaded
    channel c = [h0, h_1..h_N] (snr0 absorbed) by maximum a posteriori under the exact model the simulator uses:
    P(bit = 1) = e_n2a + (1 - e_a2n - e_n2a) Phi(z), z = (C(gamma) - R) / sqrt(V(gamma)/n), gamma = |c^T x|^2, with the
    true large-scale prior c_0 ~ CN(0, snr0 beta0), c_i ~ CN(0, snr0 beta1). The estimator is thus given the model and the
    prior exactly (a generous baseline). Adam on the whitened parameters, two starts (spectral; first-order phases), the
    start with the higher posterior wins. Returns the aligned discrete configuration (B, N)."""
    from scipy.special import log_ndtr
    N, K, n, b0 = cfg["N"], cfg["K"], cfg["n_cu"], cfg["beta0"]
    ea, en = cfg["e_a2n"], cfg["e_n2a"]
    B = TH.shape[0]
    X = np.concatenate([np.ones(TH.shape[:2] + (1,), complex), env["ph"][TH]], -1)        # (B, P, N+1)
    sd = np.sqrt(cfg["snr0"] * np.r_[max(b0, 0.0), np.full(N, cfg["beta1"])])            # prior std
    use0 = b0 > 0
    if not use0:
        sd[0] = 0.0
    Y = YY.astype(float); M = MM.astype(float); cnt = np.maximum(M.sum(1), 1.0)
    L2E = np.log2(np.e)

    XH = np.ascontiguousarray(X.conj().transpose(0, 2, 1))                                # (B, N+1, P)

    def post(c):
        s = np.matmul(X, c[:, :, None])[:, :, 0]; gm = s.real ** 2 + s.imag ** 2
        C = np.log2(1 + gm); V = (1 - 1 / (1 + gm) ** 2) * L2E ** 2; sg = np.sqrt(V / n + 1e-12)
        z = (C - RR) / sg
        if ea == 0 and en == 0:
            ll = Y * log_ndtr(z) + (1 - Y) * log_ndtr(-z)
            lphi = -0.5 * z ** 2 - 0.5 * np.log(2 * np.pi)
            dz = Y * np.exp(lphi - log_ndtr(z)) - (1 - Y) * np.exp(lphi - log_ndtr(-z))
        else:
            p = np.clip(en + (1 - ea - en) * norm.cdf(z), 1e-12, 1 - 1e-12)
            ll = Y * np.log(p) + (1 - Y) * np.log(1 - p)
            dz = (1 - ea - en) * norm.pdf(z) * (Y / p - (1 - Y) / (1 - p))
        Cp = L2E / (1 + gm); Vp = 2 * (1 + gm) ** -3 * L2E ** 2; sp = Vp / (2 * n * sg)
        dg = dz * (Cp - z * sp) / sg * M                                                    # dl/dgamma
        u = np.where(sd > 0, c / np.where(sd > 0, sd, 1), 0)
        J = (ll * M).sum(1) / cnt - (np.abs(u) ** 2).sum(1) / cnt
        gc = np.matmul(XH, (dg * s)[:, :, None])[:, :, 0] / cnt[:, None]                  # dJ/dc* (likelihood part)
        gu = sd * gc - u / cnt[:, None]
        return J, gu

    def adam(c):
        u = np.where(sd > 0, c / np.where(sd > 0, sd, 1), 0).astype(complex)
        m1 = np.zeros_like(u); m2r = np.zeros(u.shape); m2i = np.zeros(u.shape)
        for it in range(1, iters + 1):
            _, g = post(sd * u)
            a = lr * 0.5 * (1 + np.cos(np.pi * it / iters)) + 1e-3
            m1 = 0.9 * m1 + 0.1 * g
            m2r = 0.999 * m2r + 0.001 * g.real ** 2; m2i = 0.999 * m2i + 0.001 * g.imag ** 2
            mh = m1 / (1 - 0.9 ** it)
            u = u + a * (mh.real / (np.sqrt(m2r / (1 - 0.999 ** it)) + 1e-8) + 1j * mh.imag / (np.sqrt(m2i / (1 - 0.999 ** it)) + 1e-8))
            if not use0:
                u[:, 0] = 0
        c = sd * u
        return c, post(c)[0]

    def scaled(dirn):
        """Scale a direction to the best posterior over a grid."""
        best_c, best_J = None, np.full(B, -np.inf)
        for a in np.geomspace(0.05, 5.0, 25):
            c = dirn * a; J = post(c)[0]
            better = J > best_J
            best_J = np.where(better, J, best_J)
            best_c = c if best_c is None else np.where(better[:, None], c, best_c)
        return best_c

    w = (Y - (Y * M).sum(1, keepdims=True) / cnt[:, None]) * M
    Msp = np.matmul(XH * w[:, None, :], X).conj()                                          # sum_p w x x^H
    Msp = Msp * sd[None, :, None] * sd[None, None, :]                                      # whitened
    ev, evec = np.linalg.eigh(Msp)
    d1 = sd * evec[:, :, -1]
    d1 = d1 / np.maximum(np.sqrt((np.abs(d1 / np.where(sd > 0, sd, 1)) ** 2).sum(1, keepdims=True) / (N + use0)), 1e-12)
    fo = np.matmul(XH, w[:, :, None])[:, :, 0]                                            # first-order phases
    d2 = sd * np.exp(1j * np.angle(fo))
    if not use0:
        d2[:, 0] = 0
    starts = [adam(scaled(d1)), adam(scaled(d2))]
    c = np.where((starts[0][1] >= starts[1][1])[:, None], starts[0][0], starts[1][0])
    return align(c[:, 0], c[:, 1:], env["ph"], K, b0)


def run(cfg, env, learn=False, qL=0.1, retx="same", stat="ack", est="csm", base=None, P=256, rho=1.0, seed=0, curve=None):
    g_rng = np.random.default_rng(seed)
    ch = Channel(cfg, env, seed)
    N, K, n_ch, d, L, T, D = cfg["N"], cfg["K"], cfg["n_ch"], cfg["d"], cfg["L"], cfg["T_tot"], cfg["delay"]
    mcs = cfg["mcs"]
    r = np.full(n_ch, env["r0"])
    q = np.full(n_ch, qL if (learn or base == "hop") else cfg.get("q_data", 0.1))
    learning = np.full(n_ch, learn)
    fs = np.full(n_ch, base == "csi"); step = d * q.copy()
    S = np.zeros((n_ch, N, K)); C = np.zeros((n_ch, N, K)); Q = np.zeros((n_ch, N, K)); probes = np.zeros(n_ch, int)
    t_sw = np.full(n_ch, T if learn else 0)
    theta_fix = env["theta_csi"].copy() if base in ("csi", "csi_g") else g_rng.integers(0, K, (n_ch, N))
    anchor = theta_fix.copy()
    rnd = np.zeros(n_ch, int); Gam = np.zeros(n_ch); r_pkt = np.zeros(n_ch); got = np.zeros(n_ch, bool)
    tot = np.zeros(n_ch); drops = 0; pkts = 0; ntx = 0
    off = g_rng.random(n_ch)
    best = np.full(n_ch, -np.inf); best_th = anchor.copy()
    med = np.full(n_ch, 10 * np.log10(env["mean_rand"] * np.log(2)))   # RFocus running median (dB)
    pc = np.zeros(n_ch, int)
    cps = list(curve or []); cur = np.full((n_ch, len(cps)), np.nan)
    nb = T // cfg["bin"]; bins = np.zeros(nb)
    pend = deque()
    if est == "map":
        TH_s = np.zeros((n_ch, P, N), np.int8); R_s = np.zeros((n_ch, P)); Y_s = np.zeros((n_ch, P), bool); n_s = np.zeros(n_ch, int)

    def current_est():
        return best_th if est == "rms" else (S / np.maximum(C, 1)).argmax(-1)

    def apply(first, obs, probe, th, x, g, rp=None):
        nonlocal r, step, fs, S, C, Q, best, best_th, med
        if learn and est == "map":
            rec = probe & (n_s < P)
            if rec.any():
                ii = np.nonzero(rec)[0]; kk = n_s[ii]
                TH_s[ii, kk] = th[ii]; R_s[ii, kk] = rp[ii]; Y_s[ii, kk] = obs[ii]; n_s[ii] += 1
        if learn:
            if stat == "vote":
                gd = 10 * np.log10(g)
                x = (gd > med).astype(float)
                med = np.where(probe, med + 0.25 * (2 * x - 1), med)
            if est == "rms":
                better = probe & (x > best)
                best = np.where(better, x, best)
                best_th = np.where(better[:, None], th, best_th)
            oh = (th[:, :, None] == np.arange(K)) * probe[:, None, None]
            S += oh * x[:, None, None]; C += oh; Q += oh * (x * x)[:, None, None]
            pc[:] += probe
        up = np.where(fs, step, d * q)
        r = np.where(first & obs, r + up, r)
        step = np.where(first & obs & fs, step * 2, step)
        r = np.where(first & ~obs, r - d * (1 - q), r)
        fs = fs & ~(first & ~obs)
        r = np.clip(r, 0.05, 12.0)

    for t in range(T):
        if ch.step() and base in ("csi", "csi_g"):
            theta_fix = ch.csi()
        first = rnd == 0
        th = theta_fix
        if base == "hop":
            th = g_rng.integers(0, K, (n_ch, N))
        probe = np.zeros(n_ch, bool)
        if learn and learning.any():
            rand_th = g_rng.integers(0, K, (n_ch, N))
            probe = learning & first
            pth = np.where(g_rng.random((n_ch, N)) < rho, rand_th, anchor) if rho < 1 else rand_th
            th = np.where(probe[:, None], pth, th)
            re = learning & ~first
            if retx == "hop":
                th = np.where(re[:, None], rand_th, th)
            elif retx == "rescue" and re.any():
                th = np.where(re[:, None], current_est(), th)
        g = ch.gain(th)
        r_pkt = np.where(first, genie_rate(cfg, g) if base == "csi_g" else _rate(mcs, r), r_pkt)
        Gam = np.where(first, g, Gam + g)
        got = np.where(first, False, got)
        dec = got | (g_rng.random(n_ch) < ack_prob(cfg["n_cu"], Gam, r_pkt))
        got = dec
        u = g_rng.random(n_ch)
        obs = np.where(dec, u >= cfg["e_a2n"], u < cfg["e_n2a"])
        x = None
        if learn:
            if stat == "ack":
                x = obs.astype(float)
            elif stat == "rsrp":
                x = g
            elif stat == "rsrpq":
                x = 10 ** ((np.round(10 * np.log10(g) + off + cfg["rsrp_sigma"] * g_rng.standard_normal(n_ch)) - off) / 10)
            probes += probe
        pend.append((first, obs, probe, th, x, g, r_pkt))
        if len(pend) > D:
            apply(*pend.popleft())
            if cps:
                for j, cp in enumerate(cps):
                    hit = (pc == cp) & np.isnan(cur[:, j])
                    if hit.any():
                        cur[hit, j] = 10 * np.log10(ch.gain(current_est())[hit] / env["mean_rand"])
        done = obs | (rnd + 1 == L)
        delivered = done * got * r_pkt
        tot += delivered
        if t // cfg["bin"] < nb:
            bins[t // cfg["bin"]] += delivered.sum()
        drops += int((done & ~got).sum()); pkts += int(done.sum()); ntx += int(((rnd + 1) * done).sum())
        rnd = np.where(done, 0, rnd + 1)
        if learn:
            sw = learning & done & (probes >= P)
            if sw.any():
                theta_fix = theta_fix.copy()
                if est == "map":
                    ii = np.nonzero(sw)[0]
                    theta_fix[ii] = fit_map(cfg, env, TH_s[ii].astype(int), R_s[ii], Y_s[ii], np.arange(P)[None, :] < n_s[ii, None])
                else:
                    theta_fix[sw] = current_est()[sw]
                learning[sw] = False; q[sw] = cfg.get("q_data", 0.1); fs[sw] = True; step[sw] = d * cfg.get("q_data", 0.1); t_sw[sw] = t + 1
    fdb = 10 * np.log10(ch.gain(theta_fix) / env["mean_rand"])
    return dict(gp=tot / T, fdb=fdb, drop=drops / max(pkts, 1), tsw=t_sw.mean(), tpp=ntx / max(pkts, 1),
                bins=bins / (cfg["bin"] * n_ch), curve=cur)


def run_search(cfg, env, P=512, m=64, delta=0.1, decay=0.0, seed=0, curve=None, comparator="ack", rescue="inc", hyst=0.0, q0=None, q1=None, adapt=None, confirm=False, stop=None, pair=False, qs=0.1, rb0=None, stale="use"):
    """stale (feedback delay D > 0; added 11-30 night): what to do with a delayed result whose candidate was drawn from
    an incumbent that has been replaced since. 'use' = apply it as if fresh (the original behaviour); 'ignore' = drop
    it (all comparators); 'cert' (ACK comparators) = adopt a delayed ACK only if its probe rate beats the current
    certified rate, and back off R_b only on NACKs of probes drawn from the current incumbent."""
    """stop=(W, c): online stopping. a = exponentially weighted acceptance rate of the probes (window W). Keep searching
    while c * a * delta * T_remaining > (1 - a) * R_b (expected rate gain over the rest of the horizon versus the cost of
    a rejected probe); P is then only a cap."""
    """adapt=(W, dmin): halve the rate margin after W consecutive rejected probes (floor dmin).
    confirm: a candidate that passes is sent once more at the same rate and adopted only on a second ACK (delay 0 only)."""
    """q0, q1: annealed probe NACK target. The certified-rate rule (ACK: rate + delta, NACK: - decay) is an OLLA loop
    with NACK target delta / (delta + decay); here decay = delta (1 - q) / q with q moving linearly from q0 to q1
    over the P probes."""
    """comparator='ack_oracle': diagnostic, probes sent at C(true incumbent SNR) + delta (isolates rate certification).
    hyst (dB): RSRP comparators adopt only if the candidate beats the incumbent by hyst; the incumbent's stored power is
    refreshed (running mean) whenever the incumbent itself is transmitted while searching."""
    """ACK-only incumbent search (RMS-ACK for m = N, ACK hill climbing for small m), rescue retransmissions with the
    incumbent, then the incumbent with OLLA 10% and fast start from its certified rate.
    comparator='rsrp' / 'rsrpq': greedy search with RSRP comparisons (candidate adopted if its reported power beats the
    incumbent's), data rate from OLLA 10% throughout (feedback-rich reference, as in greedy SNR-feedback schemes).
    rescue='cand': retransmissions repeat the candidate (ablation of the rescue).
    comparator='ack_olla' (ablation, no certified rate): probes at the OLLA rate (target qs during the search), adopt on
    ACK; the naive "keep the candidate if its packet got through".
    pair: RSRP comparators compare the candidate with a same-slot measurement of the incumbent (two reference signals per
    probe; the strongest form of the feedback-rich reference, needed when the channel varies)."""
    g_rng = np.random.default_rng(seed)
    ch = Channel(cfg, env, seed)
    N, K, n_ch, d, L, T, D = cfg["N"], cfg["K"], cfg["n_ch"], cfg["d"], cfg["L"], cfg["T_tot"], cfg["delay"]
    mcs = cfg["mcs"]
    inc = g_rng.integers(0, K, (n_ch, N)); Rb = np.full(n_ch, 0.05 if rb0 is None else max(0.05, rb0 * float(env["r0"])))
    cand = inc.copy()
    learning = np.ones(n_ch, bool); probes = np.zeros(n_ch, int); pc = np.zeros(n_ch, int)
    r = np.full(n_ch, env["r0"]); q = np.full(n_ch, cfg.get("q_data", 0.1)); fs = np.zeros(n_ch, bool); step = d * q.copy()
    rnd = np.zeros(n_ch, int); Gam = np.zeros(n_ch); r_pkt = np.zeros(n_ch); got = np.zeros(n_ch, bool)
    tot = np.zeros(n_ch); drops = 0; pkts = 0; ntx = 0; t_sw = np.full(n_ch, T)
    cps = list(curve or []); cur = np.full((n_ch, len(cps)), np.nan)
    nb = T // cfg["bin"]; bins = np.zeros(nb)
    pend = deque(); ver = np.zeros(n_ch, int)
    inc_g = np.full(n_ch, -np.inf); inc_n = np.zeros(n_ch); cnt_pr = [0, 0]
    dl = np.full(n_ch, float(delta)); fc = np.zeros(n_ch, int); pconf = np.zeros(n_ch, bool); crate = np.zeros(n_ch)
    acc = np.full(n_ch, 0.5)
    off = g_rng.random(n_ch) if comparator == "rsrpq" else None
    if comparator != "ack":
        fs[:] = False
    if comparator == "ack_olla":
        q[:] = qs; step = d * q.copy()

    def apply(first, obs, probe, c_th, rp, meas, on_inc, imeas=None, pver=None):
        nonlocal inc, Rb, r, step, fs, inc_g, inc_n, dl, fc, pconf, crate, acc, ver
        fresh = np.ones(n_ch, bool) if (pver is None or stale == "use") else (pver == ver)
        if comparator in ("ack", "ack_oracle"):
            if confirm:
                was = pconf.copy()
                win = probe & obs & was
                newp = probe & obs & ~was
                pconf = np.where(probe, newp, pconf)
                crate = np.where(newp, rp, crate)
                rej = probe & ~obs
            else:
                win = probe & obs
                rej = probe & ~obs
            if stale == "cert":
                win = win & (fresh | (rp > Rb + 1e-9)); rej = rej & fresh
            elif stale == "ignore":
                win = win & fresh; rej = rej & fresh
            inc = np.where(win[:, None], c_th, inc); ver = ver + win
            if q0 is not None:
                qt = q0 + (q1 - q0) * np.minimum(pc / max(P, 1), 1.0)
                dec = delta * (1 - qt) / qt
            else:
                dec = decay
            Rb = np.where(win, rp, np.where(rej, Rb - dec, Rb))
            if adapt is not None:
                fc = np.where(win, 0, np.where(rej, fc + 1, fc))
                hit = fc >= adapt[0]
                dl = np.where(hit, np.maximum(dl / 2, adapt[1]), dl)
                fc = np.where(hit, 0, fc)
            Rb = np.maximum(Rb, 0.05)
            ex = first & ~learning
        elif comparator == "ack_olla":
            win = probe & obs & fresh
            inc = np.where(win[:, None], c_th, inc); ver = ver + win
            ex = first
        else:
            win = probe & (meas > (imeas if pair else inc_g) * 10 ** (hyst / 10)) & fresh
            inc = np.where(win[:, None], c_th, inc); ver = ver + win
            ref = on_inc & ~win & np.isfinite(inc_g)
            inc_n = np.where(win, 1, np.where(ref, inc_n + 1, inc_n))
            with np.errstate(invalid="ignore"):
                inc_g = np.where(win, meas, np.where(ref, inc_g + (meas - inc_g) / np.maximum(inc_n, 1), inc_g))
            ex = first
        pc[:] += probe
        cnt_pr[0] += int(probe.sum()); cnt_pr[1] += int((probe & ~obs).sum())
        if stop is not None:
            acc = np.where(probe, acc + (obs.astype(float) - acc) / stop[0], acc)
        up = np.where(fs, step, d * q)
        r = np.where(ex & obs, r + up, r)
        step = np.where(ex & obs & fs, step * 2, step)
        r = np.where(ex & ~obs, r - d * (1 - q), r)
        fs = fs & ~(ex & ~obs)
        r = np.clip(r, 0.05, 12.0)

    for t in range(T):
        ch.step()
        first = rnd == 0
        probe = learning & first
        if probe.any():
            mask = np.zeros((n_ch, N), bool)
            if m >= N:
                mask[:] = True
            else:
                idx = np.argsort(g_rng.random((n_ch, N)), axis=1)[:, :m]
                np.put_along_axis(mask, idx, True, axis=1)
            new = g_rng.integers(0, K, (n_ch, N))
            cand = np.where((probe & ~pconf)[:, None], np.where(mask, new, inc), cand)
        th = np.where(probe[:, None], cand, inc)
        if rescue == "cand":
            th = np.where((learning & ~first)[:, None], cand, th)
        g = ch.gain(th)
        if comparator == "ack":
            rate_new = np.where(learning, np.where(pconf, crate, Rb + dl), _rate(mcs, r))
        elif comparator == "ack_oracle":
            rate_new = np.where(learning, np.log2(1 + ch.gain(inc)) + delta, _rate(mcs, r))
        else:
            rate_new = _rate(mcs, r)
        if mcs is not None and comparator in ("ack", "ack_oracle"):
            rate_new = np.where(learning, (_rate_up if comparator == "ack" else _rate)(mcs, rate_new), rate_new)
        r_pkt = np.where(first, rate_new, r_pkt)
        Gam = np.where(first, g, Gam + g)
        got = np.where(first, False, got)
        dec = got | (g_rng.random(n_ch) < ack_prob(cfg["n_cu"], Gam, r_pkt))
        got = dec
        u = g_rng.random(n_ch)
        obs = np.where(dec, u >= cfg["e_a2n"], u < cfg["e_n2a"])
        probes += probe
        meas = None
        if comparator == "rsrp":
            meas = g.copy()
        elif comparator == "rsrpq":
            meas = 10 ** ((np.round(10 * np.log10(g) + off + cfg["rsrp_sigma"] * g_rng.standard_normal(n_ch)) - off) / 10)
        imeas = None
        if pair and comparator in ("rsrp", "rsrpq"):
            gi = ch.gain(inc)
            imeas = gi if comparator == "rsrp" else 10 ** ((np.round(10 * np.log10(gi) + off + cfg["rsrp_sigma"] * g_rng.standard_normal(n_ch)) - off) / 10)
        pend.append((first, obs, probe, cand.copy(), r_pkt.copy(), meas, learning & ~probe & (rescue == "inc"), imeas, ver.copy()))
        if len(pend) > D:
            apply(*pend.popleft())
            if cps:
                for j, cp in enumerate(cps):
                    hit = (pc == cp) & np.isnan(cur[:, j])
                    if hit.any():
                        cur[hit, j] = 10 * np.log10(ch.gain(inc)[hit] / env["mean_rand"])
        done = obs | (rnd + 1 == L)
        delivered = done * got * r_pkt
        tot += delivered
        if t // cfg["bin"] < nb:
            bins[t // cfg["bin"]] += delivered.sum()
        drops += int((done & ~got).sum()); pkts += int(done.sum()); ntx += int(((rnd + 1) * done).sum())
        rnd = np.where(done, 0, rnd + 1)
        sw = learning & done & (probes >= P)
        if stop is not None:
            sw = sw | (learning & done & (pc >= stop[0]) & (stop[1] * acc * delta * (T - t) < (1 - acc) * Rb))
        if sw.any():
            learning[sw] = False; t_sw[sw] = t + 1; q[sw] = cfg.get("q_data", 0.1)
            if comparator in ("ack", "ack_oracle"):
                r[sw] = Rb[sw] if comparator == "ack" else np.log2(1 + ch.gain(inc))[sw]
                fs[sw] = True; step[sw] = d * cfg.get("q_data", 0.1)
    fdb = 10 * np.log10(ch.gain(inc) / env["mean_rand"])
    return dict(gp=tot / T, fdb=fdb, drop=drops / max(pkts, 1), tsw=t_sw.mean(), tpp=ntx / max(pkts, 1),
                bins=bins / (cfg["bin"] * n_ch), curve=cur, probe_nack=cnt_pr[1] / max(cnt_pr[0], 1))


def ci(x):
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))
