"""CBG-level HARQ feedback (system specification).

One TB per slot = G code blocks of n channel uses each, one rate per TB, RIS configuration per code block.
  fb='tb'  : one feedback bit (ACK iff every CB decoded); a NACK retransmits all G CBs.
  fb='cbg' : one bit per CB; only failed CBs are retransmitted.
One PDSCH per slot: a slot carries a new TB or a retransmission. HARQ-CC per CB, at most L transmissions per CB.
Goodput per slot: decoded CBs * R / G, summed over slots, divided by T (a retransmission slot counts in full).
Goodput per resource: decoded CBs * R / number of CB transmissions.
Data phase of every method: OLLA on the TB-level first-transmission bit (all CBs ACK), target q_data, fast start where
the method has a certified rate or full CSI.

Methods
  'fixed'  random configuration;  'csi' full-CSI phases + OLLA;  'csi_g' full-CSI phases + genie TB rate.
  'hill'   comparator 'ack' (proposed): probe slot = G candidates (fb='cbg') or one candidate on all CBs (fb='tb'),
           rate R_b + delta; adopt 'pick' (one accepted candidate) or 'merge' (union of the accepted changes);
           ctrl=True puts the incumbent in CB 0 as a control (fb='cbg' only).
           comparator 'rsrp' / 'rsrpq': RSRP per CB (fb='cbg': G reports per slot) or per slot (fb='tb'); data at the
           OLLA rate; adopt the best measured candidate if it beats the incumbent's reference by hyst dB (reference =
           control CB if ctrl, else the stored running mean of the incumbent's measurements).
  'csm'    stat 'ack' or 'rsrp': probe slot = G random configurations (fb='cbg') or one (fb='tb'), partial
           randomisation rho around a random anchor, probe rate from OLLA at target qL; conditional-sample-mean
           estimate; retransmissions use the current estimate."""
import numpy as np
from collections import deque
from o5lib2 import Channel, ack_prob, _rate, _rate_up

_GT = {}


def genie_rate_tb(cfg, g, G):
    """Full-CSI rate for a TB of G CBs with HARQ-CC (no feedback errors): maximises
    E[delivered] / E[slots], E[slots] = sum_k P(not all CBs decoded after k-1 transmissions)."""
    key = (cfg["n_cu"], cfg["L"], G, None if cfg["mcs"] is None else tuple(cfg["mcs"]))
    if key not in _GT:
        gdb = np.arange(-20.0, 45.0, 0.05)
        rr = np.arange(0.01, 12.0, 0.01) if cfg["mcs"] is None else np.asarray(cfg["mcs"])
        Gm = 10 ** (gdb[:, None] / 10); R = rr[None, :]
        miss = np.ones_like(Gm * R)          # P(a CB not decoded after k transmissions)
        slots = np.zeros_like(miss)
        for k in range(1, cfg["L"] + 1):
            slots += 1 - (1 - miss) ** G     # transmission k happens iff not all CBs decoded after k-1
            miss = miss * (1 - ack_prob(cfg["n_cu"], k * Gm, R))
        thr = R * (1 - miss) / slots
        _GT[key] = (gdb, rr[thr.argmax(1)])
    gdb, rt = _GT[key]
    return rt[np.clip(np.round((10 * np.log10(np.maximum(g, 1e-6)) - gdb[0]) / 0.05).astype(int), 0, len(gdb) - 1)]


def run_cbg(cfg, env, method="hill", G=4, fb="cbg", comparator="ack", stat="ack", P=256, m=4, delta=0.1, decay=0.005,
            adopt="pick", ctrl=False, hyst=0.0, qL=0.1, rho=1.0, seed=0, curve=None, cand="distinct", rule="any", data_fb=None):
    """cand='same' (fb='cbg', hill): one candidate on all G CBs, slot passes if any CB ('any') or every CB ('all') is
    acknowledged; isolates the multi-candidate test from the CBG HARQ mode (verification check. data_fb ('tb' / 'cbg'):
    HARQ feedback mode after the search (default: same as fb)."""
    rng = np.random.default_rng(seed)
    ch = Channel(cfg, env, seed)
    N, K, n_ch, d, L, T, D = cfg["N"], cfg["K"], cfg["n_ch"], cfg["d"], cfg["L"], cfg["T_tot"], cfg["delay"]
    mcs, n, qd = cfg["mcs"], cfg["n_cu"], cfg.get("q_data", 0.1)
    ea, en = cfg["e_a2n"], cfg["e_n2a"]
    cb = fb == "cbg"
    hill, csm = method == "hill", method == "csm"
    same = hill and cb and cand == "same"
    mix = data_fb is not None and (data_fb == "cbg") != cb   # HARQ mode changes at the switch to the data phase
    ackc = hill and comparator == "ack"
    ctrl = bool(ctrl and cb and hill)
    gidx = np.arange(G)

    # ---- state
    theta_fix = env["theta_csi"].copy() if method in ("csi", "csi_g") else rng.integers(0, K, (n_ch, N))
    inc = theta_fix.copy()                                  # hill incumbent (random start)
    anchor = theta_fix.copy()                               # csm anchor
    S = np.zeros((n_ch, N, K)) if csm else None; C = np.zeros((n_ch, N, K)) if csm else None
    Rb = np.full(n_ch, 0.05)
    learning = np.full(n_ch, hill or csm)
    r = np.full(n_ch, env["r0"])
    q = np.full(n_ch, qL if csm else qd)
    fs = np.full(n_ch, method == "csi"); step = d * q.copy()
    act = np.zeros((n_ch, G), bool); Gam = np.zeros((n_ch, G)); got = np.zeros((n_ch, G), bool); cnt = np.zeros((n_ch, G), int)
    r_pkt = np.zeros(n_ch); th = np.repeat(theta_fix[:, None, :], G, 1)
    probes = np.zeros(n_ch, int)
    off = rng.random(n_ch)
    inc_g = np.full(n_ch, -np.inf); inc_n = np.zeros(n_ch)
    tot = np.zeros(n_ch); deliv_ch = np.zeros(n_ch); ntx_ch = np.zeros(n_ch); drops = 0; ncb = 0
    nb = T // cfg["bin"]; bins = np.zeros(nb)
    pend = deque()
    cps = sorted(curve or []); cur = np.full((n_ch, len(cps)), np.nan)   # SNR gain (dB) of the configuration in use after t slots
    cnt_pr = [0, 0]; late = [0, 0, 0, 0]   # late (second half): candidate probes, candidate passes, probe slots, slots with a pass

    pend_r = deque()

    def est():
        return (S / np.maximum(C, 1)).argmax(-1)

    def olla(newtb, obs, tb_obs):
        """Rate control on a first transmission whose feedback has just arrived; the phase (search / data) is the
        current one, as in o5lib2.run_search."""
        nonlocal r, step, fs
        if hill and ackc:
            ex = newtb & ~learning
        else:
            ex = newtb.copy()
        if csm and cb:
            pl = ex & learning                                # probing: CB-level bits, target qL
            nA = obs.sum(1); nN = G - nA
            r = np.where(pl, r + d * (q * nA - (1 - q) * nN) / G, r)
            ex = ex & ~learning
        up_ = np.where(fs, step, d * q)
        r = np.where(ex & tb_obs, r + up_, r)
        step = np.where(ex & tb_obs & fs, step * 2, step)
        r = np.where(ex & ~tb_obs, r - d * (1 - q), r)
        fs = fs & ~(ex & ~tb_obs)
        r = np.clip(r, 0.05, 12.0)

    def meas_of(g):
        if comparator == "rsrp" or (csm and stat == "rsrp"):
            return g.copy()
        return 10 ** ((np.round(10 * np.log10(g) + off[:, None] + cfg["rsrp_sigma"] * rng.standard_normal(g.shape)) - off[:, None]) / 10)

    def learn(probe, obs1, cand, parent, rp, meas, is_late=False):
        """Delayed learner update. probe (n_ch,), obs1 (n_ch,G) first-transmission bits as reported, cand (n_ch,G,N)."""
        nonlocal inc, Rb, inc_g, inc_n, S, C
        if not probe.any():
            return
        if csm:
            x = obs1.astype(float) if stat == "ack" else meas
            use = probe[:, None] & (np.ones((1, G), bool) if cb else (gidx == 0)[None, :])
            for g in range(G):
                u = use[:, g]
                if not u.any():
                    continue
                oh = (cand[:, g, :, None] == np.arange(K)) * u[:, None, None]
                S += oh * x[:, g][:, None, None]; C += oh
            return
        cmask = np.ones((n_ch, G), bool)
        if ctrl:
            cmask[:, 0] = False
        if not cb or same:
            cmask[:, 1:] = False                              # one candidate per slot, on all CBs
        if ackc:
            okc = probe[:, None] & cmask & obs1               # accepted candidates
            if same:
                okc[:, 0] = probe & (obs1.any(1) if rule == "any" else obs1.all(1))
            ok_ctrl = probe & ctrl & obs1[:, 0] if ctrl else np.zeros(n_ch, bool)
            anyc = okc.any(1)
            if is_late:
                late[0] += int((probe[:, None] & cmask).sum()); late[1] += int(okc.sum()); late[2] += int(probe.sum()); late[3] += int((probe & (anyc | ok_ctrl)).sum())
            cnt_pr[0] += int((probe[:, None] & cmask).sum()); cnt_pr[1] += int((probe[:, None] & cmask & ~obs1).sum())
            if anyc.any():
                if adopt == "merge":
                    new = inc.copy()
                    order = rng.permutation(G)
                    for g in order:
                        ch_ = okc[:, g][:, None] & (cand[:, g] != parent)
                        new = np.where(ch_, cand[:, g], new)
                    inc = np.where(anyc[:, None], new, inc)
                else:
                    pick = np.argmax(np.where(okc, rng.random((n_ch, G)), -1.0), 1)
                    inc = np.where(anyc[:, None], cand[np.arange(n_ch), pick], inc)
            up = anyc | ok_ctrl
            Rb = np.where(probe & up, rp, np.where(probe & ~up, Rb - decay, Rb))
            Rb = np.maximum(Rb, 0.05)
        else:
            mm = np.where(probe[:, None] & cmask, meas, -np.inf)
            best = mm.argmax(1); bv = mm[np.arange(n_ch), best]
            ref = meas[:, 0] if ctrl else inc_g
            win = probe & np.isfinite(bv) & (bv > ref * 10 ** (hyst / 10))
            inc = np.where(win[:, None], cand[np.arange(n_ch), best], inc)
            inc_g = np.where(win, bv, np.where(probe & ctrl & ~win, ref, inc_g))
            inc_n = np.where(win, 1, inc_n)

    for t in range(T):
        if ch.step() and method in ("csi", "csi_g"):
            theta_fix = ch.csi()
        newtb = ~act.any(1)
        probe = learning & newtb
        # ---- configurations of this slot
        base = inc if hill else (est() if csm else theta_fix)
        th = np.repeat(np.where(learning[:, None], base, theta_fix if not hill else inc)[:, None, :], G, 1)
        cand = th.copy(); parent = inc.copy()
        if probe.any():
            if hill:
                for g in range(G):
                    if ((not cb or same) and g > 0) or (ctrl and g == 0):
                        continue
                    idx = np.argsort(rng.random((n_ch, N)), axis=1)[:, :m]
                    mask = np.zeros((n_ch, N), bool); np.put_along_axis(mask, idx, True, axis=1)
                    cand[:, g] = np.where(mask, rng.integers(0, K, (n_ch, N)), inc)
                if not cb or same:
                    cand[:, 1:] = cand[:, :1]
            else:
                for g in range(G if cb else 1):
                    rt = rng.integers(0, K, (n_ch, N))
                    cand[:, g] = np.where(rng.random((n_ch, N)) < rho, rt, anchor) if rho < 1 else rt
                if not cb:
                    cand[:, 1:] = cand[:, :1]
            th = np.where(probe[:, None, None], cand, th)
        # ---- rate of a new TB
        if method == "csi_g":
            rate_new = genie_rate_tb(cfg, ch.gain(theta_fix), G)
        elif ackc:
            rate_new = np.where(learning, _rate_up(mcs, Rb + delta), _rate(mcs, r))
        else:
            rate_new = _rate(mcs, r)
        r_pkt = np.where(newtb, rate_new, r_pkt)
        act = np.where(newtb[:, None], True, act)
        Gam = np.where(newtb[:, None], 0.0, Gam); got = np.where(newtb[:, None], False, got); cnt = np.where(newtb[:, None], 0, cnt)
        # ---- transmit
        g = np.stack([ch.gain(th[:, k]) for k in range(G)], 1)
        Gam = Gam + g * act; cnt = cnt + act; ntx_ch += act.sum(1)
        dec = got | (act & (rng.random((n_ch, G)) < ack_prob(n, Gam, r_pkt[:, None])))
        got = dec
        meas = meas_of(g) if (hill and not ackc) or (csm and stat == "rsrp") else None
        if hill and not ackc and learning.any():     # refresh the stored reference when the incumbent is sent
            ret = learning & ~newtb
            if ret.any():
                mi = meas[:, 0]
                inc_n = np.where(ret, inc_n + 1, inc_n)
                inc_g = np.where(ret & np.isfinite(inc_g), inc_g + (mi - inc_g) / np.maximum(inc_n, 1), np.where(ret, mi, inc_g))
        u = rng.random((n_ch, G))
        if mix:
            cbv = np.where(learning, cb, not cb)               # per-channel HARQ mode of this slot
            obs_c = np.where(dec, u >= ea, u < en) | ~act
            tbo_t = np.where(dec.all(1), u[:, 0] >= ea, u[:, 0] < en)
            tb_obs = np.where(cbv, obs_c.all(1), tbo_t)
            obs = np.where(cbv[:, None], obs_c, tbo_t[:, None])
        elif cb:
            obs = np.where(dec, u >= ea, u < en) | ~act       # bits of CBs not sent this slot are irrelevant
            tb_obs = obs.all(1)
        else:
            tb_true = dec.all(1)
            tb_obs = np.where(tb_true, u[:, 0] >= ea, u[:, 0] < en)
            obs = np.repeat(tb_obs[:, None], G, 1)
        # ---- learner (delayed by D)
        pend.append((probe, obs.copy(), cand, parent, r_pkt.copy(), meas, t >= T // 2))
        if len(pend) > D:
            learn(*pend.popleft())
        probes += probe
        # ---- OLLA on first transmissions, delayed by D like the learner (as o5lib2; fixed 11-30 night, see system specification)
        pend_r.append((newtb.copy(), obs.copy(), tb_obs.copy()))
        if len(pend_r) > D:
            olla(*pend_r.popleft())
        # ---- HARQ bookkeeping
        if mix:
            fin = tb_obs | (cnt.max(1) >= L)
            done = np.where(cbv[:, None], act & (obs | (cnt >= L)), act & fin[:, None])
            act = act & ~done
        elif cb:
            done = act & (obs | (cnt >= L))
            act = act & ~done
        else:
            fin = tb_obs | (cnt.max(1) >= L)
            done = act & fin[:, None]
            act = act & ~fin[:, None]
        dl = (done & got).sum(1) * r_pkt / G
        tot += dl; deliv_ch += (done & got).sum(1) * r_pkt
        if t // cfg["bin"] < nb:
            bins[t // cfg["bin"]] += dl.sum()
        drops += int((done & ~got).sum()); ncb += int(done.sum())
        # ---- switch to the data phase
        sw = learning & ~act.any(1) & (probes >= P)
        if sw.any():
            learning[sw] = False; q[sw] = qd; fs[sw] = True; step[sw] = d * qd
            if hill:
                theta_fix = np.where(sw[:, None], inc, theta_fix)
                if ackc:
                    r[sw] = Rb[sw]
                else:
                    fs[sw] = False
            else:
                theta_fix = np.where(sw[:, None], est(), theta_fix)
        if t + 1 in cps:
            cur[:, cps.index(t + 1)] = 10 * np.log10(ch.gain(np.where(learning[:, None], inc if hill else est() if csm else theta_fix, theta_fix)) / env["mean_rand"])
    fdb = 10 * np.log10(ch.gain(np.where(learning[:, None], inc if hill else est() if csm else theta_fix, theta_fix)) / env["mean_rand"])
    return dict(gp=tot / T, gpr=deliv_ch / np.maximum(ntx_ch, 1), fdb=fdb, drop=drops / max(ncb, 1),
                tpp=float(ntx_ch.sum()) / max(ncb, 1), bins=bins / (cfg["bin"] * n_ch), probe_nack=cnt_pr[1] / max(cnt_pr[0], 1),
                late_pass=late[1] / max(late[0], 1), late_slot_pass=late[3] / max(late[2], 1), curve=cur)
