
import streamlit as st
import numpy as np
import base64, io, wave, contextlib, json, math

APP_VERSION = "v2.3.3-fix (smart consensus + placement coach + QC)"

st.set_page_config(page_title=f"Bumblebeat — Heart-Sound Stability ({APP_VERSION})", page_icon="🐝", layout="centered")
st.title(f"Bumblebeat — Heart-Sound Stability ({APP_VERSION})")
st.caption("Bumblebeat is a general-wellness journaling app. Not for diagnosis, treatment, or disease monitoring. If you think you may be experiencing a medical emergency, call emergency services.")

# ---------------- WAV decoding & loudness normalization ----------------
def parse_wav_bytes(data: bytes):
    bio = io.BytesIO(data)
    with contextlib.closing(wave.open(bio, 'rb')) as wf:
        ch = wf.getnchannels(); sr = wf.getframerate(); sw = wf.getsampwidth(); n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 1:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128; full = 127.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.int32); full = 32767.0
    elif sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1,3)
        b = (a[:,0].astype(np.int32) | (a[:,1].astype(np.int32)<<8) | (a[:,2].astype(np.int32)<<16))
        sign = (b & 0x800000) != 0; b = b - (1<<24)*sign; arr = b; full = (1 << 23) - 1
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.int64); full = (1 << 31) - 1
    else:
        return None, None
    if ch > 1: arr = arr.reshape(-1, ch).mean(axis=1)
    x = (arr / full).astype(np.float32)
    # RMS normalization to target ~ -20 dBFS (rms ~ 0.1), anti-clipping
    rms = float(np.sqrt(np.mean(x**2)) + 1e-12)
    target = 0.1
    gain = target / rms
    peak = float(np.max(np.abs(x)) + 1e-12)
    max_gain = 0.98 / peak
    x = (x * min(gain, max_gain)).astype(np.float32)
    return x, int(sr)

# ---------------- FFT helpers ----------------
def bandpass_fft(x, sr, f1, f2):
    N = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, d=1.0/sr)
    mask = (freqs >= f1) & (freqs <= f2)
    Xf = np.zeros_like(X); Xf[mask] = X[mask]
    y = np.fft.irfft(Xf, n=N).astype(np.float32)
    return y

def moving_avg(x, win):
    if win <= 1: return x.copy()
    k = int(win)
    ker = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(x, ker, mode='same')

# ---------------- Autocorr-guided cycle segmentation ----------------
def estimate_rr(env, sr):
    min_bpm, max_bpm = 40, 140
    min_lag = int(sr * 60 / max_bpm)
    max_lag = int(sr * 60 / min_bpm)
    env_z = env - np.mean(env)
    ac = np.correlate(env_z, env_z, mode='full')[len(env_z)-1:]
    ac[:min_lag] = -np.inf
    if max_lag < len(ac): ac[max_lag:] = -np.inf
    lag = int(np.nanargmax(ac[min_lag:max_lag]) + min_lag)
    return max(lag, 1)

def segment_cycles(x, sr):
    lf = bandpass_fft(x, sr, 25.0, 120.0)
    env = np.abs(lf); env = moving_avg(env, int(0.02*sr))
    rr = estimate_rr(env, sr)
    if rr <= 0: return []
    th = np.percentile(env, 70)
    min_gap = max(int(0.6*rr), int(0.25*sr))
    max_gap = int(1.6*rr)
    peaks = []; i = 1; N = len(env)
    while i < N-1:
        if env[i] > th and env[i] >= env[i-1] and env[i] >= env[i+1]:
            if not peaks or (i - peaks[-1] > min_gap):
                peaks.append(i); i += min_gap; continue
        i += 1
    pk = [peaks[0]] if peaks else []
    for p in peaks[1:]:
        if (p - pk[-1]) < min_gap:
            if env[p] > env[pk[-1]]: pk[-1] = p
        elif (p - pk[-1]) <= max_gap:
            pk.append(p)
        else:
            pk.append(p)
    cycles = []
    for a, b in zip(pk[:-1], pk[1:]):
        if b <= a: continue
        seg = x[a:b]
        L = 512
        idx = np.linspace(0, len(seg)-1, L)
        seg_r = np.interp(idx, np.arange(len(seg)), seg).astype(np.float32)
        # per-cycle energy normalize
        e = float(np.sqrt(np.mean(seg_r**2)) + 1e-9)
        seg_r = seg_r / e
        cycles.append(seg_r)
    return cycles

# ---------------- Cycle alignment ----------------
def align_to_template(cycle, template):
    a = cycle.astype(np.float32)
    b = template.astype(np.float32)
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    A = np.fft.rfft(a); B = np.fft.rfft(b)
    xcorr = np.fft.irfft(A * np.conj(B))
    k = int(np.argmax(xcorr))
    return np.roll(a, k)

def iterative_template(cycles, rounds=2):
    if not cycles: return None
    T = np.median(np.stack(cycles, axis=0), axis=0).astype(np.float32)
    T = T / (np.linalg.norm(T) + 1e-9)
    for _ in range(rounds):
        aligned = [align_to_template(c, T) for c in cycles]
        T = np.median(np.stack(aligned, axis=0), axis=0).astype(np.float32)
        T = T / (np.linalg.norm(T) + 1e-9)
    return T

# ---------------- PCA whitening on residuals ----------------
def pca_fit(R, k=8):
    mu = np.mean(R, axis=0)
    Rc = R - mu
    U, S, Vt = np.linalg.svd(Rc, full_matrices=False)
    k = int(min(k, Rc.shape[0]-1, 32))
    if k <= 0:
        Vt_k = Vt[:1,:]; vars_k = (S[:1]**2) / max(1, Rc.shape[0]-1)
    else:
        Vt_k = Vt[:k,:]
        vars_k = (S[:k]**2) / max(1, Rc.shape[0]-1)
    return mu.astype(np.float32), Vt_k.astype(np.float32), vars_k.astype(np.float32)

def pca_mahalanobis(r, mu, Vt_k, vars_k):
    z = (r - mu).astype(np.float32)
    coeffs = Vt_k @ z
    denom = np.sqrt(np.maximum(vars_k, 1e-8))
    md = np.sqrt(np.sum((coeffs/denom)**2))
    return float(md)

# ---------------- Spectral features + whitening ----------------
def band_embed(x, sr, nfft=1024, hop=512, bands=16, fmin=20.0, fmax=600.0):
    if len(x) < nfft: x = np.pad(x, (0, nfft - len(x)))
    w = np.hanning(nfft).astype(np.float32)
    frames = max(1, (len(x)-nfft)//hop + 1)
    freqs = np.fft.rfftfreq(nfft, d=1.0/sr)
    edges = np.geomspace(fmin, fmax, bands+1)
    masks = [(freqs>=edges[i]) & (freqs<edges[i+1]) for i in range(bands)]
    E = np.zeros((frames, bands), dtype=np.float32)
    for i in range(frames):
        seg = x[i*hop:i*hop+nfft] * w
        P = (np.abs(np.fft.rfft(seg))**2).astype(np.float32)
        for b, m in enumerate(masks): E[i,b] = np.log1p(float(np.sum(P[m])))
    mu = E.mean(axis=0); sd = E.std(axis=0)
    feat = np.concatenate([mu, sd]).astype(np.float32)  # 32-D
    return feat, E

def spectral_whiten_stats(feat_list):
    F = np.stack(feat_list, axis=0)
    mu = F.mean(axis=0).astype(np.float32)
    sd = F.std(axis=0).astype(np.float32)
    sd = np.maximum(sd, 0.05)
    dists = [spectral_whiten_distance(f, mu, sd) for f in feat_list]
    d_med = float(np.median(np.array(dists, dtype=np.float32)))
    return mu, sd, d_med

def spectral_whiten_distance(feat, mu, sd):
    z = (feat - mu) / sd
    return float(np.sqrt(np.mean(z**2)))

# ---------------- Murmur ratio ----------------
def band_energy_ratio(x, sr, band_lo, band_hi, ref_lo=20.0, ref_hi=600.0):
    N = len(x)
    X = np.fft.rfft(x); P = np.abs(X)**2
    freqs = np.fft.rfftfreq(N, d=1.0/sr)
    ref = (freqs >= ref_lo) & (freqs <= ref_hi)
    band = (freqs >= band_lo) & (freqs <= band_hi)
    num = float(np.sum(P[band]) + 1e-12)
    den = float(np.sum(P[ref]) + 1e-12)
    return num / den

def murmur_ratio(x, sr):
    return float(band_energy_ratio(x, sr, 150.0, 600.0, 20.0, 600.0))

# ---------------- Token helpers ----------------
def pack_b64(arr: np.ndarray) -> str:
    return base64.b64encode(arr.astype(np.float32).tobytes()).decode("ascii")

def unpack_b64(s: str, dtype=np.float32) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s.encode("ascii")), dtype=dtype)

def pack_token(obj: dict) -> str:
    return base64.b64encode(json.dumps(obj).encode('utf-8')).decode('ascii')

def unpack_token(tok: str) -> dict:
    try:
        return json.loads(base64.b64decode(tok.encode('ascii')).decode('utf-8'))
    except Exception:
        return {}

# ---------------- Base score + gates ----------------
def combine_score(spec_sim, mres_sim, rr_energy_sim, h_sim, rr_delta, h_delta):
    sim = 0.35*mres_sim + 0.30*rr_energy_sim + 0.20*spec_sim + 0.15*h_sim
    gate_residual = False
    gate_murmur = False
    if rr_delta > 0.06:
        sim = min(sim, 0.89); gate_residual = True
    elif rr_delta > 0.03:
        sim = min(sim, 0.94); gate_residual = True
    if h_delta > 0.06:
        sim = min(sim, 0.89); gate_murmur = True
    elif h_delta > 0.03:
        sim = min(sim, 0.94); gate_murmur = True
    return float(sim), gate_residual, gate_murmur

def status_from_score(score, calib=None):
    thr_similar = 0.97
    thr_little = 0.93
    if calib and ('mean' in calib) and ('std' in calib) and calib['std'] is not None:
        mu = calib['mean']; sd = calib['std']
        thr_similar = max(0.90, min(0.985, mu - 0.2*sd))
        thr_little  = max(0.85, min(0.97,  mu - 0.6*sd))
    if score >= thr_similar: return "Consistent"
    if score >= thr_little: return "Slightly changed"
    return "Changed"

# ---------------- Affine calibration of similarity ----------------
def affine_calibrate(score01, tokobj):
    calib = tokobj.get("calib", {})
    hist = calib.get("scores", [])
    if not hist or len(hist) < 4:
        return score01, {"used": False}
    arr = np.array(hist, dtype=np.float32)
    mu = float(arr.mean()); p10 = float(np.percentile(arr, 10))
    if mu - p10 < 1e-3:
        return score01, {"used": False}
    a = (0.98 - 0.95) / (mu - p10)
    b = 0.98 - a * mu
    s2 = a * score01 + b
    s2 = max(0.80, min(0.995, s2))
    return s2, {"used": True, "a": a, "b": b, "mu": mu, "p10": p10}

# ---------------- Analyze single take (returns dict + QC/classification) ----------------
def analyze_once(tok, bytes_wav, min_cycles=12):
    tokobj = unpack_token(tok)
    req = ["T","mu_r","Vt_k","Vt_k_shape","vars_k","rr0_med","md0_med","spec_mu","spec_sd","spec_w0_med","murmur","calib"]
    if not all(k in tokobj for k in req): return None, "Bad token"
    x, sr = parse_wav_bytes(bytes_wav)
    if x is None: return None, "Bad WAV"
    cycles = segment_cycles(x, sr)
    n_cycles = len(cycles)
    if n_cycles < min_cycles:
        return {"qc":"too_few_cycles","n_cycles":n_cycles}, None

    T = unpack_b64(tokobj["T"]); mu_r = unpack_b64(tokobj["mu_r"])
    Vt_k_flat = unpack_b64(tokobj["Vt_k"]); k, L = tokobj["Vt_k_shape"]
    Vt_k = Vt_k_flat.reshape(k, L); vars_k = unpack_b64(tokobj["vars_k"])
    rr0_med = float(tokobj["rr0_med"]); md0_med = float(tokobj["md0_med"])
    spec_mu = unpack_b64(tokobj["spec_mu"]); spec_sd = unpack_b64(tokobj["spec_sd"])
    spec_w0_med = float(tokobj["spec_w0_med"]); h0 = float(tokobj["murmur"])

    rr_list = []; md_list = []
    for c in cycles:
        ca = align_to_template(c, T)
        coef = float(np.dot(ca, T)); proj = coef * T
        r = (ca - proj).astype(np.float32)
        num = float(np.sum((r)**2)); den = float(np.sum(ca**2) + 1e-12)
        rr_list.append(num/den)
        md_list.append(pca_mahalanobis(r, mu_r, Vt_k, vars_k))
    rr1_med = float(np.median(np.array(rr_list, dtype=np.float32)))
    md_med  = float(np.median(np.array(md_list, dtype=np.float32)))
    feat, _ = band_embed(x, sr)
    spec_w = spectral_whiten_distance(feat, spec_mu, spec_sd)
    h1 = float(murmur_ratio(x, sr))

    rr_delta = max(0.0, rr1_med - rr0_med)
    md_delta = max(0.0, md_med - md0_med)
    spec_delta = max(0.0, spec_w - spec_w0_med)
    h_delta = abs(h1 - h0)

    rr_energy_sim = math.exp(-6.0 * rr_delta)
    mres_sim = math.exp(-1.2 * md_delta)
    spec_sim = math.exp(-1.2 * spec_delta)
    h_sim = math.exp(-6.0 * h_delta)

    sim_raw, gate_residual, gate_murmur = combine_score(spec_sim, mres_sim, rr_energy_sim, h_sim, rr_delta, h_delta)
    sim_cal, dbg = affine_calibrate(sim_raw, tokobj)
    status = status_from_score(sim_cal, calib=tokobj.get("calib", {}))

    # Classification heuristics
    classification = "clean"
    coach = ""
    if rr_delta > 0.08 or md_delta > 0.8 or h_delta > 0.06:
        classification = "noisy_or_anomalous"
        coach = "Quiet room, steady hand, same spot. Retry with 3× short takes."
    elif spec_delta > 0.20 and rr_delta < 0.03 and h_delta < 0.03:
        classification = "placement_mismatch"
        coach = "Likely different spot/pressure. Nudge 1–2 cm; lighten pressure; match baseline location."

    return {
        "score_raw": float(sim_raw),
        "score": float(sim_cal),
        "status": status,
        "rr0_med": rr0_med, "rr1_med": rr1_med, "rr_delta": rr_delta,
        "md0_med": md0_med, "md_med": md_med, "md_delta": md_delta,
        "spec_w0_med": spec_w0_med, "spec_whiten_dist": spec_w, "spec_delta": spec_delta,
        "murmur0": h0, "murmur1": h1, "murmur_delta": h_delta,
        "gates": {"residual": gate_residual, "murmur": gate_murmur},
        "affine": dbg,
        "n_cycles": n_cycles,
        "qc": "ok",
        "class": classification,
        "coach": coach
    }, None

# ---------------- UI: Baseline ----------------
st.subheader("1) Create your baseline (3 WAVs)")
st.write("We’ll build an aligned template, residual PCA model, spectral whitening stats, and murmur baseline.")
bfiles = st.file_uploader("Baseline WAVs (3 files)", type=["wav"], accept_multiple_files=True, key="baseline")
colA, colB = st.columns(2)
with colA: build = st.button("Build baseline", type="primary")
with colB: clear = st.button("Clear baseline")

if "baseline_tok" not in st.session_state: st.session_state["baseline_tok"] = None

if clear:
    st.session_state["baseline_tok"] = None
    st.success("Baseline cleared.")

def make_baseline(files):
    cycles_all = []; feats_spec = []; mur_list = []
    for f in files:
        x, sr = parse_wav_bytes(f.read())
        if x is None: return None
        cycles = segment_cycles(x, sr)
        cycles_all += (cycles if cycles else [])
        feat, _ = band_embed(x, sr)
        feats_spec.append(feat)
        mur_list.append(murmur_ratio(x, sr))
    if not cycles_all or len(cycles_all) < 6:
        return None
    T = iterative_template(cycles_all, rounds=2)
    R = []
    for c in cycles_all:
        ca = align_to_template(c, T)
        coef = float(np.dot(ca, T)); proj = coef * T
        r = (ca - proj).astype(np.float32)
        R.append(r)
    R = np.stack(R, axis=0)
    mu_r, Vt_k, vars_k = pca_fit(R, k=8)
    md0_list = [pca_mahalanobis(r, mu_r, Vt_k, vars_k) for r in R]
    md0_med = float(np.median(np.array(md0_list, dtype=np.float32)))
    rr_list = []
    for c in cycles_all:
        ca = align_to_template(c, T)
        coef = float(np.dot(ca, T)); proj = coef * T
        num = float(np.sum((ca - proj)**2)); den = float(np.sum(ca**2) + 1e-12)
        rr_list.append(num/den)
    rr0_med = float(np.median(np.array(rr_list, dtype=np.float32)))
    spec_mu, spec_sd, spec_w0_med = spectral_whiten_stats(feats_spec)
    h0 = float(np.median(np.array(mur_list, dtype=np.float32)))
    tok = pack_token({
        "T": pack_b64(T),
        "mu_r": pack_b64(mu_r),
        "Vt_k": pack_b64(Vt_k.reshape(-1)),
        "Vt_k_shape": [int(Vt_k.shape[0]), int(Vt_k.shape[1])],
        "vars_k": pack_b64(vars_k),
        "md0_med": md0_med,
        "rr0_med": rr0_med,
        "spec_mu": pack_b64(spec_mu),
        "spec_sd": pack_b64(spec_sd),
        "spec_w0_med": spec_w0_med,
        "murmur": h0,
        "calib": {"scores": []},
        "app_version": APP_VERSION
    })
    return tok, rr0_med, h0, md0_med, spec_w0_med, int(R.shape[0])

if build:
    if not bfiles or len(bfiles) != 3:
        st.error("Please upload exactly 3 WAV files.")
    else:
        res = make_baseline(bfiles)
        if res is None:
            st.error("Could not build baseline (need ≥6 clean aligned cycles). Re-record quietly, same spot, 20–30s each.")
        else:
            tok, rr0_med, h0, md0_med, spec_w0_med, ncycles = res
            st.session_state["baseline_tok"] = tok
            st.success(f"Baseline ready. cycles={ncycles}, rr0_med={rr0_med:.6f}, md0_med={md0_med:.6f}, spec_w0_med={spec_w0_med:.6f}, murmur={h0:.6f}")
            st.download_button("Download baseline token", data=st.session_state["baseline_tok"], file_name="baseline_token_v2_3_3.txt")

# ---------------- Section 2A: 1× check-in ----------------
st.subheader("2A) Single check-in (1 WAV)")
cfile1 = st.file_uploader("Check-in WAV", type=["wav"], key="checkin1")
btn1 = st.button("Analyze (1×)")

if btn1:
    tok = st.session_state.get("baseline_tok")
    if not tok:
        st.error("No baseline yet.")
    elif not cfile1:
        st.error("Please upload a WAV.")
    else:
        res, err = analyze_once(tok, cfile1.read())
        if err:
            st.error(f"Analysis failed: {err}")
        elif res.get("qc") == "too_few_cycles":
            st.warning(f"Recording too short/noisy (cycles={res['n_cycles']}). Re-record 20–30s; quiet room; same spot.")
        else:
            st.metric("Similarity (calibrated)", f"{res['score']*100:.1f}")
            st.caption("Calibrated PCA/Mahalanobis + residual-energy + spectral whitening + murmur (with caps)")
            st.text(f"GATES_APPLIED — residual={res['gates']['residual']}, murmur={res['gates']['murmur']}")
            if res["affine"].get("used"):
                st.text(f"AFFINE_CAL — used=True a={res['affine']['a']:.2f} b={res['affine']['b']:.2f} mu={res['affine']['mu']:.3f} p10={res['affine']['p10']:.3f}")
            else:
                st.text("AFFINE_CAL — used=False (need ≥4 accepted self-scores)")
            with st.expander("Details"):
                st.write(res)
            # Coaching
            if res["class"] != "clean":
                st.info(f"Coach: {res['coach']}")
            # Update calibration for clean Similar without gates
            if (res["class"]=="clean") and (not res['gates']['residual']) and (not res['gates']['murmur']) and res['status']=="Similar":
                tokobj = unpack_token(st.session_state["baseline_tok"])
                calib = tokobj.get("calib", {"scores": []})
                scores = calib.get("scores", [])
                scores = ([res["score"]] + scores)[:12]
                tokobj["calib"] = {"scores": scores}
                st.session_state["baseline_tok"] = pack_token(tokobj)
                st.success("Calibration updated with this Similar result (download token to persist).")
                st.download_button("Download updated baseline token (with calibration)", data=st.session_state["baseline_tok"], file_name="baseline_token_v2_3_3_calibrated.txt")

# ---------------- Section 2B: 3× smart consensus ----------------
st.subheader("2B) 3× check-in **smart consensus** (recommended)")
cfileA = st.file_uploader("Check-in A", type=["wav"], key="checkinA")
cfileB = st.file_uploader("Check-in B", type=["wav"], key="checkinB")
cfileC = st.file_uploader("Check-in C", type=["wav"], key="checkinC")
btn3 = st.button("Analyze (3× smart)")

def smart_consensus(results):
    # results: list of dicts with 'class' and 'score'
    clean = [r for r in results if r["class"]=="clean"]
    place = [r for r in results if r["class"]=="placement_mismatch"]
    noisy  = [r for r in results if r["class"]=="noisy_or_anomalous"]
    # Case 1: ≥2 clean → median of clean
    if len(clean) >= 2:
        sc = sorted([r["score"] for r in clean])
        return np.median(sc), "ok", "Median of clean takes"
    # Case 2: exactly 1 clean → ask to re-record (likely placement variance)
    if len(clean) == 1 and len(place) >= 1:
        return None, "re_record", "We detected placement differences. Re-record 3 takes with same spot/pressure."
    # Case 3: all placement → ask to re-record with coaching
    if len(clean) == 0 and len(place) >= 2:
        return None, "re_record", "All takes look like a different spot/pressure. Re-record as guided."
    # Case 4: fallback median with low confidence
    sc_all = sorted([r["score"] for r in results])
    return np.median(sc_all), "low_conf", "Low confidence (mixed takes). Consider re-recording."

if btn3:
    tok = st.session_state.get("baseline_tok")
    if not tok:
        st.error("No baseline yet.")
    else:
        labels = ["A","B","C"]
        files = [cfileA, cfileB, cfileC]
        results = []
        any_error = False
        for lab, f in zip(labels, files):
            if not f:
                st.error(f"Missing file {lab}."); any_error=True; break
            r, err = analyze_once(tok, f.read())
            if err:
                st.error(f"{lab} failed: {err}"); any_error=True; break
            if r.get("qc")=="too_few_cycles":
                st.warning(f"{lab}: recording too short/noisy (cycles={r['n_cycles']}). Re-record that take.")
                any_error=True; break
            r["label"] = lab
            results.append(r)
        if not any_error and results:
            # Table with per-take mini metrics
            st.write("### Per-take details")
            for r in results:
                st.write(f"**{r['label']}** → {r['score']*100:.1f} (raw {r['score_raw']*100:.1f}) | cycles={r['n_cycles']} | class={r['class']} | gates: R={r['gates']['residual']} M={r['gates']['murmur']}")
                st.caption(f"Δrr={r['rr_delta']:.3f}  Δmd={r['md_delta']:.3f}  Δspec={r['spec_delta']:.3f}  Δmurmur={r['murmur_delta']:.3f}  | {r['coach'] or 'Looks good.'}")
            cons, flag, note = smart_consensus(results)
            if flag == "ok":
                st.metric("Consensus similarity", f"{cons*100:.1f}")
                st.success(note)
                # Update calibration if at least 2 clean & both Similar & no gates
                similar_clean = [r for r in results if (r['class']=="clean" and r['status']=="Similar" and not r['gates']['residual'] and not r['gates']['murmur'])]
                if len(similar_clean) >= 2:
                    tokobj = unpack_token(st.session_state["baseline_tok"])
                    calib = tokobj.get("calib", {"scores": []})
                    scores_hist = calib.get("scores", [])
                    med_clean = float(np.median([r["score"] for r in similar_clean]))
                    scores_hist = ([med_clean] + scores_hist)[:12]
                    tokobj["calib"] = {"scores": scores_hist}
                    st.session_state["baseline_tok"] = pack_token(tokobj)
                    st.download_button("Download updated baseline token (with calibration)", data=st.session_state["baseline_tok"], file_name="baseline_token_v2_3_3_calibrated.txt")
            elif flag == "re_record":
                st.warning(note)
            else:
                st.metric("Consensus similarity (low confidence)", f"{cons*100:.1f}")
                st.info(note)

st.divider()
st.caption("© Bumblebeat — wellness feedback, not diagnosis.")
