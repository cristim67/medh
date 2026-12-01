"""Pasul 11: CP4 — grupări și anomalii în spațiul redus, o sursă vs. toate sursele.

Cerința CP4: clustering și outlieri în spațiul redus, cu silhouette și stabilitate la bootstrap, și dovada
centrală: ce structură apare doar din combinarea surselor (tabel / figură comparativă). Din plan: o sursă vs.
toate pe seed-uri cu intervale, caz nevăzut, ablație pe surse și pe k.

Spații (PCA pe blocurile din pasul 8, scalare + ponderare MFA; k = Horn pe fold-uri, „toate” = 11 din CP2):
  o sursă: imagine · meteo · text (câmpuri structurate + BGE-M3)      toate: cele trei
  ablație pe surse: fără imagine · fără meteo · fără text
Grupări: k-means, GMM (covarianță diagonală), HDBSCAN (min_cluster_size 15); c = 2…8.
  - silhouette (media pe 5 seed-uri), ARI între seed-uri
  - stabilitate la bootstrap: B reeșantionări cu înlocuire; scalare + PCA + grupare refăcute pe eșantion;
    ARI față de partiția de referință pe evenimentele distincte din eșantion (medie + percentile 2,5–97,5)
  - ARI față de tipul evenimentului (incendiu / inundație / furtună) — tipul nu intră în X
Anomalii: Isolation Forest, LOF (20 de vecini), eroare de reconstrucție PCA; consens = media rangurilor;
  top 5%. Stabilitate: Jaccard al top 5% pe bootstrap (detectori potriviți pe evenimentele distincte).
Caz nevăzut: LOYO (fit pe 8 ani, anul rămas doar proiectat și atribuit) și România scoasă din fit (Q19.3).
Ablație pe k: spațiul „toate”, k ∈ {2, 3, 5, 11, 20, 50}.
Controale: plafonul ARI la 2 grupuri; textul permutat între evenimente (aliniere stricată).

Ieșiri: reports/structures.md, structures_clusters.csv, structures_unseen.csv, structures_k.csv,
        structures_anomalies.csv, structures_assignments.csv, figures/structures.png
Rulare: uv run python pipeline/11_structures.py   (după 07 și 08; ~1–2 min)
"""
import importlib
import itertools
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from config import REPORTS

warnings.filterwarnings("ignore")
m08 = importlib.import_module("08_explore")
FIG = REPORTS / "figures"
K_ALL = 11
SEEDS = [0, 1, 2, 3, 4]
B = 100
CS = range(2, 9)
C_MAIN = (2, 3)
TOP = 0.05
K_SWEEP = [2, 3, 5, 11, 20, 50]
TXT = ["text_struct", "bge"]
SPACES = {"imagine": ["imagine"], "meteo": ["meteo"], "text": TXT, "toate": ["imagine", "meteo"] + TXT,
          "fără imagine": ["meteo"] + TXT, "fără meteo": ["imagine"] + TXT, "fără text": ["imagine", "meteo"]}
SINGLE = ["imagine", "meteo", "text"]
RO = {"fire": "incendiu", "flood": "inundație", "storm": "furtună"}


# ---------- spațiul redus ----------

def embed(core, bge, blocks, k, fit):
    """Scalare + MFA + PCA potrivite pe rândurile `fit` (mască sau indici); întoarce Z și eroarea de
    reconstrucție pentru toate rândurile."""
    c, b = (core[fit], bge[fit]) if fit.dtype == bool else (core.iloc[fit], bge[fit])
    fx = m08.FoldX(c, b, blocks)
    p = PCA(k, random_state=0).fit(fx.transform(c, b))
    X = fx.transform(core, bge)
    Z = p.transform(X)
    return Z, ((X - p.inverse_transform(Z)) ** 2).sum(1)


def choose_k(core, bge, folds):
    ks = {}
    for s, blocks in SPACES.items():
        if s == "toate":
            ks[s] = K_ALL
            continue
        vals = []
        for _, tr, _ in folds:
            X = m08.FoldX(core[tr], bge[tr], blocks).transform(core[tr], bge[tr])
            vals.append(m08.horn_k(X, n_perm=10))
        ks[s] = int(min(max(np.median(vals), 2), X.shape[1] - 1))
    return ks


# ---------- grupări ----------

def kmeans(Z, c, seed, n_init=10):
    return KMeans(c, n_init=n_init, random_state=seed).fit(Z)


def gmm(Z, c, seed, n_init=3):
    return GaussianMixture(c, covariance_type="diag", n_init=n_init, reg_covar=1e-4, random_state=seed).fit(Z)


ALGOS = {"k-means": kmeans, "GMM": gmm}


def sil(Z, lab):
    keep = lab >= 0  # HDBSCAN: zgomotul (−1) nu intră în silhouette
    return silhouette_score(Z[keep], lab[keep]) if len(set(lab[keep])) > 1 else np.nan


def pct(v):
    v = np.asarray(v, float)
    return np.nanmean(v), np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def ci_t(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    h = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, min(v.mean() + h, 1.0)  # ARI, silhouette și proporțiile nu trec de 1


def run_clusters(core, bge, ks):
    """Grila spațiu × algoritm × c: silhouette pe seed-uri, apoi bootstrap pentru c ∈ C_MAIN și c*."""
    n = len(core)
    full = np.ones(n, bool)
    cat = core["category"].to_numpy()
    Zs = {s: embed(core, bge, bl, ks[s], full)[0] for s, bl in SPACES.items()}
    rows, ref = [], {}
    for s, Z in Zs.items():
        for a, fn in ALGOS.items():
            for c in CS:
                labs = [fn(Z, c, seed).predict(Z) for seed in SEEDS]
                ref[(s, a, c)] = labs[0]
                rows.append({"spatiu": s, "k": ks[s], "algoritm": a, "c": c, "n_zgomot": 0,
                             "silhouette": np.mean([sil(Z, l) for l in labs]),
                             "silhouette_sd_seed": np.std([sil(Z, l) for l in labs]),
                             "ari_intre_seeduri": np.mean([ari(x, y) for x, y in itertools.combinations(labs, 2)]),
                             "ari_tip": ari(cat, labs[0])})
        h = HDBSCAN(min_cluster_size=15).fit_predict(Z)
        ref[(s, "HDBSCAN", 0)] = h
        rows.append({"spatiu": s, "k": ks[s], "algoritm": "HDBSCAN", "c": len(set(h)) - (1 if -1 in h else 0),
                     "n_zgomot": int((h == -1).sum()), "silhouette": sil(Z, h), "silhouette_sd_seed": 0.0,
                     "ari_intre_seeduri": 1.0, "ari_tip": ari(cat, h)})
    res = pd.DataFrame(rows)
    part = res[res["algoritm"] != "HDBSCAN"]
    best = part.loc[part.groupby(["spatiu", "algoritm"])["silhouette"].idxmax()].set_index(["spatiu", "algoritm"])["c"]
    res["c_ales"] = [a == "HDBSCAN" or best[(s, a)] == c for s, a, c in zip(res["spatiu"], res["algoritm"], res["c"])]

    # bootstrap: tot lanțul (scalare, PCA, grupare) refăcut pe eșantion
    todo = {(s, a, c) for s in SPACES for a in ALGOS for c in {*C_MAIN, best[(s, a)]}}
    boot = {key: [] for key in todo} | {(s, "HDBSCAN", 0): [] for s in SPACES}
    boot_tip = {key: [] for key in boot}
    rng = np.random.default_rng(0)
    for b in range(B):
        idx = rng.integers(0, n, n)
        uniq, first = np.unique(idx, return_index=True)
        for s, bl in SPACES.items():
            Zb = embed(core, bge, bl, ks[s], idx)[0][idx]
            for (s2, a, c) in boot:
                if s2 != s:
                    continue
                lab = (HDBSCAN(min_cluster_size=15).fit_predict(Zb) if a == "HDBSCAN"
                       else ALGOS[a](Zb, c, b, n_init=3 if a == "k-means" else 1).predict(Zb))
                boot[(s, a, c)].append(ari(ref[(s, a, c)][uniq], lab[first]))
                boot_tip[(s, a, c)].append(ari(cat[uniq], lab[first]))
        if (b + 1) % 20 == 0:
            print(f"bootstrap {b + 1}/{B}")
    for col, src in (("ari_bootstrap", boot), ("ari_tip_boot", boot_tip)):
        vals = [pct(src[(s, a, 0 if a == "HDBSCAN" else c)]) if (s, a, 0 if a == "HDBSCAN" else c) in src
                else (np.nan,) * 3 for s, a, c in zip(res["spatiu"], res["algoritm"], res["c"])]
        res[[col, col + "_lo", col + "_hi"]] = vals
    res.to_csv(REPORTS / "structures_clusters.csv", index=False, float_format="%.4f")
    return res, ref, Zs


def eta2(lab, y):
    ok = ~np.isnan(y)
    lab, y = lab[ok], y[ok]
    ssb = sum((lab == g).sum() * (y[lab == g].mean() - y.mean()) ** 2 for g in set(lab))
    return ssb / ((y - y.mean()) ** 2).sum()


def jaccard_best(ref_lab, other):
    """Pentru fiecare cluster din ref: cel mai bun Jaccard cu un cluster din `other`."""
    return {g: max(((ref_lab == g) & (other == h)).sum() / ((ref_lab == g) | (other == h)).sum() for h in set(other))
            for g in sorted(set(ref_lab))}


def zscores(core, bge):
    fx = m08.FoldX(core, bge, ["imagine", "meteo", "text_struct"])
    cols = sum((m08.NUM_BLOCKS[b] for b in fx.blocks), [])
    return pd.DataFrame(np.hstack([fx._raw(b, core, bge) for b in fx.blocks]), columns=cols)


def profile(core, zs, lab, Z):
    rows = []
    for g in sorted(set(lab)):
        mk = lab == g
        d = (zs[mk].mean() - zs[~mk].mean()).sort_values(key=abs, ascending=False).head(4)
        cen = Z[mk].mean(0)
        proto = core[mk].iloc[np.argsort(((Z[mk] - cen) ** 2).sum(1))[:3]]
        rows.append({"cluster": g, "n": int(mk.sum()),
                     "tip": ", ".join(f"{RO[k]} {v}" for k, v in core[mk]["category"].value_counts().items()),
                     "țări (top 3)": ", ".join(f"{k} {v}" for k, v in
                                               core[mk]["countries"].value_counts().head(3).items()),
                     "ce îl deosebește (Δ z)": "; ".join(f"{k} {v:+.2f}" for k, v in d.items()),
                     "AOI km² (med.)": core[mk]["aoi_area_km2"].median(),
                     "EMS ha (med.)": core[mk]["ems_mapped_area_ha"].median(),
                     "EM-DAT afectați (med.)": core[mk]["emdat_affected"].median(),
                     "prototipuri": ", ".join(proto["emsr_id"])})
    return pd.DataFrame(rows)


# ---------- caz nevăzut ----------

def run_unseen(core, bge, ks, folds, ref):
    cat = core["category"].to_numpy()
    rows = []
    for s, bl in SPACES.items():
        for y, tr, te in folds:
            Z = embed(core, bge, bl, ks[s], tr)[0]
            score = IsolationForest(random_state=0).fit(Z[tr])
            thr = np.quantile(-score.score_samples(Z[tr]), 1 - TOP)
            for c in C_MAIN:
                lab = kmeans(Z[tr], c, 0).predict(Z[te])
                rows.append({"spatiu": s, "an_test": y, "c": c, "n_test": int(te.sum()),
                             "silhouette_test": sil(Z[te], lab), "ari_tip_test": ari(cat[te], lab),
                             "ari_vs_fit_complet": ari(ref[(s, "k-means", c)][te], lab),
                             "anomalii_test": (-score.score_samples(Z[te]) > thr).mean()})
    un = pd.DataFrame(rows)
    un.to_csv(REPORTS / "structures_unseen.csv", index=False, float_format="%.4f")
    return un


def romania(core, bge, ks):
    ro = core["countries"].str.contains("Romania", na=False).to_numpy()
    Z = embed(core, bge, SPACES["toate"], ks["toate"], ~ro)[0]
    out = {"n": int(ro.sum())}
    if not ro.any():
        return out
    km = kmeans(Z[~ro], 2, 0)
    lab_tr, lab = km.predict(Z[~ro]), km.predict(Z[ro])
    maj = {g: core[~ro]["category"][lab_tr == g].mode()[0] for g in set(lab_tr)}
    out["tip_corect"] = float(np.mean([maj[g] == t for g, t in zip(lab, core[ro]["category"])]))
    nn = NearestNeighbors(n_neighbors=5).fit(Z[~ro]).kneighbors(Z[ro], return_distance=False)
    near = core[~ro].iloc[nn.ravel()]
    out["vecini_tari"] = near["countries"].value_counts().head(5).to_dict()
    out["vecini_acelasi_tip"] = float((near["category"].to_numpy().reshape(nn.shape)
                                       == core[ro]["category"].to_numpy()[:, None]).mean())
    f = IsolationForest(random_state=0).fit(Z[~ro])
    out["anomalii"] = float((-f.score_samples(Z[ro]) > np.quantile(-f.score_samples(Z[~ro]), 1 - TOP)).mean())
    out["evenimente"] = core[ro][["emsr_id", "category", "year"]].assign(cluster=lab)
    return out


# ---------- controale ----------

def run_controls(core, bge, ks, n_perm=20):
    """Plafonul ARI la 2 grupuri (3 tipuri nu încap în 2 grupuri) și controlul de aliniere: textul permutat
    între evenimente — aceleași surse și același d, dar textul nu mai aparține evenimentului."""
    n = len(core)
    cat = core["category"].to_numpy()
    tc = m08.NUM_BLOCKS["text_struct"]
    perm = []
    for s in range(n_perm):
        p = np.random.default_rng(s).permutation(n)
        c2 = core.copy()
        c2[tc] = core[tc].to_numpy()[p]
        Z = embed(c2, bge[p], SPACES["toate"], ks["toate"], np.ones(n, bool))[0]
        perm.append(ari(cat, kmeans(Z, 2, 0).predict(Z)))
    # axe standardizate: fiecare axă PCA cu varianța 1, cum le tratează și GMM diagonal
    std = {}
    for s in ("toate", "fără imagine"):
        Z = embed(core, bge, SPACES[s], ks[s], np.ones(n, bool))[0]
        W = Z / Z.std(0)
        std[s] = ari(cat, kmeans(W, 2, 0).predict(W))
    return {"plafon": max(ari(cat, cat == t) for t in set(cat)), "perm": perm, "std": std}


# ---------- ablație pe k ----------

def run_k(core, bge):
    n = len(core)
    cat = core["category"].to_numpy()
    rng = np.random.default_rng(1)
    idxs = [rng.integers(0, n, n) for _ in range(B // 2)]
    rows = []
    for k in K_SWEEP:
        Z = embed(core, bge, SPACES["toate"], k, np.ones(n, bool))[0]
        for c in C_MAIN:
            lab = kmeans(Z, c, 0).predict(Z)
            bs = []
            for b, idx in enumerate(idxs):
                uniq, first = np.unique(idx, return_index=True)
                Zb = embed(core, bge, SPACES["toate"], k, idx)[0][idx]
                bs.append(ari(lab[uniq], kmeans(Zb, c, b, n_init=3).predict(Zb)[first]))
            m, lo, hi = pct(bs)
            rows.append({"k": k, "c": c, "silhouette": sil(Z, lab), "ari_tip": ari(cat, lab),
                         "ari_bootstrap": m, "ari_bootstrap_lo": lo, "ari_bootstrap_hi": hi})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "structures_k.csv", index=False, float_format="%.4f")
    return out


# ---------- anomalii ----------

def detectors(Z, err, seed=0):
    """Scoruri (mai mare = mai anormal) pentru rândurile date; LOF și IF potrivite pe aceleași rânduri."""
    return {"IF": -IsolationForest(random_state=seed).fit(Z).score_samples(Z),
            "LOF": -LocalOutlierFactor(n_neighbors=20).fit(Z).negative_outlier_factor_,
            "reconstrucție": err}


def consensus(sc):
    return np.mean([rankdata(v) / len(v) for v in sc.values()], axis=0)


def top_set(score, idx=None, q=TOP):
    idx = np.arange(len(score)) if idx is None else idx
    return set(idx[np.argsort(-score)[: int(np.ceil(q * len(score)))]])


def run_anomalies(core, bge, ks):
    n = len(core)
    full = np.ones(n, bool)
    cons, rows = {}, []
    rng = np.random.default_rng(2)
    samples = [np.unique(rng.integers(0, n, n)) for _ in range(B)]
    for s, bl in SPACES.items():
        Z, err = embed(core, bge, bl, ks[s], full)
        sc = detectors(Z, err)
        cons[s] = consensus(sc)
        ref = top_set(cons[s])
        if_seeds = [top_set(-IsolationForest(random_state=sd).fit(Z).score_samples(Z)) for sd in SEEDS]
        jb = []
        for u in samples:  # evenimentele distincte din eșantionul bootstrap (LOF nu suportă duplicate)
            Zb, eb = embed(core, bge, bl, ks[s], u)
            got = top_set(consensus(detectors(Zb[u], eb[u])), u)
            exp = top_set(cons[s][u], u)
            jb.append(len(got & exp) / len(got | exp))
        m, lo, hi = pct(jb)
        pair = {f"jaccard_{a}_{b}": len(top_set(sc[a]) & top_set(sc[b])) / len(top_set(sc[a]) | top_set(sc[b]))
                for a, b in itertools.combinations(sc, 2)}
        rows.append({"spatiu": s, "n_top": len(ref), "jaccard_bootstrap": m, "jaccard_bootstrap_lo": lo,
                     "jaccard_bootstrap_hi": hi,
                     "jaccard_if_seeduri": np.mean([len(a & b) / len(a | b)
                                                    for a, b in itertools.combinations(if_seeds, 2)]),
                     **pair})
    summ = pd.DataFrame(rows).set_index("spatiu")
    tops = {s: top_set(cons[s]) for s in SPACES}
    wide = {s: top_set(cons[s], q=2 * TOP) for s in SINGLE}
    summ["comune_cu_toate"] = [len(tops[s] & tops["toate"]) for s in summ.index]
    only = sorted(i for i in tops["toate"] if not any(i in wide[s] for s in SINGLE))
    tab = core[["emsr_id", "name", "category", "countries", "year"]].copy()
    for s in SPACES:
        tab[f"scor_{s}"] = cons[s]
        tab[f"top5_{s}"] = [i in tops[s] for i in range(n)]
    tab["doar_din_combinare"] = [i in only for i in range(n)]
    tab.to_csv(REPORTS / "structures_anomalies.csv", index=False, float_format="%.4f")
    return summ, tab, only


# ---------- figură ----------

def fig(res, un, an, ctrl):
    order = SINGLE + ["toate"]
    col = {"imagine": "#8C8C8C", "meteo": "#B0B0B0", "text": "#C9C9C9", "toate": "#1F3A5F"}
    km = res[res["algoritm"] == "k-means"].set_index(["spatiu", "c"])
    fg, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.7, 1.15, 0.95]})
    w = 0.38
    # A: dovada centrală — tipul evenimentului regăsit de 2 grupuri, pe sursă, pe toate și pe ablații
    sp = list(SPACES)
    colA = [col.get(s, "#7C9CC4") for s in sp]
    v = np.array([km.loc[(s, 2), ["ari_tip_boot", "ari_tip_boot_lo", "ari_tip_boot_hi"]].to_numpy(float) for s in sp])
    ax[0].bar(range(len(sp)), v[:, 0], 0.62, color=colA, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=3,
              ecolor="#333", label=f"bootstrap (B = {B}), IC 95%")
    u = un[un["c"] == 2].groupby("spatiu")["ari_tip_test"].mean()
    ax[0].scatter(range(len(sp)), [u[s] for s in sp], marker="D", s=42, color="#C8702A", zorder=3,
                  label="an nevăzut (LOYO, media pe 9 ani)")
    for i, s in enumerate(sp):
        ax[0].text(i, max(v[i, 2], u[s]) + 0.03, f"{v[i, 0]:.2f}".replace(".", ","), ha="center", fontsize=10,
                   fontweight="bold" if s == "toate" else None)
    pm, plo, phi = pct(ctrl["perm"])
    ax[0].bar(len(sp), pm, 0.62, color="white", edgecolor="#1F3A5F", hatch="///", yerr=[[pm - plo], [phi - pm]],
              capsize=3, ecolor="#333")
    ax[0].text(len(sp), phi + 0.03, f"{pm:.2f}".replace(".", ","), ha="center", fontsize=10)
    ax[0].axhline(ctrl["plafon"], color="#C8702A", lw=0.9, ls="--")
    ax[0].text(len(sp) + 0.45, ctrl["plafon"] + 0.012, f"plafon la 2 grupuri: {ctrl['plafon']:.2f}".replace(".", ","),
               ha="right", fontsize=8, color="#C8702A")
    ax[0].axvline(2.5, color="#999", lw=0.8, ls=":")
    ax[0].axvline(6.5, color="#999", lw=0.8, ls=":")
    ax[0].axvline(3.5, color="#999", lw=0.8, ls=":")
    ax[0].text(1, 1.02, "o singură sursă", ha="center", fontsize=9, color="#555")
    ax[0].text(5, 1.02, "ablație: fără o sursă", ha="center", fontsize=9, color="#555")
    ax[0].set_xticks(range(len(sp) + 1), [f"{s.replace(' ', chr(10))}\nk = {int(km.loc[(s, 2), 'k'])}\nsilh. "
                                      f"{km.loc[(s, 2), 'silhouette']:.2f}".replace(".", ",") for s in sp]
                  + ["control:\ntext\npermutat"], fontsize=9)
    ax[0].set_ylim(-0.12, 1.08)
    ax[0].axhline(0, color="#333", lw=0.6)
    ax[0].legend(loc="upper center", fontsize=8.5, frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.2))
    ax[0].set_title("Tipul evenimentului regăsit de 2 grupuri (k-means), fără a fi dat ca intrare", fontsize=11,
                    loc="left")
    ax[0].set_ylabel("ARI grupare ↔ tip (1 = identic, 0 = întâmplare)")
    for j, metric, title, lab in [(1, "ari_bootstrap", "Stabilitatea grupărilor la bootstrap",
                                     "ARI față de partiția de referință")]:
        for i, c in enumerate(C_MAIN):
            v = np.array([km.loc[(s, c), [metric, metric + "_lo", metric + "_hi"]].to_numpy(float) for s in order])
            x = np.arange(len(order)) + (i - 0.5) * w
            ax[j].bar(x, v[:, 0], w, color=[col[s] for s in order], alpha=1 if i == 0 else 0.55,
                      yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=3, ecolor="#333")
            for xx, vv, hi in zip(x, v[:, 0], v[:, 2]):
                ax[j].text(xx, max(hi, 0) + 0.02, f"{vv:.2f}".replace(".", ","), ha="center", fontsize=9)
                ax[j].text(xx, -0.085, f"c={c}", ha="center", fontsize=8, color="#555")
        ax[j].set_xticks(range(len(order)), [f"{s}\nsilh. {km.loc[(s, 2), 'silhouette']:.2f}\n/ "
                                             f"{km.loc[(s, 3), 'silhouette']:.2f}".replace(".", ",")
                                             for s in order], fontsize=9)
        ax[j].tick_params(axis="x", pad=12)
        ax[j].set_ylim(-0.12, 1.08)
        ax[j].axhline(0, color="#333", lw=0.6)
        ax[j].set_title(title, fontsize=11, loc="left")
        ax[j].set_ylabel(lab)
    a = an.loc[order]
    ax[2].bar(range(len(order)), a["jaccard_bootstrap"], color=[col[s] for s in order],
              yerr=[a["jaccard_bootstrap"] - a["jaccard_bootstrap_lo"],
                    a["jaccard_bootstrap_hi"] - a["jaccard_bootstrap"]], capsize=3, ecolor="#333")
    for i, s in enumerate(order):
        ax[2].text(i, a.loc[s, "jaccard_bootstrap_hi"] + 0.02, f"{a.loc[s, 'jaccard_bootstrap']:.2f}".replace(".", ","),
                   ha="center", fontsize=9)
    ax[2].set_xticks(range(len(order)), [f"{s}\n{int(a.loc[s, 'comune_cu_toate'])} comune\ncu „toate”"
                                         for s in order], fontsize=9)
    ax[2].set_ylim(0, 1.08)
    ax[2].set_title(f"Anomalii: stabilitatea top {TOP:.0%} la bootstrap", fontsize=11, loc="left")
    ax[2].set_ylabel("Jaccard față de top-ul de referință")
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fg.tight_layout()
    fg.savefig(FIG / "structures.png", dpi=170)
    plt.close(fg)


# ---------- raport ----------

def f2(x):
    return "—" if pd.isna(x) else f"{x:.2f}".replace(".", ",")


def iv(r, col):
    return "—" if pd.isna(r[col]) else f"{f2(r[col])} [{f2(r[col + '_lo'])}; {f2(r[col + '_hi'])}]"


def main():
    core, bge = m08.load()
    core = core.reset_index(drop=True)
    folds = m08.loyo(core["year"])
    n = len(core)
    ks = choose_k(core, bge, folds)
    print("k pe spațiu:", ks)
    res, ref, Zs = run_clusters(core, bge, ks)
    un = run_unseen(core, bge, ks, folds, ref)
    ksw = run_k(core, bge)
    an, atab, only = run_anomalies(core, bge, ks)
    ro = romania(core, bge, ks)
    zs = zscores(core, bge)
    ctrl = run_controls(core, bge, ks)
    fig(res, un, an, ctrl)

    # verificări de consistență
    assert res["silhouette"].dropna().between(-1, 1).all() and len(ref[("toate", "k-means", 2)]) == n
    assert an["n_top"].eq(int(np.ceil(TOP * n))).all()

    pd.DataFrame({"emsr_id": core["emsr_id"], "category": core["category"],
                  **{f"{s}_c{c}": ref[(s, "k-means", c)] for s in SPACES for c in C_MAIN}}
                 ).to_csv(REPORTS / "structures_assignments.csv", index=False)

    L = [f"# Pasul 11 — grupări și anomalii în spațiul redus (CP4)\n",
         f"n = {n} evenimente; spații PCA, k pe spațiu (Horn): "
         + ", ".join(f"{s} {k}" for s, k in ks.items()) + f"; {len(SEEDS)} seed-uri; B = {B} bootstrap.\n"]

    L.append("## 1. O sursă vs. toate — k-means la c = 2 și c = 3\n")
    L.append("| spațiu | c | silhouette | ARI între seed-uri | ARI bootstrap [IC 95%] | ARI ↔ tip | "
             "ARI ↔ tip, bootstrap [IC 95%] |\n|---|---|---|---|---|---|---|")
    km = res[res["algoritm"] == "k-means"]
    for s in SPACES:
        for c in C_MAIN:
            r = km[(km["spatiu"] == s) & (km["c"] == c)].iloc[0]
            L.append(f"| {s} | {c} | {f2(r['silhouette'])} | {f2(r['ari_intre_seeduri'])} | {iv(r, 'ari_bootstrap')} "
                     f"| {f2(r['ari_tip'])} | {iv(r, 'ari_tip_boot')} |")

    L.append("\n**Depinde de algoritm?** ARI ↔ tip la bootstrap, c = 2 (k-means | GMM): "
             + "; ".join(f"{s} {iv(r_km, 'ari_tip_boot')} | {iv(r_g, 'ari_tip_boot')}" for s in SPACES
                         for r_km, r_g in [(res[(res['spatiu'] == s) & (res['c'] == 2) & (res['algoritm'] == a)].iloc[0]
                                            for a in ALGOS)]) + ".\n")
    mx = res[res["algoritm"] != "HDBSCAN"].groupby(["algoritm", "spatiu"])["ari_tip"].max().unstack(0)
    L.append("Cel mai bun ARI ↔ tip peste c = 2…8 (partiția de referință): "
             + "; ".join(f"{s} {f2(mx.loc[s, 'k-means'])} | {f2(mx.loc[s, 'GMM'])}" for s in SPACES) + ".\n")
    L.append(f"**Controale.** Plafonul ARI cu 2 grupuri pentru 3 tipuri: {f2(ctrl['plafon'])}. Aliniere stricată "
             f"(textul permutat între evenimente, {len(ctrl['perm'])} permutări, k-means c = 2): ARI ↔ tip "
             "{} [{}; {}]. ".format(*map(f2, pct(ctrl["perm"])))
             + "Axe PCA standardizate (varianță 1 pe fiecare axă), k-means c = 2: "
             + ", ".join(f"{s} {f2(v)}" for s, v in ctrl["std"].items())
             + " → tipul stă pe axele cu varianță mare; dacă toate axele cântăresc la fel, se pierde.\n")
    L.append("\n## 2. Numărul de grupuri ales prin silhouette, pe algoritm\n")
    L.append("| spațiu | algoritm | c ales | zgomot | silhouette | ARI bootstrap [IC 95%] | ARI ↔ tip |\n"
             "|---|---|---|---|---|---|---|")
    for _, r in res[res["c_ales"]].iterrows():
        L.append(f"| {r['spatiu']} | {r['algoritm']} | {r['c']} | {r['n_zgomot']} | {f2(r['silhouette'])} "
                 f"| {iv(r, 'ari_bootstrap')} | {f2(r['ari_tip'])} |")
    L.append("\nSilhouette pe c (k-means):\n")
    L.append(km.pivot(index="spatiu", columns="c", values="silhouette").loc[list(SPACES)].round(2).to_markdown())

    L.append("\n## 3. Ce apare doar din combinare\n")
    for c in C_MAIN:
        comb = ref[("toate", "k-means", c)]
        L.append(f"**c = {c}.** ARI între partiția pe toate sursele și partiția pe o sursă: "
                 + ", ".join(f"{s} {f2(ari(comb, ref[(s, 'k-means', c)]))}" for s in SINGLE)
                 + ". Cel mai bun Jaccard al fiecărui cluster combinat cu un cluster dintr-o sursă: "
                 + "; ".join(f"cluster {g} (n = {(comb == g).sum()}): "
                             + ", ".join(f"{s} {f2(jaccard_best(comb, ref[(s, 'k-means', c)])[g])}" for s in SINGLE)
                             for g in sorted(set(comb))) + ".\n")
        L.append(profile(core, zs, comb, Zs["toate"]).round(1).to_markdown(index=False) + "\n")
    L.append("Primele grupuri ale fiecărei surse (k-means, c = 2), ca să se vadă ce împarte fiecare:\n")
    for s in SINGLE:
        L.append(f"*{s}*\n\n" + profile(core, zs, ref[(s, "k-means", 2)], Zs[s]).round(1)
                 .drop(columns=["prototipuri"]).to_markdown(index=False) + "\n")
    L.append("Magnitudinea explicată de grupări (η², k-means c = 3; log suprafață EMS / log EM-DAT afectați):\n")
    L.append("| spațiu | η² suprafață EMS | η² EM-DAT afectați |\n|---|---|---|")
    for s in SPACES:
        lab = ref[(s, "k-means", 3)]
        L.append(f"| {s} | {f2(eta2(lab, np.log1p(core['ems_mapped_area_ha'].to_numpy())))} "
                 f"| {f2(eta2(lab, np.log1p(core['emdat_affected'].to_numpy())))} |")

    L.append("\n## 4. Caz nevăzut — LOYO (fit pe 8 ani, anul rămas doar atribuit)\n")
    L.append("| spațiu | c | silhouette pe test | ARI ↔ tip pe test | ARI față de fit-ul complet | "
             "Isolation Forest: peste pragul de 95% din train (așteptat 0,05) |\n|---|---|---|---|---|---|")
    for s in SPACES:
        for c in C_MAIN:
            d = un[(un["spatiu"] == s) & (un["c"] == c)]
            cell = lambda col: "{} [{}; {}]".format(*map(f2, ci_t(d[col])))
            L.append(f"| {s} | {c} | {cell('silhouette_test')} | {cell('ari_tip_test')} "
                     f"| {cell('ari_vs_fit_complet')} | {cell('anomalii_test')} |")
    d25 = un[(un["an_test"] == 2025) & (un["spatiu"] == "toate")]
    L.append(f"\nAnul 2025 (n = {int(d25['n_test'].iloc[0])}), toate sursele: "
             + "; ".join(f"c = {r['c']}: silhouette {f2(r['silhouette_test'])}, ARI ↔ tip {f2(r['ari_tip_test'])}"
                         for _, r in d25.iterrows())
             + f"; anomalii {f2(d25['anomalii_test'].iloc[0])}.\n")
    L.append(f"**România scoasă din fit (Q19.3):** n = {ro['n']}.")
    if ro["n"]:
        L.append(f"Tipul regăsit de clusterul atribuit (c = 2): {f2(ro['tip_corect'])}; vecinii (5-NN) de același "
                 f"tip: {f2(ro['vecini_acelasi_tip'])}; anomalii: {f2(ro['anomalii'])}. Țările vecinilor: "
                 + ", ".join(f"{k} {v}" for k, v in ro["vecini_tari"].items()) + ".\n")
        L.append(ro["evenimente"].to_markdown(index=False))

    L.append("\n## 5. Ablație pe k (toate sursele, k-means)\n")
    L.append("| k | c | silhouette | ARI ↔ tip | ARI bootstrap [IC 95%] |\n|---|---|---|---|---|")
    for _, r in ksw.iterrows():
        L.append(f"| {int(r['k'])} | {int(r['c'])} | {f2(r['silhouette'])} | {f2(r['ari_tip'])} "
                 f"| {iv(r, 'ari_bootstrap')} |")

    L.append(f"\n## 6. Anomalii (consens IF + LOF + reconstrucție, top {TOP:.0%} = {int(an['n_top'].iloc[0])})\n")
    L.append("| spațiu | Jaccard bootstrap [IC 95%] | Jaccard IF între seed-uri | IF∩LOF | IF∩reconstr. | "
             "LOF∩reconstr. | comune cu „toate” |\n|---|---|---|---|---|---|---|")
    for s, r in an.iterrows():
        L.append(f"| {s} | {iv(r, 'jaccard_bootstrap')} | {f2(r['jaccard_if_seeduri'])} | {f2(r['jaccard_IF_LOF'])} "
                 f"| {f2(r['jaccard_IF_reconstrucție'])} | {f2(r['jaccard_LOF_reconstrucție'])} "
                 f"| {int(r['comune_cu_toate'])} |")
    top = atab[atab["top5_toate"]].sort_values("scor_toate", ascending=False)
    L.append(f"\nAnomalii pe toate sursele care nu sunt în top {2 * TOP:.0%} al niciunei surse: **{len(only)}** din "
             f"{len(top)}. Pe tip: " + ", ".join(f"{RO[k]} {v}" for k, v in top["category"].value_counts().items())
             + f" (în nucleu: " + ", ".join(f"{RO[k]} {v}" for k, v in core["category"].value_counts().items())
             + ").\n")
    L.append("| eveniment | tip | țară | an | scor | în top 5% pe | cele mai mari abateri (z) |\n|---|---|---|---|---|---|---|")
    for i, r in top.iterrows():
        dev = zs.iloc[i].sort_values(key=abs, ascending=False).head(3)
        L.append(f"| {r['emsr_id']}{' **(doar combinat)**' if r['doar_din_combinare'] else ''} | {RO[r['category']]} "
                 f"| {r['countries']} | {r['year']} | {f2(r['scor_toate'])} "
                 f"| {', '.join(s for s in SINGLE if r[f'top5_{s}']) or '—'} "
                 f"| {'; '.join(f'{k} {v:+.1f}' for k, v in dev.items())} |")
    (REPORTS / "structures.md").write_text("\n".join(L) + "\n")
    print("scris", REPORTS / "structures.md")


if __name__ == "__main__":
    main()
