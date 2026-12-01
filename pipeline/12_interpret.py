"""Pasul 12: CP5 — interpretarea axelor și a grupurilor din spațiul PCA pe toate sursele (k = 11).

Ce înseamnă fiecare axă:
  - ponderea surselor în axă (suma pătratelor loadings pe imagine / meteo / text)
  - trăsăturile numerice cu cele mai mari loadings; pentru partea BGE-M3 (necitibilă direct): termenii TF-IDF
    cei mai corelați cu scorul axei
  - prototipuri: evenimentele de la cele două capete
  - stabilitate: |cos| dintre axa de referință și cea mai apropiată axă pe 100 de eșantioane bootstrap
Ce poartă fiecare axă despre magnitudine (întrebarea după pivot: oameni din text vs. hectare din imagine):
  - ρ Spearman între scorul axei și log suprafața EMS / log EM-DAT afectați / log aria AOI
  - scoruri out-of-sample: PCA potrivit pe 8 ani, anul rămas doar proiectat (axele potrivite cu cele de
    referință prin |cos| și semn); IC 95% prin bootstrap pe evenimente
  - pe tot setul și în interiorul unui tip (PC1 este tipul, deci pe tot setul ρ amestecă tipul cu mărimea)
Grupuri în interiorul unui tip, fără trăsăturile de imagine în km² (care cresc cu aria AOI).
Fișe pentru cele 20 de anomalii din pasul 11.

Ieșiri: reports/interpretation.md, interpretation_axes.csv, interpretation_magnitude.csv,
        figures/central.png
Rulare: uv run python pipeline/12_interpret.py   (după 11)
"""
import importlib
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score

from config import REPORTS

warnings.filterwarnings("ignore")
m08 = importlib.import_module("08_explore")
m09 = importlib.import_module("09_relations")
m11 = importlib.import_module("11_structures")
FIG = REPORTS / "figures"
K = m11.K_ALL
BLOCKS = m11.SPACES["toate"]
B = 100
SRC = {"imagine": "imagine", "meteo": "meteo", "text_struct": "text", "text_emb": "text"}
TARGETS = {"ems_mapped_area_ha": "suprafața EMS (ha)", "emdat_affected": "EM-DAT afectați",
           "aoi_area_km2": "aria AOI"}
SUBSETS = {"toate": None, "incendii": "fire", "inundații": "flood"}
RO = m11.RO


def fit(core, bge, rows):
    c, b = (core[rows], bge[rows]) if rows.dtype == bool else (core.iloc[rows], bge[rows])
    fx = m08.FoldX(c, b, BLOCKS)
    return fx, PCA(K, random_state=0).fit(fx.transform(c, b))


def match(ref, comp):
    """Pentru fiecare axă de referință: indicele, semnul și |cos| al celei mai apropiate axe din `comp`."""
    cos = ref @ comp.T
    j = np.abs(cos).argmax(1)
    return j, np.sign(cos[np.arange(len(ref)), j]), np.abs(cos).max(1)


def axes_table(core, bge, fx, pca, Z):
    names = fx.names()
    blk = np.array([SRC[b] for b, _ in names])
    feat = np.array([f for _, f in names])
    num = ~np.char.startswith(feat, "bge:")
    tv = TfidfVectorizer(**m08.TFIDF).fit(core["text"])
    T = tv.transform(core["text"]).toarray()
    terms = tv.get_feature_names_out()
    Tz = (T - T.mean(0)) / (T.std(0) + 1e-12)
    rng = np.random.default_rng(0)
    cos = np.mean([match(pca.components_, fit(core, bge, rng.integers(0, len(core), len(core)))[1].components_)[2]
                   for _ in range(B)], axis=0)
    cat = core["category"].to_numpy()
    rows = []
    for j in range(K):
        load = pca.components_[j]
        z = (Z[:, j] - Z[:, j].mean()) / Z[:, j].std()
        r = Tz.T @ z / len(z)
        top = np.argsort(-np.abs(np.where(num, load, 0)))[:5]
        order = np.argsort(Z[:, j])
        rows.append({
            "axa": f"PC{j + 1}", "var": pca.explained_variance_ratio_[j], "stabilitate_cos": cos[j],
            **{f"pondere_{s}": float((load[blk == s] ** 2).sum()) for s in ("imagine", "meteo", "text")},
            "eta2_tip": m11.eta2(cat, Z[:, j]),
            "trasaturi": "; ".join(f"{feat[i]} {load[i]:+.2f}" for i in top),
            "termeni_plus": ", ".join(terms[np.argsort(-r)[:6]]),
            "termeni_minus": ", ".join(terms[np.argsort(r)[:6]]),
            "prototipuri_plus": ", ".join(core["emsr_id"].iloc[order[-3:][::-1]]),
            "prototipuri_minus": ", ".join(core["emsr_id"].iloc[order[:3]])})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "interpretation_axes.csv", index=False, float_format="%.4f")
    return out


def oos_scores(core, bge, pca):
    """Scorurile pe axele de referință, calculate pentru fiecare an cu PCA potrivit pe ceilalți ani."""
    Z = np.full((len(core), K), np.nan)
    agree = []
    for _, tr, te in m08.loyo(core["year"]):
        fx, p = fit(core, bge, tr)
        j, sign, c = match(pca.components_, p.components_)
        Z[te] = p.transform(fx.transform(core[te], bge[te]))[:, j] * sign
        agree.append(c)
    return Z, np.mean(agree, axis=0)


def rho_ci(x, y, rng):
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 15:
        return np.nan, np.nan, np.nan, len(x)
    bs = [spearmanr(x[i], y[i]).statistic for i in (rng.integers(0, len(x), len(x)) for _ in range(500))]
    return spearmanr(x, y).statistic, *np.percentile(bs, [2.5, 97.5]), len(x)


def magnitude(core, Zo):
    rng = np.random.default_rng(0)
    rows = []
    for sub, t in SUBSETS.items():
        mk = np.ones(len(core), bool) if t is None else (core["category"] == t).to_numpy()
        for col, lab in TARGETS.items():
            y = np.log1p(core[col].astype(float).to_numpy())
            for j in range(K):
                r, lo, hi, n = rho_ci(Zo[mk, j], y[mk], rng)
                rows.append({"subset": sub, "tinta": lab, "axa": f"PC{j + 1}", "rho": r, "lo": lo, "hi": hi, "n": n})
    out = pd.DataFrame(rows)
    out["semnificativ"] = (out["lo"] > 0) | (out["hi"] < 0)
    out.to_csv(REPORTS / "interpretation_magnitude.csv", index=False, float_format="%.4f")
    return out


def within_type(core, bge):
    """k-means în interiorul unui tip, fără trăsăturile de imagine în km² (cresc cu aria AOI)."""
    keep_img = [m08.NUM_BLOCKS["imagine"].index(c) for c in m09.IMG_FRAC]
    drop = [i for i in range(len(m08.NUM_BLOCKS["imagine"])) if i not in keep_img]  # imaginea e primul bloc

    def space(c, b):
        fx = m08.FoldX(c, b, BLOCKS)
        return PCA(K, random_state=0).fit_transform(np.delete(fx.transform(c, b), drop, axis=1))

    rows = []
    for t in ("fire", "flood"):
        mk = (core["category"] == t).to_numpy()
        c, b = core[mk].reset_index(drop=True), bge[mk]
        Z = space(c, b)
        rng = np.random.default_rng(0)
        idxs = [rng.integers(0, len(c), len(c)) for _ in range(B // 2)]
        for k in range(2, 7):
            lab = m11.kmeans(Z, k, 0).predict(Z)
            bs = []
            for i, idx in enumerate(idxs):
                uniq, first = np.unique(idx, return_index=True)
                Zb = space(c.iloc[idx], b[idx])
                bs.append(ari(lab[uniq], m11.kmeans(Zb, k, i, n_init=3).predict(Zb)[first]))
            rows.append({"tip": RO[t], "n": len(c), "c": k, "silhouette": silhouette_score(Z, lab),
                         "min_grup": int(np.bincount(lab).min()), "ari_bootstrap": np.mean(bs),
                         "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                         "eta2_suprafata": m11.eta2(lab, np.log1p(c["ems_mapped_area_ha"].to_numpy())),
                         "eta2_afectati": m11.eta2(lab, np.log1p(c["emdat_affected"].to_numpy()))})
    return pd.DataFrame(rows)


def anomaly_cards(core, bge):
    an = pd.read_csv(REPORTS / "structures_anomalies.csv")
    top = an[an["top5_toate"]].sort_values("scor_toate", ascending=False)
    zs = m11.zscores(core, bge)
    src = {c: b for b in ("imagine", "meteo", "text_struct") for c in m08.NUM_BLOCKS[b]}
    wrong = {"fire": ("s1_flooded", "s2_newwater", "s2_dmndwi"), "flood": ("s2_burnt", "s2_dnbr")}
    rows = []
    for i, r in top.iterrows():
        dev = zs.iloc[i].sort_values(key=abs, ascending=False).head(3)
        # semn de artefact: abaterea principală e pe un indice al celuilalt tip de eveniment
        art = any(k.startswith(w) for k in dev.index[:2] for w in wrong.get(r["category"], ()))
        rows.append({"eveniment": r["emsr_id"], "nume": str(r["name"])[:40], "tip": RO[r["category"]],
                     "țară": r["countries"], "an": r["year"],
                     "sursa abaterii": ", ".join(dict.fromkeys(SRC[src[k]] for k in dev.index)),
                     "abateri (z)": "; ".join(f"{k} {v:+.1f}" for k, v in dev.items()),
                     "posibil artefact": "da" if art else "",
                     "doar din combinare": "da" if r["doar_din_combinare"] else ""})
    return pd.DataFrame(rows)


def fig_central(core, Zo, ax_tab, mag):
    """Figura centrală: proiecția interpretată. x = axa care poartă hectarele, y = axa care poartă oamenii
    (alese din date: cel mai mare |ρ| pe tot setul, scoruri pe an nevăzut)."""
    d = mag[mag["subset"] == "toate"].set_index(["tinta", "axa"])
    ha, ppl = TARGETS["ems_mapped_area_ha"], TARGETS["emdat_affected"]
    rest = [a for a in ax_tab["axa"] if a != "PC1"]  # PC1 este tipul evenimentului
    ix = max(rest, key=lambda a: abs(d.loc[(ha, a), "rho"]))
    iy = max(rest, key=lambda a: abs(d.loc[(ppl, a), "rho"]))
    jx, jy = int(ix[2:]) - 1, int(iy[2:]) - 1
    sx, sy = np.sign(d.loc[(ha, ix), "rho"]), np.sign(d.loc[(ppl, iy), "rho"])  # orientare: dreapta/sus = mai mult
    t = ax_tab.set_index("axa")
    dom = lambda a: max(("imagine", "meteo", "text"), key=lambda s: t.loc[a, f"pondere_{s}"])
    fg, (a0, a1, a2) = plt.subplots(1, 3, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1.55, 0.75, 1.0]})

    # A: proiecția
    aff = np.log1p(core["emdat_affected"].astype(float).to_numpy())
    area = np.log1p(core["ems_mapped_area_ha"].astype(float).to_numpy())
    size = 14 + 9 * np.nan_to_num(area, nan=np.nanmedian(area))
    for c, col in m08.CAT_COLORS.items():
        mk = (core["category"] == c).to_numpy()
        a0.scatter(sx * Zo[mk, jx], sy * Zo[mk, jy], s=size[mk], color=col, alpha=0.45, lw=0, label=RO[c])
    has = ~np.isnan(aff)
    top = has & (aff >= np.nanquantile(aff, 0.75))
    a0.scatter(sx * Zo[top, jx], sy * Zo[top, jy], s=size[top] + 30, facecolors="none", edgecolors="#111", lw=1.1,
               label="EM-DAT: sfertul cu cei mai mulți afectați")
    for e in pd.unique(np.r_[core["emsr_id"].to_numpy()[np.argsort(-sx * Zo[:, jx])[:2]],
                             core["emsr_id"].to_numpy()[np.argsort(-sy * Zo[:, jy])[:3]]]):
        i = core.index[core["emsr_id"] == e][0]
        a0.annotate(f"{e} {str(core['countries'][i])[:10]} {core['year'][i]}", (sx * Zo[i, jx], sy * Zo[i, jy]),
                    fontsize=7.5, xytext=(4, 4), textcoords="offset points")
    lab = lambda a, tg, s: (f"{a} — {dom(a)} ({t.loc[a, 'pondere_' + dom(a)]:.0%} din axă)\n"
                            f"ρ cu {tg}: {s * d.loc[(tg, a), 'rho']:.2f}".replace(".", ","))
    a0.set_xlabel(lab(ix, ha, sx) + "   →  mai multe hectare")
    a0.set_ylabel(lab(iy, ppl, sy) + "   →  mai mulți oameni")
    a0.axhline(0, color="#999", lw=0.5)
    a0.axvline(0, color="#999", lw=0.5)
    a0.legend(fontsize=8, frameon=False, loc="upper left")
    a0.set_title("Proiecția interpretată (scoruri pe an nevăzut; mărimea punctului = suprafața EMS)",
                 fontsize=11, loc="left")

    # B: ce sursă face fiecare axă
    y = np.arange(K)[::-1]
    left = np.zeros(K)
    for s, col in (("imagine", "#8C8C8C"), ("meteo", "#B9C7D8"), ("text", "#1F3A5F")):
        v = ax_tab[f"pondere_{s}"].to_numpy()
        a1.barh(y, v, left=left, color=col, label=s)
        left += v
    a1.set_yticks(y, [f"{a}  ({v:.0%})" for a, v in zip(ax_tab["axa"], ax_tab["var"])], fontsize=9)
    a1.set_xlim(0, 1)
    a1.set_xlabel("ponderea sursei în axă")
    a1.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    a1.set_title("Din ce e făcută fiecare axă", fontsize=11, loc="left")

    # C: ce poartă fiecare axă
    for off, tg, col, mk in ((0.17, ha, "#C8702A", "o"), (-0.17, ppl, "#1F3A5F", "D")):
        r = d.loc[tg].loc[ax_tab["axa"]]
        a2.errorbar(r["rho"], y + off, xerr=[r["rho"] - r["lo"], r["hi"] - r["rho"]], fmt=mk, color=col, ms=5,
                    capsize=2, lw=1, label=f"{tg} (n = {int(r['n'].iloc[0])})")
    a2.axvline(0, color="#333", lw=0.6)
    a2.set_yticks(y, ax_tab["axa"], fontsize=9)
    a2.set_xlabel("ρ Spearman cu scorul axei, IC 95%")
    a2.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    a2.set_title("Ce poartă fiecare axă: hectare sau oameni", fontsize=11, loc="left")
    for a in (a0, a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fg.tight_layout()
    fg.savefig(FIG / "central.png", dpi=170)
    plt.close(fg)
    return ix, iy


def f2(x):
    return "—" if pd.isna(x) else f"{x:.2f}".replace(".", ",")


def main():
    core, bge = m08.load()
    core = core.reset_index(drop=True)
    full = np.ones(len(core), bool)
    fx, pca = fit(core, bge, full)
    Z = pca.transform(fx.transform(core, bge))
    ax = axes_table(core, bge, fx, pca, Z)
    Zo, agree = oos_scores(core, bge, pca)
    mag = magnitude(core, Zo)
    wt = within_type(core, bge)
    cards = anomaly_cards(core, bge)
    if core["emdat_affected"].notna().sum() >= 15:
        ix, iy = fig_central(core, Zo, ax, mag)
        print("figura centrală:", ix, "(hectare) ×", iy, "(oameni)")
    else:  # setul public nu are EM-DAT: axa oamenilor nu se poate alege, figura versionată rămâne
        print("fără EM-DAT: figura centrală nu se regenerează; coloana EM-DAT din raport rămâne goală")
    assert np.allclose(ax[["pondere_imagine", "pondere_meteo", "pondere_text"]].sum(1), 1, atol=1e-6)
    assert not np.isnan(Zo).any()

    L = ["# Pasul 12 — interpretarea axelor și a grupurilor (CP5)\n",
         f"n = {len(core)}; PCA pe toate sursele, k = {K}; varianță reținută "
         f"{f2(pca.explained_variance_ratio_.sum())}.\n", "## 1. Ce înseamnă axele\n",
         "| axa | var. | stabilitate (cos, bootstrap) | cos pe an nevăzut | imagine | meteo | text | η² tip |\n"
         "|---|---|---|---|---|---|---|---|"]
    for j, r in ax.iterrows():
        L.append(f"| {r['axa']} | {f2(r['var'])} | {f2(r['stabilitate_cos'])} | {f2(agree[j])} "
                 f"| {f2(r['pondere_imagine'])} | {f2(r['pondere_meteo'])} | {f2(r['pondere_text'])} "
                 f"| {f2(r['eta2_tip'])} |")
    L.append("")
    for _, r in ax.iterrows():
        L.append(f"**{r['axa']}** — trăsături: {r['trasaturi']}.  \n(+) termeni: {r['termeni_plus']}; prototipuri: "
                 f"{r['prototipuri_plus']}.  \n(−) termeni: {r['termeni_minus']}; prototipuri: "
                 f"{r['prototipuri_minus']}.\n")

    L.append("## 2. Ce axe poartă magnitudinea (scoruri pe an nevăzut, ρ Spearman [IC 95%])\n")
    for sub in SUBSETS:
        d = mag[mag["subset"] == sub]
        n = d.groupby("tinta")["n"].first()
        L.append(f"**{sub}** (n: " + ", ".join(f"{t} {n[t]}" for t in TARGETS.values()) + ")\n")
        L.append("| axa | " + " | ".join(TARGETS.values()) + " |\n|---|" + "---|" * len(TARGETS))
        for a in ax["axa"]:
            cells = []
            for t in TARGETS.values():
                r = d[(d["axa"] == a) & (d["tinta"] == t)].iloc[0]
                s = f"{f2(r['rho'])} [{f2(r['lo'])}; {f2(r['hi'])}]"
                cells.append(f"**{s}**" if r["semnificativ"] else s)
            L.append(f"| {a} | " + " | ".join(cells) + " |")
        L.append("")

    L.append("## 3. Grupuri în interiorul unui tip (fără trăsăturile de imagine în km²)\n")
    L.append("| tip | n | c | silhouette | cel mai mic grup | ARI bootstrap [IC 95%] | η² suprafață EMS | "
             "η² EM-DAT afectați |\n|---|---|---|---|---|---|---|---|")
    for _, r in wt.iterrows():
        L.append(f"| {r['tip']} | {r['n']} | {r['c']} | {f2(r['silhouette'])} | {r['min_grup']} "
                 f"| {f2(r['ari_bootstrap'])} [{f2(r['lo'])}; {f2(r['hi'])}] | {f2(r['eta2_suprafata'])} "
                 f"| {f2(r['eta2_afectati'])} |")

    L.append("\n## 4. Fișele celor 20 de anomalii (pasul 11)\n")
    L.append(cards.to_markdown(index=False))
    (REPORTS / "interpretation.md").write_text("\n".join(L) + "\n")
    print("scris", REPORTS / "interpretation.md")


if __name__ == "__main__":
    main()
