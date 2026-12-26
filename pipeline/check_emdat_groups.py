"""Verificare (CP6): IC bootstrap pe grupuri (emdat_dis_no) pentru ρ(axa, EM-DAT afectați), față de IC-ul pe evenimente.
Mai multe activări EMS pot primi aceeași cifră EM-DAT (potrivire la nivel de țară). Scrie reports/emdat_group_ci.md.
Rulare: uv run python pipeline/check_emdat_groups.py (cere EM-DAT, deci data/interim)."""
import importlib.util, sys, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "pipeline")
spec = importlib.util.spec_from_file_location("m12", "pipeline/12_interpret.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
core, bge = m.m08.load(); core = core.reset_index(drop=True)
fx, pca = m.fit(core, bge, np.ones(len(core), bool))
Zo, _ = m.oos_scores(core, bge, pca)
y = np.log1p(core["emdat_affected"].astype(float).to_numpy()); g = core["emdat_dis_no"].to_numpy()
ok = ~np.isnan(y); ids = np.unique(g[ok])
L = [f"n evenimente {ok.sum()} | dezastre EM-DAT (DisNo) unice {len(ids)}", ""]
rng = np.random.default_rng(0)
members = {d: np.where(ok & (g == d))[0] for d in ids}
for j in (0, 3, 5, 9):
    x = Zo[:, j]
    bs = []
    for _ in range(2000):
        i = np.concatenate([members[d] for d in rng.choice(ids, len(ids))])
        bs.append(spearmanr(x[i], y[i]).statistic)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # un punct pe DisNo: media scorurilor
    xm = np.array([x[members[d]].mean() for d in ids]); ym = np.array([y[members[d]][0] for d in ids])
    r1 = spearmanr(xm, ym)
    L.append(f"- PC{j+1}: rho {spearmanr(x[ok], y[ok]).statistic:.2f} IC grupuri [{lo:.2f}; {hi:.2f}] | pe DisNo (n={len(ids)}): {r1.statistic:.2f} p={r1.pvalue:.3f}")
print("\n".join(L)); open("reports/emdat_group_ci.md", "w").write("# ρ(axa, EM-DAT afectați): IC 95% bootstrap pe dezastre\n\n" + "\n".join(L) + "\n")
