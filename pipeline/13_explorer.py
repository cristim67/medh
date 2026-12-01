"""Pasul 13: exploratorul interactiv — o pagină statică (docs/index.html), cu datele incluse.

Un punct = un eveniment EMS. Filtre: perioadă (ani), obiect (tip, țară, căutare), sursă (spațiul PCA: toate /
imagine / meteo / text), grup (k-means c = 2 sau 3, anomalii top 5%). Click pe punct → evenimentul real
(text, valori, link către pagina Copernicus EMS). Axele au etichete citibile (trăsăturile și termenii dominanți).

Valorile EM-DAT nu intră în pagină (licența nu permite redistribuirea).

Ieșire: docs/index.html (servit de GitHub Pages)
Rulare: uv run python pipeline/13_explorer.py   (după 11)
"""
import importlib
import json

import numpy as np
import pandas as pd
from shapely import wkt
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

from config import REPORTS, ROOT

m08 = importlib.import_module("08_explore")
m11 = importlib.import_module("11_structures")
OUT = ROOT / "docs" / "index.html"
SPACES = {s: m11.SPACES[s] for s in ("toate", "imagine", "meteo", "text")}
N_AX = 6
RO = m11.RO
NICE = {
    "s1_dvv": "S1 ΔVV", "s1_dvh": "S1 ΔVH", "s1_flooded": "S1 fracție inundată", "s1_flooded_km2": "S1 km² inundați",
    "s2_dndvi": "S2 dNDVI", "s2_dnbr": "S2 dNBR", "s2_dmndwi": "S2 dMNDWI", "s2_burnt": "S2 fracție arsă",
    "s2_burnt_km2": "S2 km² arși", "s2_newwater": "S2 fracție apă nouă", "s2_newwater_km2": "S2 km² apă nouă",
    "s2_clear_pre": "S2 senin înainte", "s2_clear_post": "S2 senin după", "s2_ok": "S2 utilizabil",
    "era5_tp_event_mm": "ploaie la eveniment (mm)", "era5_tp_antecedent_mm": "ploaie înainte (mm)",
    "era5_t2m_max_c": "temperatura maximă (°C)", "era5_wind10m_max_ms": "vânt maxim (m/s)",
    "txt_area_ha": "text: hectare", "txt_people": "text: persoane", "txt_deaths": "text: decese",
    "txt_has_number": "text: are cifre", "txt_len_words": "text: lungime",
}
assert set(NICE) == {c for cols in m08.NUM_BLOCKS.values() for c in cols}


def space_data(core, bge, blocks, k, Tz, terms):
    fx = m08.FoldX(core, bge, blocks)
    X = fx.transform(core, bge)
    pca = PCA(k, random_state=0).fit(X)
    Z = pca.transform(X)
    feat = np.array([f for _, f in fx.names()])
    num = ~np.char.startswith(feat, "bge:")
    axes = []
    for j in range(min(k, N_AX)):
        load = pca.components_[j]
        parts = []
        if num.any():
            top = np.argsort(-np.abs(np.where(num, load, 0)))[:3]
            parts.append(", ".join(f"{NICE[feat[i]]} {'+' if load[i] > 0 else '−'}" for i in top))
        if (~num).any():  # partea BGE-M3 nu se citește direct: termenii TF-IDF cei mai corelați cu scorul
            r = Tz.T @ ((Z[:, j] - Z[:, j].mean()) / Z[:, j].std()) / len(Z)
            parts.append("cuvinte +: " + ", ".join(terms[np.argsort(-r)[:3]])
                         + " | −: " + ", ".join(terms[np.argsort(r)[:3]]))
        axes.append({"label": f"PC{j + 1} ({pca.explained_variance_ratio_[j]:.0%})", "desc": " · ".join(parts)})
    return axes, np.round(Z[:, :N_AX], 3).tolist()


def group_names(lab, cat):
    out = {}
    for g in sorted(set(lab)):
        vc = pd.Series(cat[lab == g]).value_counts()
        out[int(g)] = f"G{g + 1}: " + ", ".join(f"{RO[t]} {n}" for t, n in vc.items())
    return out


def main():
    core, bge = m08.load()
    core = core.reset_index(drop=True)
    ks = m11.choose_k(core, bge, m08.loyo(core["year"]))
    asg = pd.read_csv(REPORTS / "structures_assignments.csv")
    an = pd.read_csv(REPORTS / "structures_anomalies.csv")
    assert (asg["emsr_id"] == core["emsr_id"]).all() and (an["emsr_id"] == core["emsr_id"]).all()
    zs = m11.zscores(core, bge)
    tv = TfidfVectorizer(**m08.TFIDF).fit(core["text"])
    T = tv.transform(core["text"]).toarray()
    Tz = (T - T.mean(0)) / (T.std(0) + 1e-12)
    cat = core["category"].to_numpy()

    spaces = {}
    for s, blocks in SPACES.items():
        axes, Z = space_data(core, bge, blocks, ks[s], Tz, tv.get_feature_names_out())
        spaces[s] = {"k": ks[s], "axes": axes, "Z": Z,
                     "g2": asg[f"{s}_c2"].tolist(), "g3": asg[f"{s}_c3"].tolist(),
                     "n2": group_names(asg[f"{s}_c2"].to_numpy(), cat),
                     "n3": group_names(asg[f"{s}_c3"].to_numpy(), cat),
                     "anom": an[f"top5_{s}"].astype(int).tolist(), "score": an[f"scor_{s}"].round(3).tolist()}

    num = lambda v, d=1: None if pd.isna(v) else round(float(v), d)
    events = []
    for i, r in core.iterrows():
        pt = wkt.loads(r["centroid"]) if isinstance(r["centroid"], str) else None
        dev = zs.iloc[i].sort_values(key=abs, ascending=False).head(4)
        events.append({
            "id": r["emsr_id"], "name": str(r["name"]), "tip": RO[r["category"]], "tara": str(r["countries"]),
            "an": int(r["year"]), "data": str(r["t0"])[:10],
            "lon": num(pt.x, 2) if pt else None, "lat": num(pt.y, 2) if pt else None,
            "text": str(r["text"]), "aoi": num(r["aoi_area_km2"]), "ha": num(r["ems_mapped_area_ha"]),
            "s2": int(r["s2_ok"]), "doar": int(an["doar_din_combinare"][i]),
            "vals": {NICE[c]: num(r[c], 2) for c in ("era5_tp_event_mm", "era5_t2m_max_c", "era5_wind10m_max_ms",
                                                      "s1_flooded_km2", "s2_burnt_km2", "txt_people", "txt_deaths")},
            "dev": [[NICE[k], round(float(v), 1)] for k, v in dev.items()]})

    data = {"events": events, "spaces": spaces, "colors": {RO[k]: v for k, v in m08.CAT_COLORS.items()}}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    print("scris", OUT, f"({OUT.stat().st_size / 1e3:.0f} kB, {len(events)} evenimente)")


HTML = r"""<!doctype html>
<html lang="ro">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>U19 · Explorator: dezastre din text, satelit și meteo</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>
  :root { --bg:#f4f1ea; --card:#fff; --ink:#1c2733; --mute:#5d6975; --line:#d9d4c7; --accent:#1F3A5F; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
  header { padding:14px 20px 6px; }
  h1 { font:600 19px Georgia,serif; margin:0 0 2px; }
  header p { margin:0; color:var(--mute); max-width:1100px; }
  main { display:grid; grid-template-columns:250px minmax(0,1fr) 330px; gap:12px; padding:10px 20px 20px; align-items:start; }
  section { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:12px; }
  h2 { font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--mute); margin:12px 0 5px; }
  h2:first-child { margin-top:0; }
  label { display:block; margin:3px 0; }
  select, input[type=text] { width:100%; padding:5px 6px; border:1px solid var(--line); border-radius:4px; background:#fff; color:var(--ink); font:inherit; }
  .row { display:flex; gap:6px; align-items:center; }
  .row select { flex:1; }
  #plot { width:100%; height:560px; }
  #axdesc { color:var(--mute); font-size:12.5px; margin-top:6px; }
  #count { font-weight:600; }
  #detail h3 { font:600 16px Georgia,serif; margin:0 0 4px; }
  #detail .meta { color:var(--mute); margin-bottom:8px; }
  #detail .txt { background:var(--bg); border-radius:4px; padding:8px; max-height:210px; overflow:auto; font-size:13px; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  td { padding:2px 0; border-bottom:1px solid #eee; }
  td:last-child { text-align:right; font-variant-numeric:tabular-nums; }
  a { color:var(--accent); }
  button { font:inherit; padding:5px 10px; border:1px solid var(--line); border-radius:4px; background:#fff; cursor:pointer; margin-top:10px; }
  .tag { display:inline-block; padding:1px 7px; border-radius:10px; background:var(--bg); border:1px solid var(--line); font-size:12px; margin:0 4px 4px 0; }
  @media (max-width:1000px) { main { grid-template-columns:1fr; padding:10px 16px; } #plot { height:440px; } }
</style>
</head>
<body>
<header>
  <h1>Ce spune textul și nu spune satelitul — exploratorul evenimentelor</h1>
  <p>391 de activări Copernicus EMS (Europa, 2017–2025). Un punct = un eveniment, așezat în spațiul PCA al sursei alese.
     Click pe un punct pentru raportul și valorile lui. MEDE · U19 · Miloiu Cristi ·
     <a href="https://github.com/cristim67/medh">cod și date</a></p>
</header>
<main>
  <section id="filters">
    <h2>Sursă (spațiul)</h2>
    <select id="space" aria-label="Sursă"></select>
    <h2>Axe</h2>
    <div class="row"><span>X</span><select id="ax" aria-label="Axa X"></select></div>
    <div class="row" style="margin-top:4px"><span>Y</span><select id="ay" aria-label="Axa Y"></select></div>
    <h2>Culoare</h2>
    <select id="color" aria-label="Culoare">
      <option value="tip">tipul evenimentului</option><option value="g2">grup (k-means, 2)</option>
      <option value="g3">grup (k-means, 3)</option><option value="anom">anomalie (top 5%)</option>
      <option value="an">anul</option>
    </select>
    <h2>Perioadă</h2>
    <div class="row"><select id="y0" aria-label="Din anul"></select><span>–</span><select id="y1" aria-label="Până în anul"></select></div>
    <h2>Obiect</h2>
    <div id="types"></div>
    <select id="country" aria-label="Țară" style="margin-top:4px"></select>
    <input type="text" id="q" placeholder="caută cod sau nume (ex. EMSR250)" aria-label="Caută" style="margin-top:4px">
    <h2>Grup</h2>
    <select id="group" aria-label="Grup"></select>
    <select id="anom" aria-label="Anomalii" style="margin-top:4px">
      <option value="all">cu și fără anomalii</option><option value="only">doar anomaliile (top 5%)</option>
      <option value="none">fără anomalii</option>
    </select>
    <button id="reset">Resetează filtrele</button>
  </section>
  <section>
    <div><span id="count"></span> evenimente afișate; restul rămân în gri.</div>
    <div id="plot"></div>
    <div id="axdesc"></div>
  </section>
  <section id="detail"><h2>Evenimentul ales</h2><p style="color:var(--mute)">Click pe un punct din grafic.</p></section>
</main>
<script>
const D = __DATA__;
const E = D.events, $ = id => document.getElementById(id);
const PAL = ["#1F3A5F", "#C8702A", "#5B8C5A", "#8E5572"];
const years = [...new Set(E.map(e => e.an))].sort();
const opt = (v, t) => `<option value="${v}">${t}</option>`;
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

$("space").innerHTML = Object.keys(D.spaces).map(s => opt(s, s === "toate" ? "toate sursele" : "doar " + s)).join("");
$("y0").innerHTML = $("y1").innerHTML = years.map(y => opt(y, y)).join("");
$("country").innerHTML = opt("", "toate țările") + [...new Set(E.map(e => e.tara))].sort().map(c => opt(esc(c), esc(c))).join("");
$("types").innerHTML = Object.keys(D.colors).map(t =>
  `<label><input type="checkbox" class="tp" value="${t}" checked> ${t}</label>`).join("");

function setAxes() {
  const ax = D.spaces[$("space").value].axes, o = ax.map((a, i) => opt(i, a.label)).join("");
  $("ax").innerHTML = $("ay").innerHTML = o;
  $("ay").value = Math.min(1, ax.length - 1);
}
function setGroups() {
  const S = D.spaces[$("space").value], part = $("color").value === "g3" ? "n3" : "n2";
  $("group").innerHTML = opt("", "toate grupurile (" + (part === "n3" ? 3 : 2) + ")") +
    Object.entries(S[part]).map(([g, n]) => opt(g, esc(n))).join("");
}
function reset() {
  $("y0").value = years[0]; $("y1").value = years[years.length - 1];
  document.querySelectorAll(".tp").forEach(c => c.checked = true);
  $("country").value = ""; $("q").value = ""; $("group").value = ""; $("anom").value = "all";
}
function render() {
  const S = D.spaces[$("space").value], ix = +$("ax").value, iy = +$("ay").value, mode = $("color").value;
  const part = mode === "g3" ? "g3" : "g2", names = S[part === "g3" ? "n3" : "n2"];
  const types = [...document.querySelectorAll(".tp:checked")].map(c => c.value);
  const y0 = +$("y0").value, y1 = +$("y1").value, q = $("q").value.trim().toLowerCase();
  const grp = $("group").value, an = $("anom").value, ctry = $("country").value;
  const on = E.map((e, i) => e.an >= Math.min(y0, y1) && e.an <= Math.max(y0, y1) && types.includes(e.tip) &&
    (!ctry || e.tara === ctry) && (!q || (e.id + " " + e.name).toLowerCase().includes(q)) &&
    (grp === "" || S[part][i] === +grp) && (an === "all" || (an === "only") === !!S.anom[i]));
  const idx = E.map((_, i) => i), shown = idx.filter(i => on[i]);
  const pts = (ii, extra) => Object.assign({ type: "scatter", mode: "markers",
    x: ii.map(i => S.Z[i][ix]), y: ii.map(i => S.Z[i][iy]), customdata: ii,
    text: ii.map(i => `${E[i].id} · ${E[i].tip} · ${E[i].tara} ${E[i].an}<br>${esc(E[i].name)}`),
    hovertemplate: "%{text}<extra></extra>" }, extra);
  const traces = [pts(idx.filter(i => !on[i]), { name: "în afara filtrelor", hoverinfo: "skip", hovertemplate: null,
    marker: { color: "#c9c9c9", size: 5, opacity: 0.35 } })];
  if (mode === "an") {
    traces.push(pts(shown, { name: "evenimente", showlegend: false, marker: { size: 8, opacity: 0.8,
      color: shown.map(i => E[i].an), colorscale: "Viridis", colorbar: { title: "an", thickness: 12 } } }));
  } else {
    const key = i => mode === "tip" ? E[i].tip : mode === "anom" ? (S.anom[i] ? "anomalie" : "obișnuit") : names[S[part][i]];
    const cats = mode === "tip" ? Object.keys(D.colors) : mode === "anom" ? ["obișnuit", "anomalie"] : Object.values(names);
    cats.forEach((c, n) => traces.push(pts(shown.filter(i => key(i) === c), { name: c, marker: { size: 8, opacity: 0.8,
      color: mode === "tip" ? D.colors[c] : mode === "anom" ? ["#9aa5b1", "#C0392B"][n] : PAL[n],
      line: { width: 0.5, color: "#fff" } } })));
  }
  Plotly.react("plot", traces, { margin: { l: 55, r: 10, t: 10, b: 50 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff",
    xaxis: { title: S.axes[ix].label, zeroline: true, zerolinecolor: "#ddd", gridcolor: "#f0f0f0" },
    yaxis: { title: S.axes[iy].label, zeroline: true, zerolinecolor: "#ddd", gridcolor: "#f0f0f0" },
    legend: { orientation: "h", y: -0.16 }, hovermode: "closest" }, { responsive: true, displaylogo: false });
  $("count").textContent = shown.length + " din " + E.length;
  $("axdesc").innerHTML = `<b>X · ${S.axes[ix].label}:</b> ${esc(S.axes[ix].desc)}<br><b>Y · ${S.axes[iy].label}:</b> ${esc(S.axes[iy].desc)}`;
}
function show(i) {
  const e = E[i], S = D.spaces[$("space").value], f = v => v === null ? "—" : v.toLocaleString("ro-RO");
  const rows = [["aria AOI (km²)", f(e.aoi)], ["suprafața mapată de EMS (ha)", f(e.ha)],
    ...Object.entries(e.vals).map(([k, v]) => [k, f(v)])];
  $("detail").innerHTML = `<h2>Evenimentul ales</h2>
    <h3>${esc(e.name)}</h3>
    <div class="meta">${e.id} · ${e.tip} · ${esc(e.tara)} · ${e.data}${e.lat !== null ? ` · ${e.lat}°N, ${e.lon}°E` : ""}<br>
      <a href="https://mapping.emergency.copernicus.eu/activations/${e.id}/" target="_blank" rel="noopener">pagina Copernicus EMS ↗</a></div>
    <div><span class="tag">${esc(S.n2[S.g2[i]])}</span>${S.anom[i] ? '<span class="tag">anomalie în acest spațiu</span>' : ""}
      ${e.doar ? '<span class="tag">anomalie doar din combinare</span>' : ""}${e.s2 ? "" : '<span class="tag">S2 cu nori</span>'}</div>
    <h2>Raportul (text EMS)</h2><div class="txt">${esc(e.text)}</div>
    <h2>Valori</h2><table>${rows.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join("")}</table>
    <h2>Cele mai mari abateri (z)</h2><table>${e.dev.map(d => `<tr><td>${d[0]}</td><td>${d[1] > 0 ? "+" : ""}${d[1].toLocaleString("ro-RO")}</td></tr>`).join("")}</table>
    <p style="color:var(--mute);font-size:12px">Scor de anomalie în acest spațiu: ${S.score[i].toLocaleString("ro-RO")} (rang mediu, 0–1).</p>`;
}
setAxes(); setGroups(); reset(); render();
$("plot").on("plotly_click", ev => { const i = ev.points[0].customdata; if (i !== undefined) show(i); });
$("space").onchange = () => { setAxes(); setGroups(); render(); };
$("color").onchange = () => { setGroups(); render(); };
["ax", "ay", "y0", "y1", "country", "group", "anom"].forEach(id => $(id).onchange = render);
$("q").oninput = render;
document.querySelectorAll(".tp").forEach(c => c.onchange = render);
$("reset").onclick = () => { reset(); render(); };
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
