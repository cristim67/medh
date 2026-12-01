"""Pasul 13: exploratorul interactiv — o pagină statică (docs/index.html), cu datele incluse.

Un punct = un eveniment EMS. Filtre: perioadă (ani), obiect (tip, țară, căutare), sursă (spațiul PCA: toate /
imagine / meteo / text), grup (k-means c = 2 sau 3, anomalii top 5%). Click pe punct → evenimentul real
(harta făcută de EMS, locul pe hartă, textul raportului, valori, link către pagina Copernicus EMS). Pe axe: componente PCA, cu ce crește spre fiecare capăt (trăsături și cuvinte), sau mărimi măsurate, în
unitățile lor. Grafice pregătite pentru tipul evenimentului, vreme, hectare vs. oameni și anomalii.

Valorile EM-DAT nu intră în pagină (licența nu permite redistribuirea).

Ieșire: docs/index.html (servit de GitHub Pages)
Rulare: uv run python pipeline/13_explorer.py   (după 11)
"""
import importlib
import json
import re

import numpy as np
import pandas as pd
from shapely import wkt
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

from config import INTERIM, RAW, REPORTS, ROOT

m08 = importlib.import_module("08_explore")
m11 = importlib.import_module("11_structures")
OUT = ROOT / "docs" / "index.html"
SPACES = {s: m11.SPACES[s] for s in ("toate", "imagine", "meteo", "text")}
N_AX = 6
RO = m11.RO
NICE = {
    "s1_dvv": "schimbare radar (VV)", "s1_dvh": "schimbare radar (VH)",
    "s1_flooded": "parte din zonă inundată (radar)", "s1_flooded_km2": "km² inundați (radar)",
    "s2_dndvi": "schimbare de vegetație (NDVI)", "s2_dnbr": "schimbare a indicelui de ardere (NBR)",
    "s2_dmndwi": "schimbare a indicelui de apă (MNDWI)", "s2_burnt": "parte din zonă arsă (optic)",
    "s2_burnt_km2": "km² arși (optic)", "s2_newwater": "parte din zonă cu apă nouă (optic)",
    "s2_newwater_km2": "km² cu apă nouă (optic)", "s2_clear_pre": "cer senin înainte",
    "s2_clear_post": "cer senin după", "s2_ok": "imagine optică fără nori",
    "era5_tp_event_mm": "ploaie în zilele evenimentului (mm)", "era5_tp_antecedent_mm": "ploaie în zilele dinainte (mm)",
    "era5_t2m_max_c": "temperatura maximă (°C)", "era5_wind10m_max_ms": "vânt maxim (m/s)",
    "txt_area_ha": "raportul: hectare menționate", "txt_people": "raportul: persoane menționate",
    "txt_deaths": "raportul: decese menționate", "txt_has_number": "raportul: conține cifre",
    "txt_len_words": "raportul: lungime (cuvinte)",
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
        ends = {1: [], -1: []}  # ce crește spre capătul pozitiv / negativ al axei
        if num.any():
            for i in np.argsort(-np.abs(np.where(num, load, 0)))[:4]:
                ends[int(np.sign(load[i]))].append(NICE[feat[i]])
        if (~num).any():  # partea BGE-M3 nu se citește direct: termenii TF-IDF cei mai corelați cu scorul
            r = Tz.T @ ((Z[:, j] - Z[:, j].mean()) / Z[:, j].std()) / len(Z)
            ends[1].append("cuvinte din raport: " + ", ".join(terms[np.argsort(-r)[:3]]))
            ends[-1].append("cuvinte din raport: " + ", ".join(terms[np.argsort(r)[:3]]))
        axes.append({"label": f"Componenta {j + 1}", "var": f"{pca.explained_variance_ratio_[j]:.0%}",
                     "pos": "; ".join(ends[1][:3]) or "valori mari", "neg": "; ".join(ends[-1][:3]) or "valori mici"})
    return axes, np.round(Z[:, :N_AX], 3).tolist()


def people_hectares():
    """Axele din spațiul „toate” care poartă hectarele și oamenii (pasul 12), pentru vederea gata făcută."""
    f = REPORTS / "interpretation_magnitude.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[(d["subset"] == "toate") & (d["axa"] != "PC1")].dropna(subset=["rho"])
    out = []
    for t in ("suprafața EMS (ha)", "EM-DAT afectați"):
        r = d[d["tinta"] == t]
        if r.empty:
            return None
        r = r.loc[r["rho"].abs().idxmax()]
        out.append((int(r["axa"][2:]) - 1, float(r["rho"])))
    return out if all(j < N_AX for j, _ in out) else None


def thumbnails():
    """Miniaturile hărților produse de EMS (delimitare / evaluare), din paginile activărilor salvate la pasul 1.
    Până la 3 pe eveniment, câte una pe zonă (AOI). Lista se păstrează în INTERIM, ca să existe și în setul public.
    Activările din API-ul nou (EMSR656+) nu au miniaturi publicate pe pagină."""
    f = INTERIM / "ems_thumbnails.json"
    pages = RAW / "ems" / "pages"
    if pages.exists():
        out = {}
        for page in sorted(pages.glob("*.html")):
            urls = dict.fromkeys(re.findall(r'https://cems-mapping-website[^"]*_thumbnail\.jpg', page.read_text(errors="ignore")))
            per_aoi = {}
            for u in urls:
                # două scheme de denumire: EMSR207_01MIRANDADOCORVO_02GRADING_… (până în 2019) și
                # EMSR353_AOI01_DEL_PRODUCT_… (din 2019); hărțile de referință (REF) nu arată evenimentul
                m = (re.search(r"/EMSR\d+_(\d+)([A-Z0-9]+)_\d*(DELINEATION|GRADING)_", u)
                     or re.search(r"/EMSR\d+_AOI(\d+)()_(DEL|GRA|FEP)_", u))
                if m:
                    kind = {"D": "delimitarea zonei afectate", "G": "evaluarea pagubelor",
                            "F": "prima estimare"}[m.group(3)[0]]
                    per_aoi.setdefault(m.group(1), [u, f"{m.group(2).title() or 'zona ' + m.group(1)} · {kind}"])
            if per_aoi:
                out[page.stem] = list(per_aoi.values())[:3]
        f.write_text(json.dumps(out, ensure_ascii=False))
    return json.loads(f.read_text()) if f.exists() else {}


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
    thumbs = thumbnails()
    print("evenimente cu hărți EMS:", sum(e in thumbs for e in core["emsr_id"]), "din", len(core))
    events = []
    for i, r in core.iterrows():
        pt = wkt.loads(r["centroid"]) if isinstance(r["centroid"], str) else None
        dev = zs.iloc[i].sort_values(key=abs, ascending=False).head(4)
        events.append({
            "id": r["emsr_id"], "name": str(r["name"]), "tip": RO[r["category"]], "tara": str(r["countries"]),
            "an": int(r["year"]), "data": str(r["t0"])[:10],
            "lon": num(pt.x, 2) if pt else None, "lat": num(pt.y, 2) if pt else None,
            "text": str(r["text"]), "aoi": num(r["aoi_area_km2"]), "ha": num(r["ems_mapped_area_ha"]),
            "s2": int(r["s2_ok"]), "doar": int(an["doar_din_combinare"][i]), "img": thumbs.get(r["emsr_id"], []),
            "vals": {NICE[c]: num(r[c], 2) for c in ("era5_tp_event_mm", "era5_t2m_max_c", "era5_wind10m_max_ms",
                                                      "s1_flooded_km2", "s2_burnt_km2", "txt_people", "txt_deaths")},
            "dev": [[NICE[k], round(float(v), 1)] for k, v in dev.items()]})

    raw = {NICE[c]: {"v": [num(v, 3) for v in core[c]], "log": c in m08.LOG}
           for cols in m08.NUM_BLOCKS.values() for c in cols if c not in ("s2_ok", "txt_has_number")}
    raw["aria zonei mapate (km²)"] = {"v": [num(v, 1) for v in core["aoi_area_km2"]], "log": True}
    raw["suprafața afectată, după EMS (ha)"] = {"v": [num(v, 1) for v in core["ems_mapped_area_ha"]], "log": True}
    ph = people_hectares()
    if ph:  # notă pe cele două axe: ce măsoară, cu corelația de pe ani nevăzuți
        for (j, rho), what in zip(ph, ("suprafața afectată (hectare)", "numărul de persoane afectate (EM-DAT)")):
            spaces["toate"]["axes"][j]["note"] = (f"urmărește {what}: ρ = {rho:.2f}".replace(".", ",")
                                                  + (" (invers)" if rho < 0 else ""))
        ends = [("suprafață afectată mică", "suprafață afectată mare"),
                ("raport scurt, fără oameni", "raport lung, despre oameni afectați")]
        for (j, rho), (lo, hi) in zip(ph, ends):  # titlu pe înțeles, orientat după semnul corelației
            spaces["toate"]["axes"][j]["title"] = f"◀ {lo if rho > 0 else hi}      |      {hi if rho > 0 else lo} ▶"
    ax_file = REPORTS / "interpretation_axes.csv"
    if ax_file.exists() and pd.read_csv(ax_file)["eta2_tip"][0] > 0.5:  # prima axă desparte tipurile
        z1 = np.array(spaces["toate"]["Z"])[:, 0]
        fire_left = z1[cat == "fire"].mean() < z1[cat == "flood"].mean()
        a, b = "incendiu: cald, uscat, senin", "inundație sau furtună: ploaie"
        spaces["toate"]["axes"][0]["title"] = f"◀ {a if fire_left else b}      |      {b if fire_left else a} ▶"
    data = {"events": events, "spaces": spaces, "raw": raw, "ph": [j for j, _ in ph] if ph else None,
            "colors": {RO[k]: v for k, v in m08.CAT_COLORS.items()}}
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
  main { display:grid; grid-template-columns:250px minmax(0,1fr); gap:12px; padding:10px 20px 20px; align-items:start; }
  section { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:12px; }
  h2 { font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--mute); margin:12px 0 5px; }
  h2:first-child { margin-top:0; }
  label { display:block; margin:3px 0; }
  select, input[type=text] { width:100%; padding:5px 6px; border:1px solid var(--line); border-radius:4px; background:#fff; color:var(--ink); font:inherit; }
  .row { display:flex; gap:6px; align-items:center; }
  .row select { flex:1; }
  #plot { width:100%; height:560px; }
  #axdesc { font-size:13px; margin-top:8px; display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  #axdesc div { background:var(--bg); border-radius:4px; padding:8px 10px; }
  #axdesc b { display:block; margin-bottom:2px; }
  #axdesc span { color:var(--mute); }
  #views { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 4px; }
  #views button { margin:0; }
  #views button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
  #help { color:var(--mute); font-size:13px; margin:6px 0 0; }
  #count { font-weight:600; }
  /* panoul evenimentului: sertar peste pagină, cu derulare proprie */
  #detail { position:fixed; top:0; right:0; height:100vh; width:min(600px,94vw); overflow-y:auto; z-index:10;
            background:var(--card); border-left:1px solid var(--line); padding:14px 16px 24px;
            box-shadow:-8px 0 24px rgba(0,0,0,.12); transform:translateX(105%); transition:transform .2s ease; }
  #detail.open { transform:none; }
  @media (prefers-reduced-motion: reduce) { #detail { transition:none; } }
  #close { float:right; margin:0 0 6px 8px; padding:2px 9px; font-size:16px; line-height:1.3; }
  #detail h3 { font:600 16px Georgia,serif; margin:0 0 4px; }
  #detail .meta { color:var(--mute); margin-bottom:8px; }
  #detail .txt { background:var(--bg); border-radius:4px; padding:8px; max-height:210px; overflow:auto; font-size:13px; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  td { padding:2px 0; border-bottom:1px solid #eee; }
  td:last-child { text-align:right; font-variant-numeric:tabular-nums; }
  a { color:var(--accent); }
  #detail figure { margin:8px 0 0; }
  #detail figure img { width:100%; border:1px solid var(--line); border-radius:4px; display:block; background:var(--bg); }
  #detail figcaption { color:var(--mute); font-size:12px; margin-top:3px; }
  #strip { display:flex; gap:6px; margin-top:6px; }
  #strip img { width:64px; height:46px; object-fit:cover; border:2px solid var(--line); border-radius:4px; cursor:pointer; }
  #strip img.on { border-color:var(--accent); }
  #detail iframe { width:100%; height:240px; border:1px solid var(--line); border-radius:4px; display:block; }
  button { font:inherit; padding:5px 10px; border:1px solid var(--line); border-radius:4px; background:#fff; cursor:pointer; margin-top:10px; }
  .tag { display:inline-block; padding:1px 7px; border-radius:10px; background:var(--bg); border:1px solid var(--line); font-size:12px; margin:0 4px 4px 0; }
  @media (max-width:1000px) { main { grid-template-columns:1fr; padding:10px 16px; } #plot { height:440px; }
    #axdesc { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>Ce spune textul și nu spune satelitul — exploratorul evenimentelor</h1>
  <p>391 de activări Copernicus EMS (Europa, 2017–2025). Un punct = un eveniment; punctele apropiate sunt evenimente
     asemănătoare. Alege un grafic pregătit, apoi click pe un punct pentru raportul și valorile lui. MEDE · U19 · Miloiu Cristi ·
     <a href="https://github.com/cristim67/medh">cod și date</a></p>
</header>
<main>
  <section id="filters">
    <h2>Sursă (spațiul)</h2>
    <select id="space" aria-label="Sursă"></select>
    <h2>Ce pun pe axe</h2>
    <div class="row"><span>↔</span><select id="ax" aria-label="Axa orizontală"></select></div>
    <div class="row" style="margin-top:4px"><span>↕</span><select id="ay" aria-label="Axa verticală"></select></div>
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
    <div><b>Grafice pregătite:</b></div>
    <div id="views"></div>
    <p id="help"></p>
    <div style="margin-top:6px"><span id="count"></span> evenimente afișate; restul rămân în gri.</div>
    <div id="plot"></div>
    <div id="axdesc"></div>
  </section>
</main>
<aside id="detail" aria-label="Evenimentul ales"></aside>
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

const short = t => t.split(";")[0].replace("cuvinte din raport: ", "„") + (t.startsWith("cuvinte") ? "”" : "");
function setAxes() {
  const ax = D.spaces[$("space").value].axes, keep = [$("ax").value, $("ay").value];
  const o = `<optgroup label="Componente (amestec de trăsături)">` +
    ax.map((a, i) => opt("pc:" + i, `${a.label}: ${short(a.neg)} ↔ ${short(a.pos)}`)).join("") +
    `</optgroup><optgroup label="Mărimi măsurate">` +
    Object.keys(D.raw).map(k => opt("raw:" + esc(k), esc(k))).join("") + `</optgroup>`;
  $("ax").innerHTML = $("ay").innerHTML = o;
  $("ax").value = keep[0] && keep[0].startsWith("raw:") ? keep[0] : "pc:0";
  $("ay").value = keep[1] && keep[1].startsWith("raw:") ? keep[1] : "pc:" + Math.min(1, ax.length - 1);
}
const cut = (t, n) => t.length > n ? t.slice(0, n - 1) + "…" : t;
const LOGT = [0, 1, 10, 100, 1000, 10000, 100000, 1000000];
function axisOf(id, S) {
  const v = $(id).value;
  if (v.startsWith("raw:")) {
    const k = v.slice(4), r = D.raw[k];
    return { vals: r.v.map(x => x === null ? null : r.log ? Math.log10(1 + x) : x), title: k, name: k,
      text: "Mărime măsurată, în unitățile ei" + (r.log ? "; scară logaritmică." : ".") +
        (r.v.some(x => x === null) ? " Evenimentele fără valoare nu apar." : ""),
      layout: r.log ? { tickvals: LOGT.map(x => Math.log10(1 + x)), ticktext: LOGT.map(x => x.toLocaleString("ro-RO")) } : {} };
  }
  const j = +v.slice(3), a = S.axes[j];
  return { vals: S.Z.map(z => z[j]), title: a.title || `◀ ${cut(short(a.neg), 38)}      |      ${cut(short(a.pos), 38)} ▶`, name: a.label,
    text: `<span>spre + :</span> ${esc(a.pos)}<br><span>spre − :</span> ${esc(a.neg)}<br>` +
      `<span>Explică ${a.var} din diferențele dintre evenimente.` + (a.note ? ` Această axă ${esc(a.note)}.` : "") + `</span>`,
    layout: {} };
}
const VIEWS = [
  { name: "Ce fel de eveniment", space: "toate", ax: "pc:0", ay: "pc:1", color: "tip",
    help: "Toate sursele la un loc. Pe orizontală, incendiile (cald, uscat, cer senin) stau în stânga, iar inundațiile și furtunile (ploaie) în dreapta: tipul evenimentului se vede fără să fie dat ca intrare." },
  { name: "Vremea: ploaie și temperatură", space: "toate", ax: "raw:ploaie în zilele evenimentului (mm)", ay: "raw:temperatura maximă (°C)", color: "tip",
    help: "Două mărimi măsurate, în unitățile lor. E graficul cel mai ușor de citit: fiecare punct e un eveniment, așezat după câtă ploaie a căzut și cât de cald a fost." },
];
if (D.ph) VIEWS.push({ name: "Hectare (imagine) și oameni (text)", space: "toate", ax: "pc:" + D.ph[0], ay: "pc:" + D.ph[1], color: "tip",
    help: "Răspunsul la întrebarea proiectului. Orizontala e o axă făcută aproape doar din imagine și urmărește suprafața afectată; verticala e o axă făcută mai ales din text și urmărește numărul de persoane afectate." });
VIEWS.push({ name: "Anomaliile", space: "toate", ax: "pc:0", ay: "pc:1", color: "anom",
    help: "Cele 20 de evenimente (5%) care nu seamănă cu restul. Click pe un punct roșu ca să vezi ce îl face neobișnuit." });
function view(n) {
  const v = VIEWS[n];
  $("space").value = v.space; setAxes(); $("ax").value = v.ax; $("ay").value = v.ay; $("color").value = v.color;
  setGroups(); mark(n); render();
}
function mark(n) {
  document.querySelectorAll("#views button").forEach((b, i) => b.classList.toggle("on", i === n));
  $("help").textContent = n === null ? "Grafic propriu: punctele apropiate sunt evenimente asemănătoare pe axele alese." : VIEWS[n].help;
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
  const S = D.spaces[$("space").value], AX = axisOf("ax", S), AY = axisOf("ay", S), mode = $("color").value;
  const part = mode === "g3" ? "g3" : "g2", names = S[part === "g3" ? "n3" : "n2"];
  const types = [...document.querySelectorAll(".tp:checked")].map(c => c.value);
  const y0 = +$("y0").value, y1 = +$("y1").value, q = $("q").value.trim().toLowerCase();
  const grp = $("group").value, an = $("anom").value, ctry = $("country").value;
  const on = E.map((e, i) => e.an >= Math.min(y0, y1) && e.an <= Math.max(y0, y1) && types.includes(e.tip) &&
    (!ctry || e.tara === ctry) && (!q || (e.id + " " + e.name).toLowerCase().includes(q)) &&
    (grp === "" || S[part][i] === +grp) && (an === "all" || (an === "only") === !!S.anom[i]));
  const idx = E.map((_, i) => i), shown = idx.filter(i => on[i]);
  const pts = (ii, extra) => Object.assign({ type: "scatter", mode: "markers",
    x: ii.map(i => AX.vals[i]), y: ii.map(i => AY.vals[i]), customdata: ii,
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
  Plotly.react("plot", traces, { margin: { l: 70, r: 10, t: 10, b: 55 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff",
    xaxis: Object.assign({ title: { text: AX.title, font: { size: 12 } }, zeroline: true, zerolinecolor: "#ddd", gridcolor: "#f0f0f0" }, AX.layout),
    yaxis: Object.assign({ title: { text: AY.title, font: { size: 12 } }, zeroline: true, zerolinecolor: "#ddd", gridcolor: "#f0f0f0" }, AY.layout),
    legend: { orientation: "h", y: -0.16 }, hovermode: "closest" }, { responsive: true, displaylogo: false });
  $("count").textContent = shown.length + " din " + E.length;
  $("axdesc").innerHTML = `<div><b>↔ Orizontală: ${esc(AX.name)}</b>${AX.text}</div><div><b>↕ Verticală: ${esc(AY.name)}</b>${AY.text}</div>`;
}
function pick(i, k) {
  const m = E[i].img[k];
  $("big").src = m[0]; $("big").alt = "Hartă Copernicus EMS: " + m[1];
  $("mapa").href = m[0].replace("_thumbnail.jpg", ".pdf");
  $("cap").textContent = m[1] + " · click pentru harta întreagă (PDF) · © Copernicus EMS";
  document.querySelectorAll("#strip img").forEach((el, n) => el.classList.toggle("on", n === k));
}
function show(i) {
  const e = E[i], S = D.spaces[$("space").value], f = v => v === null ? "—" : v.toLocaleString("ro-RO");
  const rows = [["aria AOI (km²)", f(e.aoi)], ["suprafața mapată de EMS (ha)", f(e.ha)],
    ...Object.entries(e.vals).map(([k, v]) => [k, f(v)])];
  $("detail").innerHTML = `<button id="close" aria-label="Închide panoul" title="Închide (Esc)" onclick="hide()">✕</button><h2>Evenimentul ales</h2>
    <h3>${esc(e.name)}</h3>
    <div class="meta">${e.id} · ${e.tip} · ${esc(e.tara)} · ${e.data}${e.lat !== null ? ` · ${e.lat}°N, ${e.lon}°E` : ""}<br>
      <a href="https://mapping.emergency.copernicus.eu/activations/${e.id}/" target="_blank" rel="noopener">pagina Copernicus EMS ↗</a></div>
    <div><span class="tag">${esc(S.n2[S.g2[i]])}</span>${S.anom[i] ? '<span class="tag">anomalie în acest spațiu</span>' : ""}
      ${e.doar ? '<span class="tag">anomalie doar din combinare</span>' : ""}${e.s2 ? "" : '<span class="tag">S2 cu nori</span>'}</div>
    ${e.img.length ? `<h2>Harta făcută de Copernicus EMS</h2>
      <figure><a id="mapa" target="_blank" rel="noopener"><img id="big" alt=""></a><figcaption id="cap"></figcaption></figure>
      ${e.img.length > 1 ? `<div id="strip">${e.img.map((m, k) => `<img src="${m[0]}" alt="${esc(m[1])}" title="${esc(m[1])}" onclick="pick(${i},${k})">`).join("")}</div>` : ""}` : ""}
    ${e.lat !== null ? `<h2>Unde s-a întâmplat</h2>
      <iframe loading="lazy" title="Hartă cu locul evenimentului" src="https://www.openstreetmap.org/export/embed.html?bbox=${e.lon - 1.6},${e.lat - 1},${e.lon + 1.6},${e.lat + 1}&layer=mapnik&marker=${e.lat},${e.lon}"></iframe>
      <div style="color:var(--mute);font-size:12px">© OpenStreetMap${e.img.length ? "" : " · pentru această activare EMS nu publică miniaturi ale hărților"}</div>` : ""}
    <h2>Raportul (text EMS)</h2><div class="txt">${esc(e.text)}</div>
    <h2>Valori</h2><table>${rows.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join("")}</table>
    <h2>Cele mai mari abateri (z)</h2><table>${e.dev.map(d => `<tr><td>${d[0]}</td><td>${d[1] > 0 ? "+" : ""}${d[1].toLocaleString("ro-RO")}</td></tr>`).join("")}</table>
    <p style="color:var(--mute);font-size:12px">Scor de anomalie în acest spațiu: ${S.score[i].toLocaleString("ro-RO")} (rang mediu, 0–1).</p>`;
  if (e.img.length) pick(i, 0);
  $("detail").classList.add("open"); $("detail").scrollTop = 0;
}
function hide() { $("detail").classList.remove("open"); }
document.addEventListener("keydown", ev => { if (ev.key === "Escape") hide(); });
// click în afara sertarului îl închide; un click pe alt punct îl redeschide imediat, cu evenimentul nou
document.addEventListener("mousedown", ev => { if (!$("detail").contains(ev.target)) hide(); });
$("views").innerHTML = VIEWS.map((v, i) => `<button onclick="view(${i})">${v.name}</button>`).join("");
reset(); view(0);
$("plot").on("plotly_click", ev => { const i = ev.points[0].customdata; if (i !== undefined) show(i); });
$("space").onchange = () => { setAxes(); setGroups(); mark(null); render(); };
$("color").onchange = () => { setGroups(); mark(null); render(); };
["ax", "ay"].forEach(id => $(id).onchange = () => { mark(null); render(); });
["y0", "y1", "country", "group", "anom"].forEach(id => $(id).onchange = render);
$("q").oninput = render;
document.querySelectorAll(".tp").forEach(c => c.onchange = render);
$("reset").onclick = () => { reset(); render(); };
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
