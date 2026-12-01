# CP5 · U19 — Interpretare: ce înseamnă axele și grupurile

Miloiu Cristi · U19 · Q19.2 · repo: <https://github.com/cristim67/medh>
Explorator: <https://cristim67.github.io/medh/> · Notebook: `notebook/U19_explorare.ipynb`
Cifrele vin din `reports/interpretation.md` (pasul `pipeline/12_interpret.py`) și `reports/structures.md` (pasul 11).

## 1. Răspunsul la întrebarea de la CP0

Întrebarea de la CP0: *ce informație despre magnitudine poartă textul raportului și nu o poartă imaginea
Sentinel, și invers, iar dezacordul dintre ele e anticipat de incertitudinea textului?*

- **Prima parte: da, sursele spun lucruri diferite.** Imaginea poartă hectarele, textul poartă oamenii.
  Axa de imagine PC4 urmărește suprafața mapată (ρ 0,46 [0,38; 0,55]) și nu spune nimic despre persoanele
  afectate (ρ 0,05). Axa de text PC6 urmărește persoanele afectate (ρ 0,29 [0,11; 0,45]) și e legată negativ
  de suprafață (ρ −0,19 [−0,30; −0,09]).
- **A doua parte: nu.** Incertitudinea lexicală a textului nu anticipează dezacordul text–imagine
  (ρ −0,06, p = 0,27; CP3). De aceea, la CP4, partea a doua a întrebării a fost înlocuită cu „oameni din text
  vs. hectare din imagine”.

## 2. Ce înseamnă componentele

PCA pe toate sursele (X = 391 × 1.047), k = 11, reține 0,55 din varianță. Ponderea unei surse într-o axă =
suma pătratelor loadings pe coloanele ei.

| axa | var. | stabilitate (cos, bootstrap) | imagine | meteo | text | ce este |
|---|---|---|---|---|---|---|
| PC1 | 0,16 | 0,99 | 0,28 | 0,33 | 0,39 | **tipul evenimentului** (η² 0,80): ploaie +, temperatură −; „flood, heavy, rainfall” vs. „forest, wildfire, firefighters” |
| PC2 | 0,07 | 0,89 | 0,62 | 0,02 | 0,36 | apă nouă în S2 + decese în text; „people died” vs. formulări standard „rapid mapping” |
| PC3 | 0,06 | 0,90 | 0,23 | 0,03 | 0,74 | raportul dă cifre: „hectares, ha, 000, burnt” |
| PC4 | 0,05 | 0,88 | 0,87 | 0,01 | 0,11 | **km² arși, inundați, cu apă nouă → hectare** |
| PC5 | 0,04 | 0,80 | 0,69 | 0,05 | 0,26 | schimbarea de backscatter S1 (ΔVV, ΔVH) |
| PC6 | 0,04 | 0,76 | 0,29 | 0,03 | 0,68 | **raport lung, persoane, „evacuated, residents” → oameni** |
| PC7 | 0,03 | 0,76 | 0,15 | 0,46 | 0,39 | vântul maxim |
| PC10 | 0,02 | 0,76 | 0,61 | 0,17 | 0,23 | a doua axă a mărimii zonei (ρ −0,39 cu suprafața) |

PC8, PC9 și PC11 sunt axe de text fără legătură clară cu magnitudinea. Stabilitatea scade după PC4
(0,74–0,80), deci axele mici se interpretează cu prudență.

**Magnitudinea pe axe** (ρ Spearman, scoruri pe an nevăzut: PCA potrivit pe 8 ani, anul rămas doar proiectat;
IC 95% prin bootstrap):

| axa | suprafața EMS (n = 370) | EM-DAT afectați (n = 122) | aria AOI (n = 391) |
|---|---|---|---|
| PC1 | −0,14 [−0,22; −0,03] | −0,33 [−0,49; −0,15] | 0,49 [0,40; 0,56] |
| PC4 | **0,46 [0,38; 0,55]** | 0,05 [−0,12; 0,23] | 0,41 [0,33; 0,48] |
| PC6 | −0,19 [−0,30; −0,09] | **0,29 [0,11; 0,45]** | −0,13 [−0,22; −0,04] |
| PC10 | −0,39 [−0,47; −0,30] | 0,02 [−0,13; 0,18] | −0,39 [−0,47; −0,30] |

În interiorul unui tip se păstrează: la incendii PC4 ↔ suprafață 0,64 [0,54; 0,70] și PC6 ↔ afectați
0,32 [0,05; 0,54]; la inundații PC6 ↔ afectați 0,26 [0,01; 0,52].

Figura centrală: `reports/figures/central.png` (slide 2).

## 3. Ce înseamnă grupurile

- **Două grupuri = tipul evenimentului.** k-means pe toate sursele: 229 de incendii + 6 alte evenimente și
  130 de inundații + 20 de furtuni + 6 incendii (ARI cu tipul 0,83 [0,76; 0,89]; CP4). Pentru fenomen: felul
  dezastrului este structura dominantă și se vede abia când textul și meteo sunt puse împreună.
- **Al treilea grup** (73 de evenimente) este stilul raportului: rapoartele care dau cifre. Nu e o proprietate
  a evenimentului.
- **În interiorul unui tip nu sunt grupuri.** Fără trăsăturile de imagine în km²: silhouette ≤ 0,17 la
  incendii și ≤ 0,23 la inundații; stabilitatea la bootstrap e 0,71–0,80 la incendii (c = 2–4) și 0,38–0,44
  la inundații. Magnitudinea e un gradient, nu clase „mic / mare”.
- **Anomalii** (top 5% = 20): 12 inundații, 7 incendii, 1 furtună. 7 din 20 par artefacte de imagine
  (abaterea principală e pe indicele celuilalt tip: apă la un incendiu, „ars” la o inundație); restul sunt
  evenimente extreme reale (EMSR250, incendiile din Portugalia 2017; EMSR395, furtună cu vânt +7,7 z).
  3 din 20 se văd doar din combinarea surselor.

## 4. Limitele răspunsului

1. **Hectarele din imagine sunt și mărimea zonei mapate.** PC4 și PC10 sunt la fel de legate de aria AOI
   (0,41 / −0,39) ca de suprafața mapată; cu aceste date nu le pot despărți.
2. **Legătura cu oamenii e slabă și pe puține evenimente.** ρ 0,29, n = 122; EM-DAT e potrivit la nivel de
   țară, deci mai multe activări EMS pot primi aceeași cifră.
3. **Circularitate.** Suprafața EMS e delimitată chiar pe imagini satelitare; textul EMS e scris adesea după
   ce au fost văzute imaginile.
4. **Depinde de metodă.** Tipul apare ca grup doar cu k-means și axe ponderate după varianță; cu GMM sau cu
   axe standardizate nu (CP4).
5. **Imaginea e slabă la inundații.** S2 senin lipsește la majoritatea inundațiilor; S1 poartă semnalul.
6. **România:** 5 evenimente, toate inundații → comparația cu Europa (Q19.3) rămâne o ilustrare.

## 5. Explorator și notebook

- **Explorator** (`docs/index.html`, generat de `pipeline/13_explorer.py`): un punct = un eveniment. Filtre pe
  **perioadă** (ani), **obiect** (tip, țară, căutare după cod sau nume), **sursă** (spațiul PCA: toate /
  imagine / meteo / text) și **grup** (k-means cu 2 sau 3 grupuri, anomalii). Axele au descriere citibilă
  (trăsături și cuvinte dominante). Click pe punct → raportul EMS, valorile, abaterile și linkul către pagina
  Copernicus a evenimentului.
- **Notebook** (`notebook/U19_explorare.ipynb`): rulează dintr-o clonă curată, cu `uv sync` și o comandă
  (pașii sunt în README), în mai puțin de un minut. Folosește `data/public/`.
- **Ce nu se reface din repo:** valorile EM-DAT nu sunt în setul public (licența nu permite redistribuirea),
  deci coloana „EM-DAT afectați” se recalculează doar cu export propriu. Notebook-ul arată în acest caz figura
  deja calculată.
