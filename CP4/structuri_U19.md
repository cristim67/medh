# CP4 · U19 — Structuri: grupări și anomalii în spațiul redus

Miloiu Cristi · U19 · Q19.2 · repo: <https://github.com/cristim67/medh> · pasul `pipeline/11_structures.py`
Toate cifrele vin din `reports/structures.md` și din fișierele `reports/structures_*.csv`.

## 1. Protocol

- **Date:** n = 391 evenimente EMS (Europa, 2017–2025: 235 incendii, 135 inundații, 21 furtuni), X = 391 × 1.047
  (14 imagine + 4 meteo + 5 câmpuri de text + 1.024 BGE-M3). Tipul evenimentului **nu** este în X.
- **Spațiul redus:** PCA după scalare și ponderare MFA, potrivite pe aceleași rânduri pe care se face gruparea.
  k din analiza paralelă Horn: imagine 5, meteo 2, text 45, toate 11; ablații: fără imagine 6, fără meteo 9,
  fără text 5.
- **Grupări:** k-means, GMM (covarianță diagonală), HDBSCAN (min_cluster_size 15); c = 2…8.
- **Metrici:** silhouette (media pe 5 seed-uri); ARI între seed-uri; **stabilitate la bootstrap** = 100 de
  reeșantionări cu înlocuire, cu tot lanțul (scalare, PCA, grupare) refăcut, ARI față de partiția de referință,
  cu percentilele 2,5–97,5; ARI față de tipul evenimentului.
- **Anomalii:** Isolation Forest, LOF (20 de vecini), eroare de reconstrucție PCA; consens = media rangurilor;
  top 5% = 20 de evenimente. Stabilitate: Jaccard al top 5% pe 100 de eșantioane bootstrap.
- **Caz nevăzut:** LOYO (fit pe 8 ani, anul rămas doar proiectat și atribuit), anul 2025 separat, România
  scoasă din fit.

## 2. Dovada centrală: ce apare doar din combinare

Două grupuri k-means; ARI între grupare și tipul evenimentului (1 = identic, 0 = întâmplare).

| spațiu | k | silhouette | stabilitate bootstrap (ARI) [IC 95%] | ARI ↔ tip, bootstrap [IC 95%] | ARI ↔ tip, an nevăzut [IC 95%] |
|---|---|---|---|---|---|
| imagine | 5 | 0,29 | 0,90 [0,07; 1,00] | 0,24 [−0,02; 0,34] | 0,32 [0,16; 0,48] |
| meteo | 2 | 0,48 | 0,98 [0,94; 1,00] | 0,60 [0,55; 0,66] | 0,60 [0,47; 0,73] |
| text | 45 | 0,25 | 0,75 [−0,02; 1,00] | 0,18 [−0,05; 0,91] | 0,01 [−0,06; 0,08] |
| **toate** | 11 | 0,25 | 0,98 [0,94; 1,00] | **0,83 [0,76; 0,89]** | 0,82 [0,76; 0,87] |
| fără imagine | 6 | 0,33 | 0,99 [0,95; 1,00] | 0,89 [0,85; 0,93] | 0,90 [0,83; 0,96] |
| fără meteo | 9 | 0,22 | 0,94 [0,44; 1,00] | 0,78 [0,32; 0,87] | 0,79 [0,68; 0,90] |
| fără text | 5 | 0,31 | 0,94 [0,85; 1,00] | 0,48 [0,38; 0,59] | 0,49 [0,37; 0,61] |

Controale (k-means, c = 2):

- **Plafon:** trei tipuri nu încap în două grupuri; cel mai bun ARI posibil este 0,93 (incendii vs. restul).
  Deci 0,83 pe toate sursele și 0,89 pe text + meteo sunt aproape de plafon.
- **Aliniere stricată:** dacă textul este permutat între evenimente (aceleași surse, același d, dar textul nu
  mai aparține evenimentului), ARI scade la 0,49 [0,45; 0,52] — cât dă varianta fără text (0,48). Câștigul
  vine din faptul că sursele descriu același eveniment, nu din numărul de coloane.
- **Alt c nu ajută o singură sursă:** cel mai bun ARI peste c = 2…8 este 0,27 pe imagine, 0,61 pe meteo și
  0,60 pe text (la c = 4), față de 0,82 pe toate.

Figura comparativă: `reports/figures/structures.png` (slide 2).

**Ce înseamnă.** Niciuna dintre surse nu separă singură incendiile de inundații și furtuni: prima tăietură a
fiecăreia este altceva.

- *Imaginea* împarte evenimentele după cât de senin a fost Sentinel-2 (`s2_ok` ±1,99 z), adică după nori.
- *Meteo* împarte după ploaie și temperatură (`era5_tp_event_mm` ±1,64 z); prinde 209 din 235 de incendii, dar
  pune 26 de incendii lângă inundații.
- *Textul* separă 76 de rapoarte care dau cifre (suprafață, oameni) de 315 care nu dau — stilul raportului, nu
  evenimentul; tăietura nici nu e stabilă la bootstrap (0,75 [−0,02; 1,00]).

Pe toate sursele, cele două grupuri sunt 229 incendii + 6 alte evenimente și 130 inundații + 20 furtuni +
6 incendii. Intervalul 0,76–0,89 nu se atinge cu al celei mai bune surse singure (0,55–0,66), iar pe ani
nevăzuți rezultatul se păstrează (0,82; anul 2025: 0,77).

**Ablația arată de unde vine.** Fără text, ARI scade la 0,48; fără meteo, la 0,78; fără imagine **crește** la
0,89. Structura apare din text + meteo: textul singur dă 0,18, meteo singur 0,60, împreună 0,89. Imaginea nu
contribuie la această grupare.

**La trei grupuri** nu mai apare nimic nou: al treilea grup (73 de evenimente) este grupul „rapoarte cu cifre”
al textului (Jaccard 0,96 cu un cluster din text), deci moștenit dintr-o singură sursă.

## 3. Numărul de grupuri și algoritmii

**Rezultatul central ține de k-means, nu și de GMM.** Cu GMM (covarianță diagonală), la c = 2, ARI ↔ tip la
bootstrap este 0,59 [0,00; 0,84] pe toate sursele, 0,64 [0,53; 0,72] pe meteo și 0,37 [−0,05; 0,81] pe text:
combinarea nu bate meteo singur, iar partițiile GMM sunt instabile (ARI bootstrap 0,76 [−0,02; 0,98] pe
toate). Explicația, verificată: tipul stă pe primele axe PCA, cele cu varianță mare. Dacă standardizez axele (varianță 1
pe fiecare, cum le tratează și GMM diagonal), k-means pe toate sursele scade de la 0,82 la −0,04. Rezultatul
central cere deci ca axele să cântărească proporțional cu varianța lor, adică distanța euclidiană din
spațiul PCA.

- Silhouette pe toate sursele: 0,25 (c = 2), 0,26 (c = 3 și 4), apoi scade → nu există un c clar.
- GMM alege c = 2 pe toate sursele (silhouette 0,21, ARI ↔ tip 0,64, bootstrap 0,76 [−0,02; 0,98]).
- HDBSCAN lasă 296 din 391 de evenimente ca zgomot pe toate sursele (bootstrap 0,44 [−0,09; 0,78]) → nu
  sunt insule dense, ci două grupuri largi și un continuum.
- ARI între seed-uri este 1,00 la k-means în toate spațiile, cu excepția meteo la c = 3 (0,92).
- **Grupările nu poartă magnitudinea:** η² ≤ 0,07 pentru suprafața EMS și ≤ 0,10 pentru EM-DAT afectați, în
  toate spațiile (c = 3). Magnitudinea este un gradient în interiorul grupurilor.

## 4. Ablație pe k (toate sursele, c = 2)

| k | silhouette | ARI ↔ tip | stabilitate bootstrap [IC 95%] |
|---|---|---|---|
| 2 | 0,57 | 0,79 | 0,98 [0,94; 1,00] |
| 3 | 0,46 | 0,79 | 0,98 [0,92; 1,00] |
| 5 | 0,36 | 0,82 | 0,97 [0,93; 1,00] |
| 11 | 0,25 | 0,82 | 0,98 [0,92; 1,00] |
| 20 | 0,20 | 0,83 | 0,98 [0,93; 1,00] |
| 50 | 0,17 | 0,83 | 0,98 [0,91; 1,00] |

Rezultatul nu depinde de k. Silhouette scade cu k (distanțele se uniformizează), deci nu se compară între
spații cu k diferit.

## 5. Anomalii

| spațiu | Jaccard bootstrap [IC 95%] | Jaccard IF între seed-uri | comune cu „toate” (din 20) |
|---|---|---|---|
| imagine | 0,71 [0,47; 1,00] | 0,76 | 10 |
| meteo | 0,78 [0,56; 1,00] | 0,84 | 4 |
| text | 0,37 [0,18; 0,53] | 0,36 | 2 |
| toate | 0,63 [0,39; 0,86] | 0,78 | 20 |

- Cei trei detectori se suprapun puțin pe toate sursele (IF ∩ LOF 0,43; cu reconstrucția 0,11 și 0,14) →
  raportez consensul, nu un singur detector.
- Din cele 20 de anomalii pe toate sursele, 12 sunt inundații (35% din nucleu), 7 incendii, 1 furtună.
- **3 din 20 apar doar din combinare** (nu sunt în top 10% al niciunei surse): EMSR294 (inundație, Grecia
  2018: textul raportează decese), EMSR694 (inundație, Spania 2023: precipitații antecedente foarte mici,
  −3,0 z) și EMSR523 (incendiu, Italia 2021: text lung, cu număr de persoane).
- Primele locuri sunt evenimente cunoscute: EMSR250 (incendiile din Portugalia, octombrie 2017), EMSR395
  (furtună, Portugalia 2019, vânt +7,7 z), EMSR323 (inundație, Spania 2018).
- Unele anomalii sunt artefacte ale imaginii: incendii cu `s1_flooded` sau `s2_newwater` mari (EMSR428,
  EMSR389, EMSR748).

## 6. Caz nevăzut

- **LOYO**, toate sursele, c = 2: silhouette pe anul de test 0,27 [0,21; 0,34]; ARI ↔ tip 0,82 [0,76; 0,87];
  partiția coincide cu cea din fit-ul complet (ARI 1,00).
- **Anul 2025** (n = 46): silhouette 0,35; ARI ↔ tip 0,77; 4% dintre evenimente trec pragul de anomalie
  (așteptat 5%).
- **România** (Q19.3): doar 5 evenimente în nucleu, toate inundații (EMSR293, 445, 710, 758, 802). Scoase
  din fit, ajung toate în grupul inundațiilor; 96% dintre cei 5 vecini au același tip; țările vecinilor:
  Italia 5, Finlanda 3, Germania 3, Spania 2, Ucraina 2. Una din 5 trece pragul de anomalie. Cu n = 5 este o
  ilustrare, nu un test.

## 7. Decizia de pivot

**Pivot parțial, confirmat.** Prima parte a întrebării rămâne („ce spune textul și nu spune imaginea despre
magnitudine, și invers”). Partea a doua („dezacordul e anticipat de incertitudinea textului”) se înlocuiește
cu „textul poartă oamenii, imaginea poartă hectarele”.

- Ipoteza despre incertitudine a fost respinsă la CP3 (ρ −0,06, p = 0,27).
- CP4 arată că structura de grup din date este tipul evenimentului și că grupările nu explică magnitudinea
  (η² ≤ 0,10) → magnitudinea se citește pe axe, nu pe clustere; asta fac la CP5.
- CP4 arată și că imaginea nu ajută gruparea (prima ei axă sunt norii), deci rolul ei rămâne cel din CP3:
  suprafața.

## 8. Limite

- Dovada centrală este pentru k-means; cu GMM nu se reproduce (secțiunea 3).
- Tipul evenimentului se poate afla și direct din text în regim supervizat (kNN 0,93 la CP2). Ce arată CP4
  este că, nesupervizat, tipul devine structura dominantă abia când textul și meteo sunt puse împreună.

- Reeșantionarea cu înlocuire pune duplicate în eșantion; la HDBSCAN asta schimbă densitatea locală.
- Anomaliile pe bootstrap sunt calculate pe evenimentele distincte din eșantion (~63% din date).
- Silhouette nu se compară între spații cu k diferit; de aceea dovada centrală folosește ARI față de tip.
- În interiorul unui tip nu am făcut încă grupări cu aria AOI scoasă (plan pentru săptămâna 11).
