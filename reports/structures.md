# Pasul 11 — grupări și anomalii în spațiul redus (CP4)

n = 391 evenimente; spații PCA, k pe spațiu (Horn): imagine 5, meteo 2, text 45, toate 11, fără imagine 6, fără meteo 9, fără text 5; 5 seed-uri; B = 100 bootstrap.

## 1. O sursă vs. toate — k-means la c = 2 și c = 3

| spațiu | c | silhouette | ARI între seed-uri | ARI bootstrap [IC 95%] | ARI ↔ tip | ARI ↔ tip, bootstrap [IC 95%] |
|---|---|---|---|---|---|---|
| imagine | 2 | 0,29 | 1,00 | 0,90 [0,07; 1,00] | 0,27 | 0,24 [-0,02; 0,34] |
| imagine | 3 | 0,33 | 1,00 | 0,88 [0,68; 1,00] | 0,25 | 0,21 [0,10; 0,30] |
| meteo | 2 | 0,48 | 1,00 | 0,98 [0,94; 1,00] | 0,61 | 0,60 [0,55; 0,66] |
| meteo | 3 | 0,39 | 0,92 | 0,63 [0,33; 0,96] | 0,38 | 0,47 [0,35; 0,63] |
| text | 2 | 0,25 | 1,00 | 0,75 [-0,02; 1,00] | -0,04 | 0,18 [-0,05; 0,91] |
| text | 3 | 0,15 | 1,00 | 0,96 [0,65; 1,00] | 0,59 | 0,59 [0,53; 0,73] |
| toate | 2 | 0,25 | 1,00 | 0,98 [0,94; 1,00] | 0,82 | 0,83 [0,76; 0,89] |
| toate | 3 | 0,26 | 1,00 | 0,94 [0,62; 1,00] | 0,53 | 0,54 [0,47; 0,74] |
| fără imagine | 2 | 0,33 | 1,00 | 0,99 [0,95; 1,00] | 0,89 | 0,89 [0,85; 0,93] |
| fără imagine | 3 | 0,37 | 1,00 | 0,98 [0,94; 1,00] | 0,57 | 0,58 [0,53; 0,64] |
| fără meteo | 2 | 0,22 | 1,00 | 0,94 [0,44; 1,00] | 0,81 | 0,78 [0,32; 0,87] |
| fără meteo | 3 | 0,25 | 1,00 | 0,94 [0,60; 1,00] | 0,51 | 0,51 [0,44; 0,60] |
| fără text | 2 | 0,31 | 1,00 | 0,94 [0,85; 1,00] | 0,49 | 0,48 [0,38; 0,59] |
| fără text | 3 | 0,34 | 1,00 | 0,86 [0,59; 0,99] | 0,42 | 0,39 [0,20; 0,50] |

**Depinde de algoritm?** ARI ↔ tip la bootstrap, c = 2 (k-means | GMM): imagine 0,24 [-0,02; 0,34] | 0,22 [-0,00; 0,32]; meteo 0,60 [0,55; 0,66] | 0,64 [0,53; 0,72]; text 0,18 [-0,05; 0,91] | 0,37 [-0,05; 0,81]; toate 0,83 [0,76; 0,89] | 0,59 [-0,00; 0,84]; fără imagine 0,89 [0,85; 0,93] | 0,67 [-0,05; 0,90]; fără meteo 0,78 [0,32; 0,87] | 0,42 [-0,05; 0,79]; fără text 0,48 [0,38; 0,59] | 0,26 [0,01; 0,54].

Cel mai bun ARI ↔ tip peste c = 2…8 (partiția de referință): imagine 0,27 | 0,27; meteo 0,61 | 0,67; text 0,60 | 0,75; toate 0,82 | 0,64; fără imagine 0,89 | 0,81; fără meteo 0,81 | 0,64; fără text 0,49 | 0,17.

**Controale.** Plafonul ARI cu 2 grupuri pentru 3 tipuri: 0,93. Aliniere stricată (textul permutat între evenimente, 20 permutări, k-means c = 2): ARI ↔ tip 0,49 [0,45; 0,52]. Axe PCA standardizate (varianță 1 pe fiecare axă), k-means c = 2: toate -0,04, fără imagine -0,04 → tipul stă pe axele cu varianță mare; dacă toate axele cântăresc la fel, se pierde.


## 2. Numărul de grupuri ales prin silhouette, pe algoritm

| spațiu | algoritm | c ales | zgomot | silhouette | ARI bootstrap [IC 95%] | ARI ↔ tip |
|---|---|---|---|---|---|---|
| imagine | k-means | 4 | 0 | 0,34 | 0,89 [0,55; 0,99] | 0,10 |
| imagine | GMM | 2 | 0 | 0,26 | 0,86 [0,05; 1,00] | 0,23 |
| imagine | HDBSCAN | 2 | 182 | 0,48 | 0,83 [0,31; 0,93] | 0,12 |
| meteo | k-means | 2 | 0 | 0,48 | 0,98 [0,94; 1,00] | 0,61 |
| meteo | GMM | 2 | 0 | 0,47 | 0,85 [0,68; 0,98] | 0,67 |
| meteo | HDBSCAN | 2 | 214 | 0,67 | 0,55 [0,30; 0,74] | 0,14 |
| text | k-means | 2 | 0 | 0,25 | 0,75 [-0,02; 1,00] | -0,04 |
| text | GMM | 3 | 0 | 0,15 | 0,84 [0,17; 1,00] | 0,59 |
| text | HDBSCAN | 2 | 129 | 0,24 | 0,26 [-0,08; 0,69] | -0,01 |
| toate | k-means | 4 | 0 | 0,26 | 0,89 [0,66; 0,97] | 0,51 |
| toate | GMM | 2 | 0 | 0,21 | 0,76 [-0,02; 0,98] | 0,64 |
| toate | HDBSCAN | 2 | 296 | 0,52 | 0,44 [-0,09; 0,78] | 0,22 |
| fără imagine | k-means | 4 | 0 | 0,39 | 0,90 [0,73; 1,00] | 0,58 |
| fără imagine | GMM | 3 | 0 | 0,37 | 0,92 [0,63; 1,00] | 0,56 |
| fără imagine | HDBSCAN | 2 | 36 | 0,31 | 0,95 [0,88; 1,00] | -0,02 |
| fără meteo | k-means | 4 | 0 | 0,26 | 0,87 [0,71; 0,96] | 0,44 |
| fără meteo | GMM | 4 | 0 | 0,24 | 0,72 [0,44; 0,92] | 0,37 |
| fără meteo | HDBSCAN | 2 | 299 | 0,55 | 0,24 [-0,13; 0,80] | 0,28 |
| fără text | k-means | 3 | 0 | 0,34 | 0,86 [0,59; 0,99] | 0,42 |
| fără text | GMM | 3 | 0 | 0,23 | 0,61 [0,28; 0,90] | 0,15 |
| fără text | HDBSCAN | 2 | 333 | 0,56 | 0,50 [0,00; 0,82] | 0,14 |

Silhouette pe c (k-means):

| spatiu       |    2 |    3 |    4 |    5 |    6 |    7 |    8 |
|:-------------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| imagine      | 0.29 | 0.33 | 0.34 | 0.32 | 0.32 | 0.33 | 0.3  |
| meteo        | 0.48 | 0.39 | 0.39 | 0.37 | 0.35 | 0.36 | 0.35 |
| text         | 0.25 | 0.15 | 0.17 | 0.14 | 0.14 | 0.15 | 0.15 |
| toate        | 0.25 | 0.26 | 0.26 | 0.23 | 0.21 | 0.18 | 0.17 |
| fără imagine | 0.33 | 0.37 | 0.39 | 0.33 | 0.3  | 0.3  | 0.3  |
| fără meteo   | 0.22 | 0.25 | 0.26 | 0.26 | 0.24 | 0.2  | 0.19 |
| fără text    | 0.31 | 0.34 | 0.29 | 0.26 | 0.27 | 0.24 | 0.24 |

## 3. Ce apare doar din combinare

**c = 2.** ARI între partiția pe toate sursele și partiția pe o sursă: imagine 0,36, meteo 0,75, text -0,00. Cel mai bun Jaccard al fiecărui cluster combinat cu un cluster dintr-o sursă: cluster 0 (n = 235): imagine 0,69, meteo 0,89, text 0,43; cluster 1 (n = 156): imagine 0,64, meteo 0,85, text 0,47.

|   cluster |   n | tip                                   | țări (top 3)                     | ce îl deosebește (Δ z)                                                         |   AOI km² (med.) |   EMS ha (med.) |   EM-DAT afectați (med.) | prototipuri               |
|----------:|----:|:--------------------------------------|:---------------------------------|:-------------------------------------------------------------------------------|-----------------:|----------------:|-------------------------:|:--------------------------|
|         0 | 235 | incendiu 229, inundație 5, furtună 1  | Greece 81, Spain 63, Portugal 21 | era5_tp_event_mm -1.67; era5_t2m_max_c +1.50; s2_clear_post +1.32; s2_ok +1.26 |            185   |          1777   |                     4359 | EMSR760, EMSR512, EMSR579 |
|         1 | 156 | inundație 130, furtună 20, incendiu 6 | Italy 30, Germany 19, France 17  | era5_tp_event_mm +1.67; era5_t2m_max_c -1.50; s2_clear_post -1.32; s2_ok -1.26 |           1369.5 |          1321.6 |                     1000 | EMSR732, EMSR668, EMSR764 |

**c = 3.** ARI între partiția pe toate sursele și partiția pe o sursă: imagine 0,33, meteo 0,45, text 0,91. Cel mai bun Jaccard al fiecărui cluster combinat cu un cluster dintr-o sursă: cluster 0 (n = 165): imagine 0,56, meteo 0,44, text 0,95; cluster 1 (n = 73): imagine 0,19, meteo 0,22, text 0,96; cluster 2 (n = 153): imagine 0,64, meteo 0,84, text 0,93.

|   cluster |   n | tip                                   | țări (top 3)                     | ce îl deosebește (Δ z)                                                          |   AOI km² (med.) |   EMS ha (med.) |   EM-DAT afectați (med.) | prototipuri               |
|----------:|----:|:--------------------------------------|:---------------------------------|:--------------------------------------------------------------------------------|-----------------:|----------------:|-------------------------:|:--------------------------|
|         0 | 165 | incendiu 162, inundație 2, furtună 1  | Greece 77, Spain 36, Portugal 11 | era5_tp_event_mm -1.31; s2_clear_post +1.07; s2_ok +1.03; s2_clear_pre +1.01    |            172.4 |          1772.1 |                     7500 | EMSR760, EMSR835, EMSR593 |
|         1 |  73 | incendiu 67, inundație 6              | Spain 27, Portugal 10, Germany 9 | txt_has_number +2.50; txt_area_ha +2.18; txt_people +1.31; era5_t2m_max_c +0.74 |            238.6 |          1793   |                     3500 | EMSR368, EMSR628, EMSR591 |
|         2 | 153 | inundație 127, furtună 20, incendiu 6 | Italy 30, Germany 19, France 16  | era5_tp_event_mm +1.64; era5_t2m_max_c -1.49; s2_clear_post -1.35; s2_ok -1.28  |           1363.3 |          1320.1 |                     1000 | EMSR732, EMSR668, EMSR284 |

Primele grupuri ale fiecărei surse (k-means, c = 2), ca să se vadă ce împarte fiecare:

*imagine*

|   cluster |   n | tip                                    | țări (top 3)                   | ce îl deosebește (Δ z)                                                     |   AOI km² (med.) |   EMS ha (med.) |   EM-DAT afectați (med.) |
|----------:|----:|:---------------------------------------|:-------------------------------|:---------------------------------------------------------------------------|-----------------:|----------------:|-------------------------:|
|         0 | 195 | incendiu 172, inundație 22, furtună 1  | Greece 80, Spain 53, Italy 21  | s2_ok +1.99; s2_clear_post +1.60; s2_clear_pre +1.48; era5_t2m_max_c +1.25 |            240.3 |          1986.8 |                     4718 |
|         1 | 196 | inundație 113, incendiu 63, furtună 20 | Germany 31, Italy 25, Spain 22 | s2_ok -1.99; s2_clear_post -1.60; s2_clear_pre -1.48; era5_t2m_max_c -1.25 |            844.1 |          1225.6 |                     1000 |

*meteo*

|   cluster |   n | tip                                    | țări (top 3)                     | ce îl deosebește (Δ z)                                                                 |   AOI km² (med.) |   EMS ha (med.) |   EM-DAT afectați (med.) |
|----------:|----:|:---------------------------------------|:---------------------------------|:---------------------------------------------------------------------------------------|-----------------:|----------------:|-------------------------:|
|         0 | 219 | incendiu 209, inundație 9, furtună 1   | Greece 78, Spain 60, Portugal 21 | era5_tp_event_mm -1.64; era5_t2m_max_c +1.55; s2_ok +1.31; era5_tp_antecedent_mm -1.31 |            199.3 |          1986.8 |                     3750 |
|         1 | 172 | inundație 126, incendiu 26, furtună 20 | Italy 33, France 19, Germany 18  | era5_tp_event_mm +1.64; era5_t2m_max_c -1.55; s2_ok -1.31; era5_tp_antecedent_mm +1.31 |           1127.4 |          1185.5 |                     1000 |

*text*

|   cluster |   n | tip                                     | țări (top 3)                      | ce îl deosebește (Δ z)                                                          |   AOI km² (med.) |   EMS ha (med.) |   EM-DAT afectați (med.) |
|----------:|----:|:----------------------------------------|:----------------------------------|:--------------------------------------------------------------------------------|-----------------:|----------------:|-------------------------:|
|         0 |  76 | incendiu 67, inundație 8, furtună 1     | Spain 28, Portugal 10, Germany 10 | txt_has_number +2.53; txt_area_ha +2.10; txt_people +1.34; era5_t2m_max_c +0.69 |            240.4 |            1793 |                     3500 |
|         1 | 315 | incendiu 168, inundație 127, furtună 20 | Greece 85, Spain 47, Italy 38     | txt_has_number -2.53; txt_area_ha -2.10; txt_people -1.34; era5_t2m_max_c -0.69 |            465.9 |            1626 |                     3000 |

Magnitudinea explicată de grupări (η², k-means c = 3; log suprafață EMS / log EM-DAT afectați):

| spațiu | η² suprafață EMS | η² EM-DAT afectați |
|---|---|---|
| imagine | 0,04 | 0,10 |
| meteo | 0,02 | 0,06 |
| text | 0,01 | 0,09 |
| toate | 0,02 | 0,09 |
| fără imagine | 0,01 | 0,09 |
| fără meteo | 0,02 | 0,09 |
| fără text | 0,07 | 0,08 |

## 4. Caz nevăzut — LOYO (fit pe 8 ani, anul rămas doar atribuit)

| spațiu | c | silhouette pe test | ARI ↔ tip pe test | ARI față de fit-ul complet | Isolation Forest: peste pragul de 95% din train (așteptat 0,05) |
|---|---|---|---|---|---|
| imagine | 2 | 0,31 [0,25; 0,37] | 0,32 [0,16; 0,48] | 1,00 [1,00; 1,00] | 0,07 [0,04; 0,11] |
| imagine | 3 | 0,33 [0,29; 0,37] | 0,28 [0,16; 0,40] | 0,98 [0,92; 1,00] | 0,07 [0,04; 0,11] |
| meteo | 2 | 0,48 [0,44; 0,53] | 0,60 [0,47; 0,73] | 1,00 [1,00; 1,00] | 0,06 [0,01; 0,10] |
| meteo | 3 | 0,33 [0,29; 0,38] | 0,45 [0,35; 0,55] | 0,66 [0,48; 0,84] | 0,06 [0,01; 0,10] |
| text | 2 | 0,31 [0,26; 0,36] | 0,01 [-0,06; 0,08] | 1,00 [1,00; 1,00] | 0,01 [-0,01; 0,03] |
| text | 3 | 0,21 [0,16; 0,27] | 0,61 [0,47; 0,76] | 1,00 [1,00; 1,00] | 0,01 [-0,01; 0,03] |
| toate | 2 | 0,27 [0,21; 0,34] | 0,82 [0,76; 0,87] | 1,00 [1,00; 1,00] | 0,05 [0,00; 0,10] |
| toate | 3 | 0,27 [0,20; 0,35] | 0,55 [0,44; 0,66] | 0,98 [0,95; 1,00] | 0,05 [0,00; 0,10] |
| fără imagine | 2 | 0,38 [0,31; 0,44] | 0,90 [0,83; 0,96] | 1,00 [1,00; 1,00] | 0,05 [0,03; 0,08] |
| fără imagine | 3 | 0,40 [0,34; 0,47] | 0,60 [0,46; 0,73] | 1,00 [0,99; 1,00] | 0,05 [0,03; 0,08] |
| fără meteo | 2 | 0,25 [0,19; 0,31] | 0,79 [0,68; 0,90] | 0,97 [0,92; 1,00] | 0,06 [0,01; 0,10] |
| fără meteo | 3 | 0,27 [0,19; 0,35] | 0,53 [0,41; 0,66] | 0,98 [0,95; 1,00] | 0,06 [0,01; 0,10] |
| fără text | 2 | 0,30 [0,23; 0,37] | 0,49 [0,37; 0,61] | 0,91 [0,80; 1,00] | 0,06 [0,03; 0,10] |
| fără text | 3 | 0,32 [0,26; 0,37] | 0,41 [0,32; 0,50] | 0,96 [0,91; 1,00] | 0,06 [0,03; 0,10] |

Anul 2025 (n = 46), toate sursele: c = 2: silhouette 0,35, ARI ↔ tip 0,77; c = 3: silhouette 0,35, ARI ↔ tip 0,67; anomalii 0,04.

**România scoasă din fit (Q19.3):** n = 5.
Tipul regăsit de clusterul atribuit (c = 2): 1,00; vecinii (5-NN) de același tip: 0,96; anomalii: 0,20. Țările vecinilor: Italy 5, Finland 3, Germany 3, Spain 2, Ukraine 2.

| emsr_id   | category   |   year |   cluster |
|:----------|:-----------|-------:|----------:|
| EMSR293   | flood      |   2018 |         1 |
| EMSR445   | flood      |   2020 |         1 |
| EMSR710   | flood      |   2023 |         1 |
| EMSR758   | flood      |   2024 |         1 |
| EMSR802   | flood      |   2025 |         1 |

## 5. Ablație pe k (toate sursele, k-means)

| k | c | silhouette | ARI ↔ tip | ARI bootstrap [IC 95%] |
|---|---|---|---|---|
| 2 | 2 | 0,57 | 0,79 | 0,98 [0,94; 1,00] |
| 2 | 3 | 0,59 | 0,73 | 0,72 [0,56; 0,97] |
| 3 | 2 | 0,46 | 0,79 | 0,98 [0,92; 1,00] |
| 3 | 3 | 0,50 | 0,51 | 0,94 [0,68; 1,00] |
| 5 | 2 | 0,36 | 0,82 | 0,97 [0,93; 1,00] |
| 5 | 3 | 0,37 | 0,52 | 0,96 [0,88; 1,00] |
| 11 | 2 | 0,25 | 0,82 | 0,98 [0,92; 1,00] |
| 11 | 3 | 0,26 | 0,53 | 0,94 [0,65; 1,00] |
| 20 | 2 | 0,20 | 0,83 | 0,98 [0,93; 1,00] |
| 20 | 3 | 0,21 | 0,54 | 0,92 [0,59; 1,00] |
| 50 | 2 | 0,17 | 0,83 | 0,98 [0,91; 1,00] |
| 50 | 3 | 0,16 | 0,54 | 0,91 [0,57; 1,00] |

## 6. Anomalii (consens IF + LOF + reconstrucție, top 5% = 20)

| spațiu | Jaccard bootstrap [IC 95%] | Jaccard IF între seed-uri | IF∩LOF | IF∩reconstr. | LOF∩reconstr. | comune cu „toate” |
|---|---|---|---|---|---|---|
| imagine | 0,71 [0,47; 1,00] | 0,76 | 0,33 | 0,11 | 0,25 | 10 |
| meteo | 0,78 [0,56; 1,00] | 0,84 | 0,60 | 0,08 | 0,08 | 4 |
| text | 0,37 [0,18; 0,53] | 0,36 | 0,29 | 0,05 | 0,05 | 2 |
| toate | 0,63 [0,39; 0,86] | 0,78 | 0,43 | 0,11 | 0,14 | 20 |
| fără imagine | 0,82 [0,57; 1,00] | 0,70 | 0,54 | 0,25 | 0,21 | 7 |
| fără meteo | 0,62 [0,44; 0,86] | 0,73 | 0,48 | 0,14 | 0,11 | 15 |
| fără text | 0,69 [0,44; 0,86] | 0,78 | 0,38 | 0,21 | 0,18 | 12 |

Anomalii pe toate sursele care nu sunt în top 10% al niciunei surse: **3** din 20. Pe tip: inundație 12, incendiu 7, furtună 1 (în nucleu: incendiu 235, inundație 135, furtună 21).

| eveniment | tip | țară | an | scor | în top 5% pe | cele mai mari abateri (z) |
|---|---|---|---|---|---|---|
| EMSR250 | incendiu | Portugal | 2017 | 0,99 | imagine | txt_deaths +9.5; s2_newwater_km2 +5.2; s2_burnt_km2 +4.5 |
| EMSR395 | furtună | Portugal | 2019 | 0,99 | meteo, text | era5_wind10m_max_ms +7.7; txt_len_words -1.3; s2_clear_post -1.2 |
| EMSR323 | inundație | Spain | 2018 | 0,99 | meteo, text | txt_deaths +6.5; txt_has_number +2.0; era5_wind10m_max_ms +2.0 |
| EMSR367 | incendiu | Spain | 2019 | 0,97 | imagine | s2_burnt +6.3; s2_dnbr -4.3; s2_dndvi -3.3 |
| EMSR442 | inundație | Norway | 2020 | 0,96 | imagine | s1_dvv +5.4; s1_dvh +4.9; era5_t2m_max_c -1.5 |
| EMSR268 | inundație | Latvia | 2018 | 0,95 | imagine | s1_flooded +5.0; s1_dvh -4.1; s1_dvv -3.4 |
| EMSR238 | inundație | Italy | 2017 | 0,94 | — | s2_newwater +6.3; s2_dmndwi +4.8; s2_newwater_km2 +2.6 |
| EMSR294 **(doar combinat)** | inundație | Greece | 2018 | 0,94 | — | txt_deaths +9.2; txt_has_number +2.0; txt_people +1.8 |
| EMSR501 | inundație | Albania | 2021 | 0,94 | — | txt_people +3.2; txt_area_ha +2.8; era5_tp_antecedent_mm +2.4 |
| EMSR428 | incendiu | Spain | 2020 | 0,94 | imagine | s1_flooded +5.1; s1_dvv +2.9; s2_burnt_km2 -2.1 |
| EMSR389 | incendiu | Greece | 2019 | 0,93 | imagine, meteo | s2_newwater +6.4; s2_dmndwi +4.4; era5_tp_antecedent_mm -2.9 |
| EMSR694 **(doar combinat)** | inundație | Spain | 2023 | 0,91 | — | s2_dndvi +3.3; era5_tp_antecedent_mm -3.0; s2_dnbr +2.8 |
| EMSR515 | incendiu | Cyprus | 2021 | 0,91 | meteo | s2_burnt +5.3; s2_dnbr -3.2; era5_tp_antecedent_mm -2.8 |
| EMSR333 | inundație | Italy | 2018 | 0,91 | imagine | s2_dnbr +6.0; s2_dndvi +5.2; s2_newwater_km2 +3.8 |
| EMSR257 | inundație | Greece | 2017 | 0,91 | imagine | txt_deaths +8.7; s2_newwater +5.0; s2_dmndwi +2.4 |
| EMSR277 | inundație | Greece | 2018 | 0,91 | imagine | s1_flooded +5.3; s1_dvv -3.0; s1_flooded_km2 +2.7 |
| EMSR329 | inundație | Italy | 2018 | 0,91 | — | s2_dnbr +4.6; s2_dmndwi +4.0; s2_dndvi +3.7 |
| EMSR330 | inundație | Italy | 2018 | 0,91 | imagine | s2_dndvi +5.6; s2_dnbr +5.3; s2_newwater_km2 +2.6 |
| EMSR523 **(doar combinat)** | incendiu | Italy | 2021 | 0,90 | — | txt_people +4.1; txt_len_words +2.1; txt_has_number +2.0 |
| EMSR748 | incendiu | Portugal | 2024 | 0,90 | — | s1_flooded +5.4; txt_people +2.7; txt_area_ha +2.7 |
