# Pasul 12 — interpretarea axelor și a grupurilor (CP5)

n = 391; PCA pe toate sursele, k = 11; varianță reținută 0,55.

## 1. Ce înseamnă axele

| axa | var. | stabilitate (cos, bootstrap) | cos pe an nevăzut | imagine | meteo | text | η² tip |
|---|---|---|---|---|---|---|---|
| PC1 | 0,16 | 0,99 | 1,00 | 0,28 | 0,33 | 0,39 | 0,80 |
| PC2 | 0,07 | 0,89 | 0,87 | 0,62 | 0,02 | 0,36 | 0,03 |
| PC3 | 0,06 | 0,90 | 0,86 | 0,23 | 0,03 | 0,74 | 0,00 |
| PC4 | 0,05 | 0,88 | 0,98 | 0,87 | 0,01 | 0,11 | 0,01 |
| PC5 | 0,04 | 0,80 | 0,95 | 0,69 | 0,05 | 0,26 | 0,04 |
| PC6 | 0,04 | 0,76 | 0,93 | 0,29 | 0,03 | 0,68 | 0,01 |
| PC7 | 0,03 | 0,76 | 0,91 | 0,15 | 0,46 | 0,39 | 0,05 |
| PC8 | 0,03 | 0,74 | 0,91 | 0,29 | 0,17 | 0,55 | 0,02 |
| PC9 | 0,03 | 0,79 | 0,93 | 0,05 | 0,03 | 0,92 | 0,01 |
| PC10 | 0,02 | 0,76 | 0,94 | 0,61 | 0,17 | 0,23 | 0,02 |
| PC11 | 0,02 | 0,75 | 0,94 | 0,18 | 0,10 | 0,72 | 0,01 |

**PC1** — trăsături: era5_tp_event_mm +0.35; era5_t2m_max_c -0.34; era5_tp_antecedent_mm +0.30; s2_ok -0.26; s2_clear_post -0.26.  
(+) termeni: flood, heavy, flooding, rainfall, flood extent, rivers; prototipuri: EMSR775, EMSR712, EMSR265.  
(−) termeni: forest, wildfire, helicopters, vehicles, firefighters, july; prototipuri: EMSR367, EMSR515, EMSR540.

**PC2** — trăsături: s2_newwater_km2 +0.35; s2_dnbr +0.34; s2_newwater +0.33; txt_deaths +0.32; s2_dmndwi +0.31.  
(+) termeni: people, died, sicily, meteorological, people died, led; prototipuri: EMSR324, EMSR257, EMSR250.  
(−) termeni: rapid, rapid mapping, ems rapid, copernicus, copernicus ems, ems; prototipuri: EMSR738, EMSR603, EMSR730.

**PC3** — trăsături: txt_has_number +0.48; txt_area_ha +0.47; txt_people +0.25; s2_dnbr -0.21; s2_dndvi -0.21.  
(+) termeni: hectares, ha, 000, burnt, 000 hectares, burned; prototipuri: EMSR590, EMSR367, EMSR619.  
(−) termeni: greece, assisted, vehicles, used, volunteer, used suppression; prototipuri: EMSR333, EMSR389, EMSR390.

**PC4** — trăsături: s2_burnt_km2 +0.40; s1_flooded_km2 +0.34; s2_newwater_km2 +0.33; s1_dvh -0.29; s2_burnt +0.29.  
(+) termeni: 27th, temperatures strong, high temperatures, thessaly, 120, 120 firefighters; prototipuri: EMSR253, EMSR738, EMSR692.  
(−) termeni: area, evacuated, municipality, affected, 90, 200; prototipuri: EMSR360, EMSR394, EMSR401.

**PC5** — trăsături: s1_dvv +0.48; s1_dvh +0.42; txt_len_words +0.28; s1_flooded -0.26; s2_burnt +0.26.  
(+) termeni: romania, requested provide, romagna region, assessment emergency, provide, ems rapid; prototipuri: EMSR442, EMSR642, EMSR250.  
(−) termeni: january 2018, january, forest, conditions affecting, catchment, impact; prototipuri: EMSR268, EMSR552, EMSR266.

**PC6** — trăsături: txt_len_words +0.49; txt_people +0.34; s1_flooded +0.26; txt_deaths +0.24; s2_newwater_km2 -0.22.  
(+) termeni: evacuated, copernicus, volunteer, mapping, emergency, residents; prototipuri: EMSR294, EMSR748, EMSR758.  
(−) termeni: forest, 2017, forest fires, fires, castelo, castelo branco; prototipuri: EMSR253, EMSR238, EMSR448.

**PC7** — trăsături: era5_wind10m_max_ms +0.63; txt_deaths +0.22; s2_burnt +0.22; s2_dnbr -0.21; era5_tp_antecedent_mm -0.21.  
(+) termeni: hurricane, island, submerged, storm, hit, islands; prototipuri: EMSR395, EMSR323, EMSR250.  
(−) termeni: copernicus, rapid mapping, rapid, ems, copernicus ems, mapping; prototipuri: EMSR697, EMSR578, EMSR592.

**PC8** — trăsături: txt_deaths +0.39; era5_wind10m_max_ms -0.37; s2_dmndwi -0.31; txt_area_ha -0.29; txt_len_words -0.27.  
(+) termeni: people died, intervene, loss, died, led, towns villages; prototipuri: EMSR294, EMSR250, EMSR324.  
(−) termeni: copernicus, ems, copernicus ems, provide, ha, requested provide; prototipuri: EMSR253, EMSR428, EMSR831.

**PC9** — trăsături: txt_len_words +0.35; txt_deaths -0.32; era5_wind10m_max_ms -0.14; s1_flooded +0.12; s2_clear_pre +0.10.  
(+) termeni: italy, rain, heavy rain, weather, regional, intense weather; prototipuri: EMSR468, EMSR334, EMSR332.  
(−) termeni: ems, copernicus ems, copernicus, mapping, rapid mapping, ems rapid; prototipuri: EMSR257, EMSR250, EMSR787.

**PC10** — trăsături: s2_dmndwi +0.42; era5_wind10m_max_ms -0.35; s2_burnt_km2 -0.32; s2_newwater +0.30; s1_flooded_km2 -0.29.  
(+) termeni: carried, 120 firefighters, 60, field, regional national, activities; prototipuri: EMSR253, EMSR257, EMSR389.  
(−) termeni: hurricane, thessaly, mapping requested, provide, north eastern, requested provide; prototipuri: EMSR395, EMSR388, EMSR359.

**PC11** — trăsături: txt_people +0.46; txt_deaths -0.34; s1_flooded +0.24; era5_tp_antecedent_mm -0.23; txt_area_ha -0.17.  
(+) termeni: people evacuated, la, 500 people, people, el, evacuation; prototipuri: EMSR430, EMSR671, EMSR210.  
(−) termeni: helicopters, streets, ground, vehicles, emergency copernicus, area; prototipuri: EMSR294, EMSR250, EMSR323.

## 2. Ce axe poartă magnitudinea (scoruri pe an nevăzut, ρ Spearman [IC 95%])

**toate** (n: suprafața EMS (ha) 370, EM-DAT afectați 122, aria AOI 391)

| axa | suprafața EMS (ha) | EM-DAT afectați | aria AOI |
|---|---|---|---|
| PC1 | **-0,14 [-0,22; -0,03]** | **-0,33 [-0,49; -0,15]** | **0,49 [0,40; 0,56]** |
| PC2 | 0,08 [-0,02; 0,19] | -0,10 [-0,28; 0,08] | **0,20 [0,10; 0,29]** |
| PC3 | **0,11 [0,01; 0,20]** | **-0,21 [-0,37; -0,04]** | **0,12 [0,02; 0,21]** |
| PC4 | **0,46 [0,38; 0,55]** | 0,05 [-0,12; 0,23] | **0,41 [0,33; 0,48]** |
| PC5 | **0,12 [0,03; 0,22]** | 0,06 [-0,11; 0,23] | 0,06 [-0,04; 0,17] |
| PC6 | **-0,19 [-0,30; -0,09]** | **0,29 [0,11; 0,45]** | **-0,13 [-0,22; -0,04]** |
| PC7 | **0,12 [0,01; 0,22]** | -0,07 [-0,23; 0,13] | -0,01 [-0,12; 0,10] |
| PC8 | 0,02 [-0,09; 0,11] | -0,09 [-0,25; 0,08] | 0,07 [-0,03; 0,16] |
| PC9 | -0,02 [-0,14; 0,08] | 0,05 [-0,11; 0,22] | -0,01 [-0,10; 0,11] |
| PC10 | **-0,39 [-0,47; -0,30]** | 0,02 [-0,13; 0,18] | **-0,39 [-0,47; -0,30]** |
| PC11 | 0,08 [-0,02; 0,19] | -0,15 [-0,30; 0,02] | 0,10 [-0,01; 0,20] |

**incendii** (n: suprafața EMS (ha) 230, EM-DAT afectați 63, aria AOI 235)

| axa | suprafața EMS (ha) | EM-DAT afectați | aria AOI |
|---|---|---|---|
| PC1 | **-0,29 [-0,40; -0,17]** | -0,16 [-0,40; 0,07] | -0,07 [-0,18; 0,07] |
| PC2 | 0,12 [-0,03; 0,24] | -0,15 [-0,39; 0,09] | **0,26 [0,13; 0,38]** |
| PC3 | **0,15 [0,04; 0,27]** | **-0,35 [-0,57; -0,09]** | 0,06 [-0,06; 0,16] |
| PC4 | **0,64 [0,54; 0,70]** | -0,08 [-0,33; 0,17] | **0,48 [0,37; 0,57]** |
| PC5 | **0,22 [0,10; 0,34]** | 0,08 [-0,19; 0,34] | -0,03 [-0,17; 0,10] |
| PC6 | **-0,26 [-0,37; -0,13]** | **0,32 [0,05; 0,54]** | **-0,20 [-0,31; -0,08]** |
| PC7 | 0,06 [-0,07; 0,20] | 0,08 [-0,16; 0,34] | -0,11 [-0,24; 0,02] |
| PC8 | 0,05 [-0,08; 0,18] | 0,02 [-0,21; 0,26] | 0,11 [-0,01; 0,24] |
| PC9 | -0,04 [-0,17; 0,08] | 0,21 [-0,04; 0,42] | -0,08 [-0,22; 0,05] |
| PC10 | **-0,45 [-0,55; -0,33]** | 0,23 [-0,01; 0,48] | **-0,48 [-0,58; -0,37]** |
| PC11 | 0,08 [-0,05; 0,22] | -0,17 [-0,38; 0,10] | -0,02 [-0,14; 0,12] |

**inundații** (n: suprafața EMS (ha) 129, EM-DAT afectați 56, aria AOI 135)

| axa | suprafața EMS (ha) | EM-DAT afectați | aria AOI |
|---|---|---|---|
| PC1 | **0,30 [0,13; 0,47]** | -0,12 [-0,38; 0,17] | **0,36 [0,18; 0,49]** |
| PC2 | 0,05 [-0,13; 0,21] | 0,05 [-0,20; 0,31] | 0,08 [-0,08; 0,24] |
| PC3 | 0,12 [-0,05; 0,27] | 0,02 [-0,22; 0,29] | **0,18 [0,02; 0,33]** |
| PC4 | **0,23 [0,06; 0,40]** | 0,12 [-0,15; 0,37] | **0,21 [0,03; 0,35]** |
| PC5 | -0,02 [-0,20; 0,14] | 0,16 [-0,11; 0,41] | 0,01 [-0,15; 0,17] |
| PC6 | -0,04 [-0,20; 0,12] | **0,26 [0,01; 0,52]** | -0,09 [-0,25; 0,07] |
| PC7 | **0,28 [0,13; 0,43]** | **-0,34 [-0,57; -0,10]** | 0,11 [-0,07; 0,26] |
| PC8 | -0,06 [-0,23; 0,12] | -0,14 [-0,37; 0,11] | -0,03 [-0,19; 0,15] |
| PC9 | -0,00 [-0,18; 0,17] | -0,22 [-0,49; 0,03] | 0,03 [-0,13; 0,21] |
| PC10 | **-0,39 [-0,55; -0,25]** | -0,13 [-0,37; 0,11] | **-0,48 [-0,61; -0,33]** |
| PC11 | 0,04 [-0,13; 0,21] | -0,06 [-0,32; 0,24] | 0,09 [-0,09; 0,26] |

## 3. Grupuri în interiorul unui tip (fără trăsăturile de imagine în km²)

| tip | n | c | silhouette | cel mai mic grup | ARI bootstrap [IC 95%] | η² suprafață EMS | η² EM-DAT afectați |
|---|---|---|---|---|---|---|---|
| incendiu | 235 | 2 | 0,16 | 86 | 0,71 [0,02; 1,00] | 0,00 | 0,21 |
| incendiu | 235 | 3 | 0,17 | 66 | 0,74 [0,41; 0,98] | 0,00 | 0,14 |
| incendiu | 235 | 4 | 0,17 | 41 | 0,80 [0,53; 0,97] | 0,18 | 0,14 |
| incendiu | 235 | 5 | 0,17 | 1 | 0,71 [0,46; 0,94] | 0,22 | 0,14 |
| incendiu | 235 | 6 | 0,16 | 1 | 0,59 [0,38; 0,78] | 0,25 | 0,16 |
| inundație | 135 | 2 | 0,23 | 32 | 0,40 [-0,00; 0,95] | 0,00 | 0,03 |
| inundație | 135 | 3 | 0,17 | 6 | 0,38 [0,11; 0,79] | 0,02 | 0,00 |
| inundație | 135 | 4 | 0,14 | 6 | 0,42 [0,14; 0,75] | 0,04 | 0,03 |
| inundație | 135 | 5 | 0,16 | 7 | 0,43 [0,21; 0,65] | 0,03 | 0,09 |
| inundație | 135 | 6 | 0,15 | 6 | 0,44 [0,28; 0,73] | 0,06 | 0,10 |

## 4. Fișele celor 20 de anomalii (pasul 11)

| eveniment   | nume                                     | tip       | țară     |   an | sursa abaterii       | abateri (z)                                                      | posibil artefact   | doar din combinare   |
|:------------|:-----------------------------------------|:----------|:---------|-----:|:---------------------|:-----------------------------------------------------------------|:-------------------|:---------------------|
| EMSR395     | Tropical Cyclone in Flores Island- Portu | furtună   | Portugal | 2019 | meteo, text, imagine | era5_wind10m_max_ms +7.7; txt_len_words -1.3; s2_clear_post -1.2 |                    |                      |
| EMSR250     | Forest fire Portugal                     | incendiu  | Portugal | 2017 | text, imagine        | txt_deaths +9.5; s2_newwater_km2 +5.2; s2_burnt_km2 +4.5         | da                 |                      |
| EMSR323     | Flood in Balearic Island- Spain          | inundație | Spain    | 2018 | text, meteo          | txt_deaths +6.5; txt_has_number +2.0; era5_wind10m_max_ms +2.0   |                    |                      |
| EMSR367     | Wildfire in Community of Madrid- Spain   | incendiu  | Spain    | 2019 | imagine              | s2_burnt +6.3; s2_dnbr -4.3; s2_dndvi -3.3                       |                    |                      |
| EMSR442     | Flood in Northern Norway                 | inundație | Norway   | 2020 | imagine, meteo       | s1_dvv +5.4; s1_dvh +4.9; era5_t2m_max_c -1.5                    |                    |                      |
| EMSR268     | Flood in Central and Eastern Latvia      | inundație | Latvia   | 2018 | imagine              | s1_flooded +5.0; s1_dvh -4.1; s1_dvv -3.4                        |                    |                      |
| EMSR238     | Flood in Tuscany- Italy                  | inundație | Italy    | 2017 | imagine              | s2_newwater +6.3; s2_dmndwi +4.8; s2_newwater_km2 +2.6           |                    |                      |
| EMSR294     | Floods west of Athens- Greece            | inundație | Greece   | 2018 | text                 | txt_deaths +9.2; txt_has_number +2.0; txt_people +1.8            |                    | da                   |
| EMSR501     | Flood in Albania                         | inundație | Albania  | 2021 | text, meteo          | txt_people +3.2; txt_area_ha +2.8; era5_tp_antecedent_mm +2.4    |                    |                      |
| EMSR428     | Forest Fire in Canary Islands- Spain     | incendiu  | Spain    | 2020 | imagine              | s1_flooded +5.1; s1_dvv +2.9; s2_burnt_km2 -2.1                  | da                 |                      |
| EMSR389     | Forest fire in Loutraki area- Greece     | incendiu  | Greece   | 2019 | imagine, meteo       | s2_newwater +6.4; s2_dmndwi +4.4; era5_tp_antecedent_mm -2.9     | da                 |                      |
| EMSR694     | Flood in Spain                           | inundație | Spain    | 2023 | imagine, meteo       | s2_dndvi +3.3; era5_tp_antecedent_mm -3.0; s2_dnbr +2.8          |                    | da                   |
| EMSR515     | Fire in Cyprus                           | incendiu  | Cyprus   | 2021 | imagine, meteo       | s2_burnt +5.3; s2_dnbr -3.2; era5_tp_antecedent_mm -2.8          |                    |                      |
| EMSR333     | Flood in Sicily- Italy                   | inundație | Italy    | 2018 | imagine              | s2_dnbr +6.0; s2_dndvi +5.2; s2_newwater_km2 +3.8                | da                 |                      |
| EMSR257     | Flood in Attika- Greece                  | inundație | Greece   | 2017 | text, imagine        | txt_deaths +8.7; s2_newwater +5.0; s2_dmndwi +2.4                |                    |                      |
| EMSR277     | Flood in Thrace- Greece                  | inundație | Greece   | 2018 | imagine              | s1_flooded +5.3; s1_dvv -3.0; s1_flooded_km2 +2.7                |                    |                      |
| EMSR329     | Flood in southern Sardinia- Italy        | inundație | Italy    | 2018 | imagine              | s2_dnbr +4.6; s2_dmndwi +4.0; s2_dndvi +3.7                      | da                 |                      |
| EMSR330     | Flood in Sicily- Italy                   | inundație | Italy    | 2018 | imagine              | s2_dndvi +5.6; s2_dnbr +5.3; s2_newwater_km2 +2.6                | da                 |                      |
| EMSR523     | Fire in Sardegna region- Italy           | incendiu  | Italy    | 2021 | text                 | txt_people +4.1; txt_len_words +2.1; txt_has_number +2.0         |                    | da                   |
| EMSR748     | Wildfire in Central Madeira, Portugal    | incendiu  | Portugal | 2024 | imagine, text        | s1_flooded +5.4; txt_people +2.7; txt_area_ha +2.7               | da                 |                      |
