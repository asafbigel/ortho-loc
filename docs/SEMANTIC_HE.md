# Ortho-Loc סמנטי רב-ערוצי עם מודלים מאומנים מראש (ענף `feat/semantic-multichannel`)

תאריך: 2026-12-17 · worktree: `~/projects/ortho-loc-semantic` · ללא אימון על טורונטו/מינכן · Toronto: val בלבד (אין קריאת test) · מינכן: zero-shot, XYZ בלבד.

## 1. מה נבנה
- **צד התצ"א (offline):** OpenEarthMap SegFormer (מאומן מראש, 44 מדינות) → הסתברויות מבנה/עץ/כביש/מדרכה/צמחייה נמוכה/קרקע (`tools/infer_aerial_pretrained.py`, `tools/build_semantic_layers.py`).
  שכבות log-likelihood: גג מורחב (max-filter 7 תאים = 1.75 m) כדי לכסות את הקירות שהסריקה רואה; עץ עם הרחבה קטנה (3) לצמרת מול גזע.
- **צד ה-LiDAR (online):** `ortholoc/lidar_models.py` – LOSC-KITTI, WaffleIron (KITTI/nuScenes) ו-PTv3-nuScenes (נטען, לא הוערך). מצב `zero` = intensity קבוע (XYZ בלבד). רכבים/אנשים/דינמיים מוסרים לפני ה-BEV.
- **BEV סמנטי:** `ortholoc/semantic.py` – ערוצים `sem3` = פנוי|מבנה|עץ, `sem5` = כביש|מדרכה|צמחייה נמוכה|מבנה|עץ. מבנה = נקודות גבוהות (קירות) עם הסתברות; עץ = צמרת (גובה ≥2.5 m) בנפרד מגזע; משקל לפי ביטחון הסיווג (softmax) – ניתן לכיבוי (`noconf`).
- **FFT רב-ערוצי משוקלל:** אותו `match.localize` עם משקל לכל ערוץ (coarse/fine), ללא שינוי במימוש הקיים.
- **ממשק:** וריאנטים חדשים בבורר: `oem`, `oemsem3`, `oemsem5`, `oemsem53` (היברידי coarse sem5 → fine sem3), `segsem3`, `als`, `alssem3`; בחירת מודל LiDAR, intensity (auto/native/zero) ומקור (cache/online). זמן הסגמנטציה מדווח בכל localize/batch.

## 2. פרוטוקול
- אותם פריימים ואותן השערות (prior: R=30 m, yaw ±15°, seed=1) לכל הקונפיגורציות בכל עיר. Toronto val n=500, מינכן n=400.
- הצלחה: <1 m ו-<5°. Gross: >5 m. זמנים: median לפריים. GPU: שיא (MB).
- זמן seg נמדד ב-cache נפרד (`tools/cache_lidar_seg.py`, `timing.json`) על אותו GPU.
- המשקלים **לא כווננו** (ברירת מחדל). ההיברידי `sem5c3f` נבחר **אחרי** צפייה בתוצאות val (post-hoc).

## 3. תוצאות עיקריות (מקור LiDAR: LOSC-KITTI, XYZ בלבד)

| # | קונפיגורציה | Toronto <1m | Toronto gross | מינכן <1m | מינכן gross | זמן seg |
|---|---|---|---|---|---|---|
| 1 | הקיים (UNet + סריקה גאומטרית) | 43.4% | 22.4% | 2.5% | 82.2% | – |
| 2 | החלפת מודל התצ"א בלבד (OEM) | 55.0% | 16.6% | 8.2% | 49.2% | – |
| 3 | LiDAR seg בלבד (UNet קיים + sem3) | 43.0% | 16.4% | 4.8% | 63.5% | 2.5 / 1.8 s |
| 4 | שני הצדדים (OEM + sem3) | 64.6% | 5.8% | **18.2%** | 29.2% | 2.5 / 1.8 s |
| 4h | שני הצדדים, היברידי sem5→sem3 (post-hoc) | **67.0%** | **0.8%** | 18.0% | **25.5%** | 2.5 / 1.8 s |
| 5a | Oracle ALS, סריקה גאומטרית | 92.2% | 7.6% | 53.0% | 32.5% | – |
| 5b | Oracle ALS + LiDAR seg | 92.6% | 4.6% | **69.5%** | 16.8% | 2.5 / 1.8 s |

```mermaid
flowchart LR
  A[1 קיים] -->|+OEM| B[2]
  B -->|+LiDAR seg| C[4]
  C -->|coarse sem5| D[4h]
```

## 4. ממצאים
1. **ההחלפה לבד (OEM) היא השיפור הגדול ביותר במודל יחיד:** Toronto 43→55%, מינכן 2.5→8.2% (gross 82→49%).
2. **סמנטיקה בשני הצדדים משלימה:** Toronto 65%, gross 5.8%; מינכן פי ~7 מהקיים (18%), gross 29%.
3. **LiDAR seg בלבד מול UNet קיים כמעט לא עוזר** (Toronto 43%) – ה-UNet הקיים לא מספק עץ/מבנה ברמה שמתאימה לערוצים הסמנטיים.
4. **sem5 מוריד gross אבל פוגע בדיוק העדין** (Toronto gross 0.8% אך <1m 26%) → ההיברידי coarse sem5 / fine sem3 נותן את שניהם: 67.0% / 0.8% gross / <2m 93.2% (post-hoc, דורש אימות על train/פריימים חדשים).
5. **XYZ-בלבד עדיף על intensity ב-LOSC על Boreas** (64.6% מול 37.8%): התפלגות ה-intensity של Boreas שונה מ-KITTI; במצב native משקל הביטחון אף מזיק (noconf 52.4%). כלומר, תמיכה ב-XYZ בלבד היא לא רק אילוץ של מינכן – היא ברירת המחדל הנכונה.
6. **השוואת מודלי LiDAR:** LOSC הטוב ביותר; WaffleIron-nuScenes קרוב בטורונטו (61%, gross 7.6%) ופי ~3 מהיר (0.86 s); WaffleIron-KITTI שבור על Boreas ומינכן (רוב הנקודות מסווגות דינמי).
7. **Oracle:** עם ALS טורונטו מגיעה ל-92–94% – צוואר הבקבוק הוא סגמנטציית התצ"א. במינכן גם עם oracle רק 53%, ו-LiDAR seg מעלה ל-69.5% → חלק מהשגיאה במינכן הוא צד הסריקה (סריקת MLS צפופה, בלי intensity).
8. **היסט עקבי במינכן:** מפות OEM מוטות ≈(+1.2, −0.56) m מזרח/צפון לאורך כל המסלול (ALS: ≈(+0.45, −0.15) m). אבחון בלבד (מחושב מ-GT): הסרתו הייתה מביאה ל-~42% <1m. החשד: datum של האורתופוטו או נטיית גגות – לא הוכרע.
9. **אי-ודאות:** משקל ביטחון הסיווג כמעט לא משנה ב-XYZ (±1 נק'), ומזיק ב-native intensity.

## 5. זמנים וזיכרון
- seg LiDAR (median): LOSC 2.5–2.7 s (Toronto, ~150k נק') / 1.8 s (מינכן); WaffleIron-nuScenes 0.86 / 0.49 s; WaffleIron-KITTI 0.46 / 0.30 s.
- GPU שיא seg: LOSC ≈2.0–2.3 GB, WI-nuScenes ≈1.0 GB, WI-KITTI ≈0.6–0.7 GB. match: 372 MB (sem5 coarse: 614 MB).
- BEV סמנטי 0.025–0.03 s (היברידי 0.05 s); FFT match 0.05–0.09 s; הקיים 0.10–0.14 s.
- כלומר, בשיטה הסמנטית זמן הריצה נשלט כמעט לגמרי ע"י ה-LiDAR segmenter.

## 6. מגבלות ומה לא נעשה
- **SAL** לא שוחרר (אין קוד/משקולות). **PTv3** – משקולות nuScenes בלבד (אין SemanticKITTI ציבורי), נטען ולא הוערך. **SAM 3 / CHMv2** – gated ב-HF, ממתינים ל-HF_TOKEN. KAO-TerraMind הורד ולא הוערך.
- המשקלים לא כווננו; ההיברידי נבחר post-hoc על val; אין מבחן מובהקות; n=500/400.
- שגיאת ה-GT במינכן היא INS grade-C.

## 7. קבצים
- קוד: `ortholoc/{semantic,lidar_models,aerial_models}.py`, `tools/{build_semantic_layers,cache_lidar_seg,eval_semantic,sem_tables,infer_aerial_pretrained}.py`, `ui/server.py`, `ui/static/{explorer.js,index.html}`.
- תוצאות (sha256): `runs_local/sem_tum_n400.json` (7a1cb658…), `sem_tum_n400_hybrid.json` (42b30009…), `sem_tor_val_n500_losc.json` (f227f59b…), `sem_tor_val_n500_all.json` (4248e738…).
- הפקה מחדש: `.venv-sem/bin/python tools/eval_semantic.py --area {toronto_full|tum} --n {500|400} --name …`; טבלאות: `tools/sem_tables.py`.
- ממשק עם segmentation online: להריץ את `ui/server.py` מ-`.venv-sem` (ב-`.venv` הרגיל רק פריימים מ-cache).

## נספח: כל הקונפיגורציות

#### Munich (TUM) n=400, zero-shot, XYZ-only

| config | ok<1m/5° | ok<2m | gross>5m | median err | top5 | t_seg | t_match | GPU seg MB | GPU match MB |
|---|---|---|---|---|---|---|---|---|---|
| 1_geo_seg | 2.5% | 6.5% | 82.2% | 13.82 m | 7.5% | 0.00 s | 0.12 s | 0 | 372 |
| 2_geo_oem | 8.2% | 34.8% | 49.2% | 4.91 m | 33.8% | 0.00 s | 0.12 s | 0 | 372 |
| 5a_geo_als | 53.0% | 60.5% | 32.5% | 0.87 m | 70.8% | 0.00 s | 0.12 s | 0 | 372 |
| 3_sem3_seg[losc_kitti__zero] | 4.8% | 17.0% | 63.5% | 9.54 m | 15.5% | 1.77 s | 0.11 s | 2030 | 372 |
| 4_sem3_oem[losc_kitti__zero] | 18.2% | 54.0% | 29.2% | 1.87 m | 56.0% | 1.77 s | 0.11 s | 2030 | 372 |
| 4_sem5_oem[losc_kitti__zero] | 9.2% | 38.5% | 27.8% | 2.65 m | 49.2% | 1.77 s | 0.12 s | 2030 | 614 |
| 5b_sem3_als[losc_kitti__zero] | 69.5% | 79.5% | 16.8% | 0.73 m | 83.2% | 1.77 s | 0.11 s | 2030 | 372 |
| 4_sem3_oem[losc_kitti__zero,noconf] | 18.8% | 54.8% | 28.0% | 1.86 m | 53.2% | 1.77 s | 0.11 s | 2030 | 372 |
| 5b_sem3_als[losc_kitti__zero,noconf] | 68.8% | 80.2% | 15.5% | 0.71 m | 84.0% | 1.77 s | 0.11 s | 2030 | 372 |
| 3_sem3_seg[wi_kitti__zero] | 0.5% | 2.2% | 81.2% | 13.98 m | 2.2% | 0.30 s | 0.11 s | 621 | 372 |
| 4_sem3_oem[wi_kitti__zero] | 7.0% | 22.8% | 50.2% | 5.58 m | 31.0% | 0.30 s | 0.11 s | 621 | 372 |
| 4_sem5_oem[wi_kitti__zero] | 6.5% | 16.0% | 49.2% | 4.86 m | 23.5% | 0.30 s | 0.12 s | 621 | 614 |
| 5b_sem3_als[wi_kitti__zero] | 38.2% | 49.5% | 37.2% | 2.05 m | 59.2% | 0.30 s | 0.11 s | 621 | 372 |
| 3_sem3_seg[wi_nusc__zero] | 2.8% | 6.2% | 74.8% | 11.70 m | 5.8% | 0.49 s | 0.11 s | 956 | 372 |
| 4_sem3_oem[wi_nusc__zero] | 7.8% | 27.0% | 49.5% | 4.86 m | 33.0% | 0.49 s | 0.11 s | 956 | 372 |
| 4_sem5_oem[wi_nusc__zero] | 5.5% | 18.5% | 60.2% | 11.38 m | 33.0% | 0.49 s | 0.12 s | 956 | 614 |
| 5b_sem3_als[wi_nusc__zero] | 40.0% | 51.2% | 41.2% | 1.71 m | 55.5% | 0.49 s | 0.11 s | 956 | 372 |
| 4_sem5c3f_oem[losc_kitti__zero] | 18.0% | 53.8% | 25.5% | 1.91 m | 49.2% | 1.77 s | 0.11 s | 2030 | 372 |
| 4_sem5c3f_oem[wi_kitti__zero] | 7.5% | 22.2% | 48.5% | 4.36 m | 23.5% | 0.30 s | 0.11 s | 621 | 372 |
| 4_sem5c3f_oem[wi_nusc__zero] | 8.0% | 28.5% | 53.5% | 5.96 m | 33.0% | 0.49 s | 0.11 s | 956 | 372 |

#### Toronto val n=500

| config | ok<1m/5° | ok<2m | gross>5m | median err | top5 | t_seg | t_match | GPU seg MB | GPU match MB |
|---|---|---|---|---|---|---|---|---|---|
| 1_geo_seg | 43.4% | 73.6% | 22.4% | 1.11 m | 75.8% | 0.00 s | 0.14 s | 0 | 372 |
| 2_geo_oem | 55.0% | 73.4% | 16.6% | 0.90 m | 72.6% | 0.00 s | 0.10 s | 0 | 372 |
| 5a_geo_als | 92.2% | 92.2% | 7.6% | 0.39 m | 95.6% | 0.00 s | 0.09 s | 0 | 372 |
| 3_sem3_seg[losc_kitti__native] | 39.8% | 85.2% | 9.6% | 1.15 m | 88.2% | 2.66 s | 0.08 s | 2264 | 372 |
| 4_sem3_oem[losc_kitti__native] | 37.8% | 53.2% | 14.4% | 1.81 m | 75.4% | 2.66 s | 0.08 s | 2264 | 372 |
| 4_sem5_oem[losc_kitti__native] | 19.2% | 49.2% | 4.6% | 2.09 m | 52.0% | 2.66 s | 0.08 s | 2264 | 614 |
| 5b_sem3_als[losc_kitti__native] | 83.8% | 86.8% | 11.6% | 0.55 m | 96.4% | 2.66 s | 0.07 s | 2264 | 372 |
| 4_sem3_oem[losc_kitti__native,noconf] | 52.4% | 69.4% | 12.2% | 0.88 m | 82.8% | 2.66 s | 0.09 s | 2264 | 372 |
| 5b_sem3_als[losc_kitti__native,noconf] | 85.6% | 88.4% | 10.4% | 0.55 m | 96.6% | 2.66 s | 0.09 s | 2264 | 372 |
| 3_sem3_seg[losc_kitti__zero] | 43.0% | 78.0% | 16.4% | 1.15 m | 78.0% | 2.51 s | 0.07 s | 2264 | 372 |
| 4_sem3_oem[losc_kitti__zero] | 64.6% | 88.6% | 5.8% | 0.67 m | 87.2% | 2.51 s | 0.07 s | 2264 | 372 |
| 4_sem5_oem[losc_kitti__zero] | 26.0% | 74.6% | 0.8% | 1.37 m | 91.4% | 2.51 s | 0.07 s | 2264 | 614 |
| 5b_sem3_als[losc_kitti__zero] | 92.6% | 95.0% | 4.6% | 0.55 m | 98.4% | 2.51 s | 0.06 s | 2264 | 372 |
| 4_sem3_oem[losc_kitti__zero,noconf] | 65.0% | 89.6% | 5.0% | 0.69 m | 89.2% | 2.51 s | 0.09 s | 2264 | 372 |
| 5b_sem3_als[losc_kitti__zero,noconf] | 93.6% | 95.8% | 4.0% | 0.55 m | 98.8% | 2.51 s | 0.08 s | 2264 | 372 |
| 4_sem5c3f_oem[losc_kitti__native] | 33.2% | 60.0% | 20.6% | 1.72 m | 52.0% | 2.66 s | 0.07 s | 2264 | 372 |
| 4_sem5c3f_oem[losc_kitti__zero] | 67.0% | 93.2% | 0.8% | 0.67 m | 91.4% | 2.51 s | 0.07 s | 2264 | 372 |
| 3_sem3_seg[wi_kitti__native] | 5.6% | 11.0% | 74.6% | 8.99 m | 19.8% | 0.46 s | 0.07 s | 687 | 372 |
| 4_sem3_oem[wi_kitti__native] | 3.2% | 14.0% | 67.2% | 8.82 m | 18.4% | 0.46 s | 0.07 s | 687 | 372 |
| 4_sem5_oem[wi_kitti__native] | 8.0% | 35.0% | 42.2% | 3.52 m | 41.0% | 0.46 s | 0.07 s | 687 | 614 |
| 5b_sem3_als[wi_kitti__native] | 14.6% | 23.6% | 63.2% | 7.95 m | 30.0% | 0.46 s | 0.07 s | 687 | 372 |
| 4_sem5c3f_oem[wi_kitti__native] | 6.2% | 21.4% | 36.0% | 4.39 m | 41.0% | 0.46 s | 0.07 s | 687 | 372 |
| 3_sem3_seg[wi_kitti__zero] | 13.2% | 25.8% | 57.4% | 5.89 m | 33.2% | 0.46 s | 0.07 s | 687 | 372 |
| 4_sem3_oem[wi_kitti__zero] | 13.4% | 27.0% | 47.8% | 4.58 m | 33.8% | 0.46 s | 0.07 s | 687 | 372 |
| 4_sem5_oem[wi_kitti__zero] | 11.6% | 42.6% | 13.6% | 2.54 m | 46.8% | 0.46 s | 0.08 s | 687 | 614 |
| 5b_sem3_als[wi_kitti__zero] | 33.8% | 43.6% | 44.2% | 3.72 m | 50.0% | 0.46 s | 0.06 s | 687 | 372 |
| 4_sem5c3f_oem[wi_kitti__zero] | 16.8% | 34.6% | 24.0% | 2.99 m | 46.8% | 0.46 s | 0.07 s | 687 | 372 |
| 3_sem3_seg[wi_nusc__native] | 45.0% | 75.2% | 15.6% | 1.13 m | 66.6% | 0.86 s | 0.06 s | 1060 | 372 |
| 4_sem3_oem[wi_nusc__native] | 61.0% | 84.6% | 7.6% | 0.75 m | 85.2% | 0.86 s | 0.05 s | 1060 | 372 |
| 4_sem5_oem[wi_nusc__native] | 9.6% | 90.6% | 2.6% | 1.51 m | 89.0% | 0.86 s | 0.07 s | 1060 | 614 |
| 5b_sem3_als[wi_nusc__native] | 63.2% | 88.2% | 10.0% | 0.65 m | 92.8% | 0.86 s | 0.06 s | 1060 | 372 |
| 4_sem5c3f_oem[wi_nusc__native] | 62.2% | 89.0% | 2.8% | 0.73 m | 89.0% | 0.86 s | 0.07 s | 1060 | 372 |
| 3_sem3_seg[wi_nusc__zero] | 39.4% | 80.8% | 11.0% | 1.15 m | 69.6% | 0.86 s | 0.06 s | 1060 | 372 |
| 4_sem3_oem[wi_nusc__zero] | 60.0% | 83.6% | 6.2% | 0.76 m | 85.2% | 0.86 s | 0.05 s | 1060 | 372 |
| 4_sem5_oem[wi_nusc__zero] | 17.4% | 35.0% | 21.2% | 3.23 m | 40.2% | 0.86 s | 0.08 s | 1060 | 614 |
| 5b_sem3_als[wi_nusc__zero] | 94.2% | 95.6% | 3.4% | 0.56 m | 97.8% | 0.86 s | 0.06 s | 1060 | 372 |
| 4_sem5c3f_oem[wi_nusc__zero] | 39.0% | 68.6% | 13.4% | 1.32 m | 40.2% | 0.86 s | 0.08 s | 1060 | 372 |
