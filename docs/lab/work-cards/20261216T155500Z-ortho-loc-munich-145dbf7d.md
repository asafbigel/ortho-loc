# Ortho-Loc: אזור נוסף (מינכן/TUM) לבדיקת הכללה בלי אימון

- **ID:** 20261216T155500Z-ortho-loc-munich-145dbf7d
- **Status:** done
- **Owner:** Copilot App / 145dbf7d (ילד של 1558718f)
- **Started:** 2026-12-16T15:55:00Z
- **Updated:** 2026-12-16T15:55:00Z
- **Areas:** /home/asafb2/projects/research-lab/experiments/ortho_loc
- **Local log:** [יומן](/home/asafb2/projects/research-lab/docs/ai-work/20261216T155500Z-ortho-loc-munich-145dbf7d.md)

## מטרה והיקף
בקשת המשתמש: לאפשר בממשק לבחור מקומות אחרים, למשל TUM, בלי לאמן מודל חדש, כדי להבין הכללה. ההרצה היא zero-shot: מודל ה-UNet של טורונטו משמש להסקה בלבד. לא נכתבים נתוני מקור.

## תוכנית
1. DOP20 של בוואריה (WMS פתוח, CC BY 4.0) מעל מסלול TUM-MLS-2016. ההורדה כלולה בתוכנית המקורית, "Munich second".
2. מיפוי ל-ENU המקומי של TUM (T_ECEF_MLS).
3. הסקת seg, ממנה שכבות ואריחי ממשק.
4. loader לסריקות TUM: נקודות שעברו georeferencing, ממורכזות ומסובבות לפי כיוון הנסיעה.
5. בחירת אזור בשרת ובלקוח.
6. אצווה, מספרים ותיעוד.

## jobs פעילים
אין.
- 2026-12-16T16:04Z: done. אזור מינכן zero-shot בממשק (?area=tum); results/zeroshot_tum_vs_toronto_n400_seed1.json; README עודכן; עותק offline.
