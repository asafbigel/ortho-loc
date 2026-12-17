# Ortho-Loc: וידוא שכל הקוד והתיעוד ב-GitHub

- **ID:** 20261217T101500Z-ortho-loc-github-sync-d058e199
- **Status:** done
- **Owner:** Copilot App / d058e199
- **Started:** 2026-12-17T10:12:03Z
- **Updated:** 2026-12-17T10:09:39Z
- **Areas:** /home/asafb2/projects/research-lab/experiments/ortho_loc, /home/asafb2/projects/ortho-loc-publish
- **Local log:** [יומן](/home/asafb2/projects/research-lab/docs/ai-work/20261217T101500Z-ortho-loc-github-sync-d058e199.md)

## מטרה והיקף
בקשת המשתמש: "תבדוק ותוודא שכל הקוד וכל התיעוד של האלגוריתם מופיע בגיטהאב. כולל הכל." ריפו ציבורי קיים: https://github.com/asafbigel/ortho-loc (clone: ~/projects/ortho-loc-publish). בלי data גדול, בלי test, בלי סודות.

## יומן
- 2026-12-17T10:09:39Z: התחלה. נמצאו ~70 קבצים חסרים (ndt.py, 8 tools, SUMMARY/INDEX, מצגת, deck) ו-8 קבצים שונים; 3 שונו בשני הצדדים (תיקון מובייל ב-GitHub מול NDT מקומי) → מיזוג 3-כיווני.
- 2026-12-17T10:12:03Z: done. commit 95a0447 נדחף ל-asafbigel/ortho-loc (חשבון asafbigel; ה-GH_TOKEN הפעיל ASAFB2_aicahub חסר הרשאה). נוסף: ndt.py, boreas_traj.py (vendored, נבדק זהה), 8 tools, SUMMARY/INDEX, מצגת, ארכיטקטורה, deck/arch, docs/lab (knowledge, skill, claims, כרטיסים ויומנים). מיזוג UI אומת: node --check, שרת חי על tum (/api/localize עובד). אימות: rsync -c מקור↔clone ריק, כל הקבצים בעץ המרוחק.
- לא פורסם בכוונה: data/ (~25 GB), משקלות seg_model.pt, Boreas גולמי, test, טקסט/PDF של המאמר, runs_local/window_sweeps.log (ריצה חיה של 81d33486). site/ (דמו Pages) לא נבנה מחדש.
- הבא: אחרי סיום 81d33486 — לסנכרן שוב (מתכון ביומן).
