"""Self-contained Hebrew architecture document for the ortho segmentation UNet.
Inputs: results/arch/arch_stats.json (+figs from make_arch_figs.py), results/deck/*.png, seg_report, model_provenance.
Output: results/architecture_seg_unet.html"""
import base64, json, re
from pathlib import Path

E = Path(__file__).resolve().parents[1]; R = E / "results"
st = json.loads((R / "arch/arch_stats.json").read_text())
tr = json.loads((R / "deck/tr_stats.json").read_text())
prov = json.loads((R / "model_provenance.json").read_text())

def img(rel, cap):
    b = base64.b64encode((R / rel).read_bytes()).decode()
    mime = "jpeg" if rel.endswith(".jpg") else "png"
    return f'<figure><img src="data:image/{mime};base64,{b}"><figcaption>{cap}</figcaption></figure>'

# ---------- SVG U-Net diagram (real shapes for a 1024x1024 tile) ----------
def svg():
    W, H = 980, 560
    nodes = {  # name: (x, level, label, sub)
        "in": (40, 0, "קלט RGB", "3 × 1024² · 0.25 m"), "e0": (40, 1, "e0 · conv1 7×7/2", "64 × 512² · 0.5 m"),
        "e1": (40, 2, "e1 · layer1 ×3", "64 × 256² · 1 m"), "e2": (40, 3, "e2 · layer2 ×4", "128 × 128² · 2 m"),
        "e3": (40, 4, "e3 · layer3 ×6", "256 × 64² · 4 m"), "e4": (380, 5, "e4 · layer4 ×3", "512 × 32² · 8 m"),
        "d3": (720, 4, "d3 · up+concat 768→256", "256 × 64² · 4 m"), "d2": (720, 3, "d2 · 384→128", "128 × 128² · 2 m"),
        "d1": (720, 2, "d1 · 192→64", "64 × 256² · 1 m"), "d0": (720, 1, "d0 · 128→32", "32 × 512² · 0.5 m"),
        "hd": (720, 0, "head · 35→4 conv3×3", "4 logits × 1024² · 0.25 m")}
    bw, bh = 220, 52
    pos = {k: (x, 20 + lv * 88) for k, (x, lv, _, _) in nodes.items()}
    col = {"in": "#e8eef7", "hd": "#fde7c8"}
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="direction:ltr;font-family:inherit">',
         '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker>'
         '<marker id="b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#c0392b"/></marker></defs>']
    def arrow(a, b, skip=False, lab=""):
        (x1, y1), (x2, y2) = pos[a], pos[b]
        if skip:
            p1, p2 = (x1 + bw, y1 + bh / 2), (x2, y2 + bh / 2)
            s.append(f'<line x1="{p1[0]}" y1="{p1[1]}" x2="{p2[0] - 2}" y2="{p2[1]}" stroke="#c0392b" stroke-width="2" stroke-dasharray="6 4" marker-end="url(#b)"/>')
            s.append(f'<text x="{(p1[0] + p2[0]) / 2}" y="{p1[1] - 6}" text-anchor="middle" font-size="12" fill="#c0392b">{lab}</text>')
        else:
            if a == "e3": p1, p2 = (x1 + bw / 2, y1 + bh), (x2, y2 + bh / 2)
            elif a == "e4": p1, p2 = (x1 + bw, y1 + bh / 2), (x2 + bw / 2, y2 + bh)
            elif x1 == x2 and y2 > y1: p1, p2 = (x1 + bw / 2, y1 + bh), (x2 + bw / 2, y2)
            else: p1, p2 = (x1 + bw / 2, y1), (x2 + bw / 2, y2 + bh)
            s.append(f'<line x1="{p1[0]}" y1="{p1[1]}" x2="{p2[0]}" y2="{p2[1]}" stroke="#555" stroke-width="2" marker-end="url(#a)"/>')
    for a, b in [("in", "e0"), ("e0", "e1"), ("e1", "e2"), ("e2", "e3"), ("e3", "e4"), ("e4", "d3"), ("d3", "d2"), ("d2", "d1"), ("d1", "d0"), ("d0", "hd")]:
        arrow(a, b)
    for a, b, l in [("in", "hd", "RGB גולמי (3 ערוצים) — חדות קצוות"), ("e0", "d0", "skip 64 ערוצים"), ("e1", "d1", "skip 64"), ("e2", "d2", "skip 128"), ("e3", "d3", "skip 256")]:
        arrow(a, b, True, l)
    for k, (x, lv, t, sub) in nodes.items():
        y = pos[k][1]; c = col.get(k, "#dff0e3" if k[0] == "e" else "#e9e1f5")
        s.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{c}" stroke="#666"/>')
        s.append(f'<text x="{x + bw / 2}" y="{y + 21}" text-anchor="middle" font-size="14" font-weight="600">{t}</text>')
        s.append(f'<text x="{x + bw / 2}" y="{y + 40}" text-anchor="middle" font-size="12" fill="#333">{sub}</text>')
    s.append('<text x="150" y="545" text-anchor="middle" font-size="13" fill="#1e7a3a">Encoder = ResNet34 (ImageNet, fine-tuned)</text>')
    s.append('<text x="830" y="545" text-anchor="middle" font-size="13" fill="#6a3fa0">Decoder: ארבעה בלוקי up, אתחול אקראי</text>')
    s.append('</svg>')
    s[:] = [re.sub(r'<text ([^>]*)>([^<]*[\u0590-\u05FF][^<]*)</text>', r'<text direction="rtl" unicode-bidi="embed" \1>\2</text>', t) for t in s]
    return "".join(s)

def fmt(n): return f"{n:,}"
rows = "".join(
    f"<tr><td><code>{r['name']}</code></td><td>{r['desc']}</td><td dir=ltr>{'×'.join(map(str, r['in_shape'][1:]))}</td>"
    f"<td dir=ltr>{'×'.join(map(str, r['out_shape'][1:]))}</td><td>{r['m_per_px']:g}</td><td>{fmt(r['params'])}</td>"
    f"<td>{r['params'] / st['total_params'] * 100:.1f}%</td><td>{r['gmacs']:.2f}</td></tr>" for r in st["table_1024"])
rfa, rfe = st["receptive_field_analytic_px"], st["receptive_field"]
rfrows = "".join(f"<tr><td><code>{k}</code></td><td>{'לפחות ' if k == 'out' else ''}{rfa.get(k, rfa['e4'])} פיקסלים ({rfa.get(k, rfa['e4']) * 0.25:g} מ')</td>"
                 f"<td>{rfe[k]['eff50_side_m']} מ'</td><td>{rfe[k]['eff90_side_m']} מ'</td></tr>" for k in ["e0", "e1", "e2", "e3", "e4", "out"])
ec = prov["encoder_change"]
ecrows = "".join(f"<tr><td><code>{k}</code></td><td>{v['n_tensors']}</td><td>{v['mean_rel_l2'] * 100:.0f}%</td></tr>" for k, v in ec.items())
cls = ["קרקע", "נמוך 0.4–2.5 מ'", "בניין", "גבוה (עץ)"]
def conf(c): return "".join(f"<tr><th>{cls[i]}</th>" + "".join(f"<td style='background:rgba(46,125,50,{v:.2f})'>{v * 100:.0f}%</td>" for v in row) + "</tr>" for i, row in enumerate(c))
iou = "".join(f"<tr><td>{cls[i]}</td><td>{tr['train']['frac'][k] * 100:.1f}%</td><td>{tr['train']['iou'][i]:.2f}</td><td>{tr['val']['frac'][k] * 100:.1f}%</td><td>{tr['val']['iou'][i]:.2f}</td></tr>"
              for i, k in enumerate(tr["train"]["frac"]))
cw = tr["class_weights"]
ta = st["toronto_train_area"]; tm = st["timing"]


tpl = (Path(__file__).parent / "arch_doc_template.html").read_text(encoding="utf-8")
sub = dict(SVG=svg(), ROWS=rows, RFROWS=rfrows, ENC_CHANGE=ecrows, IOU=iou, CONF=conf(tr["val"]["confusion_rownorm"]),
           P_TOTAL=f"{st['total_params'] / 1e6:.2f}M", P_TOTAL_FULL=fmt(st["total_params"]), P_ENC=f"{st['encoder_params'] / 1e6:.2f}M",
           ENC_PCT=f"{st['encoder_params'] / st['total_params'] * 100:.0f}", P_DEC=f"{st['decoder_head_params'] / 1e6:.2f}M",
           GMAC1024=f"{st['gmacs_1024']:.1f}", GMAC512=f"{st['gmacs_512']:.1f}", T512=tm["cpu8_fp32_512_s"], T1024=tm["cpu8_fp32_1024_s"],
           ORTHO_HW="×".join(map(str, ta["ortho_px_0p25"])), KM2=ta["km2"], NTILES=ta["tiles_1024"], TCPU_AREA=f"{ta['tiles_1024'] * tm['cpu8_fp32_1024_s']:.0f}",
           ACC_TR=f"{tr['train']['acc']:.2f}", ACC_VA=f"{tr['val']['acc']:.2f}",
           **{f"CW{i}": f"{v:.2f}" for i, v in enumerate(cw.values())})
for k, v in sub.items(): tpl = tpl.replace("{{" + k + "}}", str(v))
tpl = re.sub(r"\{\{IMG:([^|]+)\|(.*?)\}\}", lambda m: img(m.group(1), m.group(2)), tpl, flags=re.S)
left = re.findall(r"\{\{[^}]+\}\}", tpl); assert not left, left
out = R / "architecture_seg_unet.html"; out.write_text(tpl, encoding="utf-8"); print(out, len(tpl) // 1024, "KB")
