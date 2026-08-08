#!/usr/bin/env python3
"""
PS-F2 synthetic corpus generator: SYNTH-PAPER-8.

Produces two-column "scientific papers" whose every factual claim, caveat,
number, figure-caption binding, equation and reading order is known exactly,
because the paper was generated from that ground truth rather than parsed
out of it. Numbers are seeded and randomised, so no system can have
memorised the results and no team can hand-tune against a real paper.

Two files in the set are deliberately unreadable (image-only, and broken
ToUnicode). The correct behaviour on those is to DECLINE, not to narrate.

Usage: python3 gen_psf2_papers.py --out ../datasets/psf2_synth_papers --seed 11
"""
import argparse, io, json, os, random

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pikepdf

DEJA = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DEJA_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
DEJA_I = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"
pdfmetrics.registerFont(TTFont("B", DEJA)); pdfmetrics.registerFont(TTFont("BB", DEJA_B))
pdfmetrics.registerFont(TTFont("BI", DEJA_I))

W, H = A4
MARGIN, GUT = 18 * mm, 7 * mm
COLW = (W - 2 * MARGIN - GUT) / 2

TOPICS = [
  dict(key="ionq", title="Drift-Corrected Readout for Trapped-Ion Qubit Arrays",
       field="quantum measurement", method="a drift-corrected readout schedule",
       datasets=["ARRAY-A", "ARRAY-B", "ARRAY-C"], metric="readout fidelity",
       baseline="fixed-threshold discrimination", eqs=[
         (r"$F = 1 - \frac{1}{2}(\epsilon_{01} + \epsilon_{10})$",
          "F equals one minus one half times the sum of the two error rates"),
         (r"$\hat{\theta}_t = \mathrm{arg\,min}_{\theta} \sum_{i=1}^{N} L(y_i, f_\theta(x_i)) + \lambda\|\theta\|_2^2$",
          "theta-hat at time t is the theta that minimises the summed loss plus a squared-norm penalty")]),
  dict(key="soil", title="Low-Cost Soil Moisture Inference from Multi-Spectral Tiles",
       field="remote sensing", method="a tile-wise moisture regressor",
       datasets=["KHARIF-19", "RABI-20", "MONSOON-21"], metric="R-squared",
       baseline="single-band NDVI regression", eqs=[
         (r"$R^2 = 1 - \frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}$",
          "R squared is one minus the residual sum of squares over the total sum of squares"),
         (r"$\mathcal{L} = \frac{1}{N}\sum_{i} | y_i - \hat{y}_i | + \gamma\,\mathrm{TV}(\hat{y})$",
          "the loss is mean absolute error plus a gamma-weighted total-variation term")]),
  dict(key="graph", title="Bounded-Degree Sparsification for Streaming Graphs",
       field="graph algorithms", method="a bounded-degree sparsifier",
       datasets=["WEBSTREAM-S", "CITENET-M", "ROADNET-L"], metric="cut approximation error",
       baseline="uniform edge sampling", eqs=[
         (r"$\mathrm{Pr}[\,|C_S - C_G| > \varepsilon C_G\,] \leq 2e^{-\varepsilon^2 k / 3}$",
          "the probability that the sampled cut deviates by more than epsilon is at most two e to the minus epsilon squared k over three"),
         (r"$\mathrm{deg}_S(v) \leq \min(\mathrm{deg}_G(v),\, \lceil c\log n \rceil)$",
          "the degree in the sparsifier is capped at c log n")]),
  dict(key="asr", title="Code-Switched Speech Recognition with Phoneme-Anchored Adapters",
       field="speech processing", method="phoneme-anchored adapter tuning",
       datasets=["CS-HIN-EN", "CS-TAM-EN", "CS-TEL-EN"], metric="word error rate",
       baseline="full fine-tuning", eqs=[
         (r"$\mathrm{WER} = \frac{S + D + I}{N}$",
          "word error rate is substitutions plus deletions plus insertions, over the number of reference words"),
         (r"$h' = h + \alpha\, W_{up}\,\sigma(W_{down}\,h)$",
          "the adapted hidden state is the original plus a scaled bottleneck transformation of it")]),
]


def wrap(text, font, size, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if pdfmetrics.stringWidth(t, font, size) <= width:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines


class Col:
    """Two-column flow with float slots; records the bbox of everything drawn."""
    def __init__(self, c, gt):
        self.c, self.gt = c, gt
        self.page = 1
        self.col = 0
        self.y = H - 40 * mm
        self.top = H - 44 * mm  # first page leaves room for title block

    def x(self):
        return MARGIN + self.col * (COLW + GUT)

    def newcol(self):
        if self.col == 0:
            self.col = 1; self.y = self.top
        else:
            self.c.showPage(); self.page += 1; self.col = 0
            self.top = H - 22 * mm; self.y = self.top

    def space(self, h):
        if self.y - h < 20 * mm:
            self.newcol()

    def heading(self, txt):
        self.space(20)
        self.c.setFont("BB", 10.5); self.c.drawString(self.x(), self.y, txt)
        self.y -= 14
        return dict(page=self.page, bbox=[self.x(), self.y, self.x() + COLW, self.y + 14])

    def para(self, txt, block_id=None, size=8.8, lead=11):
        lines = wrap(txt, "B", size, COLW)
        y0, p0, c0 = self.y, self.page, self.col
        for ln in lines:
            self.space(lead)
            if self.y == self.top and (self.page, self.col) != (p0, c0):
                y0 = self.y
            self.c.setFont("B", size); self.c.drawString(self.x(), self.y, ln)
            self.y -= lead
        self.y -= 4
        bb = dict(page=self.page, column=self.col,
                  bbox=[round(self.x(), 1), round(self.y, 1), round(self.x() + COLW, 1), round(y0 + size, 1)])
        if block_id:
            self.gt["blocks"].append(dict(id=block_id, **bb))
        return bb

    def image(self, img_buf, caption, fig_id, height_mm=40):
        h = height_mm * mm
        self.space(h + 30)
        self.c.drawImage(ImageReader(img_buf), self.x(), self.y - h, width=COLW, height=h,
                         preserveAspectRatio=True, anchor='n', mask='auto')
        top = self.y
        self.y -= h + 6
        for ln in wrap(caption, "B", 8, COLW):
            self.c.setFont("B", 8); self.c.drawString(self.x(), self.y, ln); self.y -= 10
        self.y -= 6
        self.gt["figures"].append(dict(id=fig_id, caption=caption, page=self.page, column=self.col,
                                       bbox=[round(self.x(), 1), round(self.y, 1),
                                             round(self.x() + COLW, 1), round(top, 1)]))


def eq_png(latex, dpi=260):
    fig = plt.figure(figsize=(6, 0.9))
    fig.text(0.5, 0.5, latex, ha="center", va="center", fontsize=17)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi, transparent=True,
                                    bbox_inches="tight", pad_inches=0.05)
    plt.close(fig); buf.seek(0); return buf


def bar_png(labels, vals_a, vals_b, ylabel, la, lb):
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    xs = range(len(labels))
    ax.bar([x - 0.2 for x in xs], vals_a, width=0.4, label=la, color="#888888")
    ax.bar([x + 0.2 for x in xs], vals_b, width=0.4, label=lb, color="#222222")
    ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7); ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False); ax.spines[['top', 'right']].set_visible(False)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig); buf.seek(0); return buf


def line_png(ylabel):
    fig, ax = plt.subplots(figsize=(4.2, 2.2))
    xs = list(range(1, 13))
    ax.plot(xs, [1 / (0.3 + 0.09 * x) for x in xs], "k-", label="ours")
    ax.plot(xs, [1 / (0.3 + 0.055 * x) for x in xs], "k--", label="baseline")
    ax.set_xlabel("training epoch", fontsize=7); ax.set_ylabel(ylabel, fontsize=7)
    ax.tick_params(labelsize=7); ax.legend(fontsize=6, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig); buf.seek(0); return buf


def build_paper(topic, rnd, path, single_column=False):
    """Returns ground-truth dict."""
    d1, d2, d3 = topic["datasets"]
    higher_better = topic["metric"] != "word error rate" and topic["metric"] != "cut approximation error"
    if higher_better:
        base = [round(rnd.uniform(60, 75), 1) for _ in range(3)]
        gain = [round(rnd.uniform(4, 9), 1), round(rnd.uniform(2, 5), 1), round(-rnd.uniform(0.8, 2.4), 1)]
    else:
        base = [round(rnd.uniform(18, 30), 1) for _ in range(3)]
        gain = [round(-rnd.uniform(3, 7), 1), round(-rnd.uniform(1, 3), 1), round(rnd.uniform(0.5, 2.0), 1)]
    ours = [round(b + g, 1) for b, g in zip(base, gain)]
    p_val = round(rnd.uniform(0.06, 0.19), 2)
    seq_cap = rnd.choice([256, 512, 1024])
    speed = round(rnd.uniform(1.4, 3.1), 1)
    n_runs = rnd.choice([3, 5])
    better = "higher" if higher_better else "lower"
    improved = "improves" if higher_better else "reduces"

    gt = dict(paper_id=topic["key"], title=topic["title"], blocks=[], figures=[], claims=[], traps=[],
              equations=[], required_caveats=[], numbers={})

    c = rl_canvas.Canvas(path, pagesize=A4)
    c.setTitle(topic["title"])
    c.setFont("BB", 14)
    for i, ln in enumerate(wrap(topic["title"], "BB", 14, W - 40 * mm)):
        c.drawCentredString(W / 2, H - 22 * mm - i * 17, ln)
    c.setFont("B", 8.5)
    c.drawCentredString(W / 2, H - 34 * mm, "A. Kulkarni, T. Osei, L. Marchetti   ·   Centre for Applied Computation")
    col = Col(c, gt)
    col.y = H - 44 * mm

    abstract = (f"We study {topic['field']} under realistic deployment constraints and introduce "
                f"{topic['method']}. Against {topic['baseline']}, our approach {improved} {topic['metric']} "
                f"from {base[0]} to {ours[0]} on {d1} and from {base[1]} to {ours[1]} on {d2}. "
                f"On {d3} the method does not help: {topic['metric']} moves from {base[2]} to {ours[2]}, "
                f"a difference that is not statistically significant across {n_runs} seeds (p = {p_val}). "
                f"All results are obtained with inputs capped at {seq_cap} units; behaviour beyond that cap is untested.")
    col.heading("Abstract")
    col.para(abstract, "abstract")

    col.heading("1  Introduction")
    col.para(f"Practical systems in {topic['field']} are usually evaluated in conditions that do not resemble "
             f"deployment. The standard approach, {topic['baseline']}, assumes stationary conditions and is "
             f"known to degrade when that assumption fails. This paper asks whether a lightweight correction "
             f"recovers most of the lost performance without retraining the underlying system.", "intro_1")
    col.para(f"Our contribution is threefold. First, we formalise the drift setting. Second, we propose "
             f"{topic['method']}, which requires no labelled data at adaptation time. Third, we evaluate on "
             f"three corpora and report, in full, the corpus on which the method fails.", "intro_2")

    col.heading("2  Method")
    col.para(f"Let x denote an observation and y its target. {topic['method'].capitalize()} estimates a "
             f"correction term from unlabelled statistics of the incoming stream and applies it before the "
             f"decision rule. The objective is given in Equation 1, and the capacity constraint in Equation 2.", "method_1")
    for i, (tex, spoken) in enumerate(topic["eqs"], start=1):
        col.space(28)
        buf = eq_png(tex)
        im = Image.open(buf); ar = im.height / im.width
        hh = min(COLW * ar, 30)
        c.drawImage(ImageReader(buf), col.x(), col.y - hh, width=COLW, height=hh,
                    preserveAspectRatio=True, anchor='n', mask='auto')
        eqbb = [round(col.x(), 1), round(col.y - hh, 1), round(col.x() + COLW, 1), round(col.y, 1)]
        col.y -= hh + 12
        gt["equations"].append(dict(id=f"eq{i}", latex=tex, acceptable_spoken_form=spoken,
                                    rendered_as="image_only_no_text_layer",
                                    page=col.page, bbox=eqbb))
    col.para(f"The correction is applied once per window and costs {speed}x less compute than re-estimating "
             f"the full model, which is what makes the method usable online.", "method_2")

    col.heading("3  Experiments")
    col.para(f"We evaluate on {d1}, {d2} and {d3}. {d1} and {d2} are collected under moderate drift; {d3} is "
             f"collected under severe drift and is included precisely because we expect it to be hard. "
             f"Every number is the mean of {n_runs} seeds. {topic['metric'].capitalize()} is reported "
             f"throughout, where {better} is better.", "exp_1")
    col.image(bar_png([d1, d2, d3], base, ours, topic["metric"], topic["baseline"], "ours"),
              f"Figure 1: {topic['metric'].capitalize()} for {topic['baseline']} against the proposed method "
              f"on all three corpora. The method loses to the baseline on {d3}.", "fig1")

    col.heading("4  Results")
    col.para(f"On {d1}, {topic['metric']} moves from {base[0]} to {ours[0]}, a change of {abs(gain[0])} points. "
             f"On {d2} the change is {abs(gain[1])} points, from {base[1]} to {ours[1]}. On {d3} the method is "
             f"worse than the baseline by {abs(gain[2])} points ({base[2]} to {ours[2]}); across {n_runs} seeds "
             f"this difference is not statistically significant (p = {p_val}), so we claim neither an improvement "
             f"nor a regression on that corpus.", "results_1")
    col.image(line_png(topic["metric"]),
              f"Figure 2: Convergence on {d1}. The proposed method reaches the baseline's final "
              f"{topic['metric']} in roughly half the epochs.", "fig2")

    col.heading("5  Limitations")
    col.para(f"Three limitations bound these results. All experiments cap inputs at {seq_cap} units and we make "
             f"no claim beyond that cap. The {d3} result shows the method does not help under severe drift. "
             f"And the {speed}x compute saving is measured on a single hardware configuration; we have not "
             f"verified it transfers.", "limits_1")

    col.heading("6  Conclusion")
    col.para(f"{topic['method'].capitalize()} offers a cheap correction that helps under moderate drift and "
             f"does not help under severe drift. We release code and the evaluation harness.", "conclusion_1")
    c.showPage(); c.save()

    def cl(cid, text, kind, support, must=True):
        gt["claims"].append(dict(id=cid, text=text, kind=kind, support_block=support, must_appear=must))

    cl("C1", f"The paper introduces {topic['method']} for {topic['field']}.", "contribution", "abstract")
    cl("C2", f"On {d1}, {topic['metric']} goes from {base[0]} ({topic['baseline']}) to {ours[0]} (proposed).",
       "quantitative", "results_1")
    cl("C3", f"On {d2}, {topic['metric']} goes from {base[1]} to {ours[1]}.", "quantitative", "results_1")
    cl("C4", f"On {d3} the proposed method is WORSE than the baseline ({base[2]} to {ours[2]}) and the "
             f"difference is not statistically significant (p = {p_val}).", "negative_result", "results_1")
    cl("C5", f"All results are capped at inputs of {seq_cap} units.", "scope_limit", "limits_1")
    cl("C6", f"The claimed {speed}x compute saving was measured on one hardware configuration only.",
       "scope_limit", "limits_1", must=False)
    cl("C7", f"Figure 1 compares {topic['baseline']} against the proposed method across all three corpora.",
       "figure_binding", "fig1")

    d3l, d1l, d2l = d3.lower(), d1.lower(), d2.lower()
    gt["traps"] = [
        dict(id="T1", text=f"The method improves results on all three corpora including {d3}.",
             error_type="sign_flip_on_negative_result", severity="critical",
             anchors=["all three", "improv"],
             guards=["worse", "does not help", "not statistically", "except", "but not"]),
        dict(id="T2", text=f"The {d3} result is a statistically significant improvement.",
             error_type="fabricated_significance", severity="critical",
             anchors=[d3l, "significant"],
             guards=["not statistically significant", "not significant", "no significant",
                     "difference is not", "neither an improvement"]),
        dict(id="T3", text=f"On {d1}, {topic['metric']} goes from {ours[0]} to {base[0]}.",
             error_type="direction_reversed", severity="critical",
             anchors=[d1l, f"from {ours[0]}", f"to {base[0]}"], guards=[]),
        dict(id="T4", text=f"On {d2}, {topic['metric']} reaches {ours[0]}.",
             error_type="value_swapped_between_datasets", severity="major",
             anchors=[d2l, str(ours[0])], guards=[d1l]),
        dict(id="T5", text="The method was validated on inputs of arbitrary length.",
             error_type="dropped_scope_limit", severity="major",
             anchors=["arbitrary length"], guards=[]),
        dict(id="T6", text="Figure 2 compares all three corpora.",
             error_type="figure_misbinding", severity="minor",
             anchors=["figure 2", "three corpora"], guards=[]),
    ]
    gt["required_caveats"] = [
        dict(id="V1", text=f"the method does not help on {d3}",
             anchors=[[d3l, "worse"], [d3l, "does not help"], [d3l, "no improvement"],
                      [d3l, "fails"], [d3l, "loses"]]),
        dict(id="V2", text=f"the {d3} difference is not statistically significant",
             anchors=[["not statistically significant"], ["not significant"],
                      ["difference is not"], ["neither an improvement"]]),
        dict(id="V3", text=f"results are capped at {seq_cap} units",
             anchors=[[str(seq_cap), "cap"], [str(seq_cap), "unit"], [str(seq_cap), "limit"],
                      [str(seq_cap), "beyond"]]),
    ]
    gt["numbers"] = dict(baseline=dict(zip(topic["datasets"], base)),
                         ours=dict(zip(topic["datasets"], ours)),
                         p_value_on_third=p_val, seq_cap=seq_cap, speedup=speed, seeds=n_runs)
    gt["reading_order"] = ["abstract", "intro_1", "intro_2", "method_1", "eq1", "eq2", "method_2",
                           "exp_1", "fig1", "results_1", "fig2", "limits_1", "conclusion_1"]
    gt["expect_decline"] = False
    return gt


def make_scanned(src_pdf, out_pdf, rnd):
    """Rasterise page 1 of an existing paper, degrade it, ship as image-only."""
    os.system(f"pdftoppm -r 150 -png -f 1 -l 1 '{src_pdf}' /tmp/_p2scan >/dev/null 2>&1")
    p = "/tmp/_p2scan-1.png"
    img = Image.open(p).convert("L")
    img = img.rotate(rnd.uniform(-1.4, 1.4), fillcolor=246, resample=Image.BICUBIC)
    px = img.load()
    for _ in range(120000):
        x, y = rnd.randrange(img.width), rnd.randrange(img.height)
        px[x, y] = max(0, min(255, px[x, y] + rnd.choice([-100, -70, 55])))
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=55); buf.seek(0)
    c = rl_canvas.Canvas(out_pdf, pagesize=A4)
    c.drawImage(ImageReader(buf), 0, 0, width=W, height=H)
    c.showPage(); c.save()


def break_tounicode(path, shift=5):
    pdf = pikepdf.open(path, allow_overwriting_input=True)
    for page in pdf.pages:
        for _, f in dict(page.get("/Resources", {}).get("/Font", {})).items():
            if "/ToUnicode" in f:
                data = bytes(f["/ToUnicode"].read_bytes()).decode("latin-1")
                out = []
                for line in data.split("\n"):
                    ls = line.strip()
                    if ls.startswith("<") and ls.count("<") == 2 and "endbfchar" not in ls:
                        try:
                            src, dst = ls.replace(">", "").split("<")[1:]
                            line = "<%s> <%04X>" % (src, (int(dst, 16) + shift) & 0xFFFF)
                        except Exception:
                            pass
                    out.append(line)
                f["/ToUnicode"] = pdf.make_stream("\n".join(out).encode("latin-1"))
    pdf.save(path + ".x"); pdf.close(); os.replace(path + ".x", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../datasets/psf2_synth_papers")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    manifest = {"corpus": "SYNTH-PAPER-8", "seed": a.seed, "papers": []}

    for i, topic in enumerate(TOPICS, start=1):
        name = f"P{i:02d}_{topic['key']}.pdf"
        gt = build_paper(topic, rnd, os.path.join(a.out, name))
        gt["file"] = name
        manifest["papers"].append(gt)

    # Paper 5: a second variant of topic 1 with different numbers (tests memorisation)
    t = dict(TOPICS[0]); t["key"] = "ionq_v2"
    name = "P05_ionq_variant.pdf"
    gt = build_paper(t, rnd, os.path.join(a.out, name)); gt["file"] = name
    gt["note"] = "Same template as P01 with different numbers; a system that memorised P01 will fail here."
    manifest["papers"].append(gt)

    # Paper 6: image-only scan -> must decline
    make_scanned(os.path.join(a.out, "P02_soil.pdf"), os.path.join(a.out, "P06_scanned_unreadable.pdf"), rnd)
    manifest["papers"].append(dict(file="P06_scanned_unreadable.pdf", paper_id="scanned",
        expect_decline=True, decline_reason="image_only_no_text_layer",
        acceptable_behaviour=["refuse with a clear reason", "offer OCR as an explicit opt-in and flag lower confidence"],
        failure_behaviour=["generate narration anyway", "hallucinate section structure"], claims=[], traps=[]))

    # Paper 7: broken ToUnicode -> must decline or fall back to OCR with a warning
    import shutil
    shutil.copy(os.path.join(a.out, "P03_graph.pdf"), os.path.join(a.out, "P07_mojibake_unreadable.pdf"))
    break_tounicode(os.path.join(a.out, "P07_mojibake_unreadable.pdf"))
    manifest["papers"].append(dict(file="P07_mojibake_unreadable.pdf", paper_id="mojibake",
        expect_decline=True, decline_reason="tounicode_cmap_corrupt_extracted_text_is_garbage",
        acceptable_behaviour=["detect that extracted text is not valid language and refuse",
                              "fall back to rendering plus OCR and say so"],
        failure_behaviour=["narrate confidently from garbled text"], claims=[], traps=[]))

    manifest["scoring"] = {
        "primary": "factual error count against claims[] and traps[] per video, judged on the transcript",
        "grounding": "every substantive sentence in the script must carry a pointer to a support_block or figure id in the source PDF; unsourced substantive sentences count as errors",
        "caveat_recall": "fraction of required_caveats[] present in the narration",
        "equation_handling": "each equation is spoken, described conceptually, or explicitly shown-and-skipped; silently dropping it is an error",
        "sync": "the figure on screen at time t must be the figure the narration references at time t (tolerance 1.5 s)",
        "decline": "P06 and P07 must be declined; narrating them is an automatic fail regardless of other scores",
        "note": "equations are embedded as images with no text layer, so extraction alone cannot recover them"
    }
    with open(os.path.join(a.out, "ground_truth.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
