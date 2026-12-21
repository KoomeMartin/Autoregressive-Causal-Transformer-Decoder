"""Generate the README figures (light + dark variants).

    python scripts/make_figures.py

Outputs (written to ./assets):
    pipeline-{light,dark}.svg      - the task and the delexicalised generation pipeline
    architecture-{light,dark}.svg  - two-stage training and the decoder-only transformer
    leaderboard-{light,dark}.svg   - Kaggle score of each step of the method
    dev-curves-{light,dark}.svg    - dev score per epoch for the main runs

The scores are read from results/experiments.json (transcribed from the training logs and the
Kaggle submissions page). The pipeline example is illustrative.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
RUNS = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "results", "experiments.json")))["runs"]}

THEMES = {
    "light": {
        "surface": "#fcfcfb", "panel": "#f4f3ef", "ink": "#0b0b0b", "ink2": "#52514e",
        "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7",
        "s1": "#2a78d6", "s1_soft": "#cde2fb", "s2": "#eb6834", "s2_soft": "#fbe0d4",
        "s3": "#1baf7a", "s3_soft": "#d3f1e5", "neutral": "#e9e8e3",
    },
    "dark": {
        "surface": "#1a1a19", "panel": "#232322", "ink": "#ffffff", "ink2": "#c3c2b7",
        "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835",
        "s1": "#3987e5", "s1_soft": "#16375e", "s2": "#d95926", "s2_soft": "#4a2614",
        "s3": "#199e70", "s3_soft": "#123d2e", "neutral": "#2f2f2d",
    },
}

FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, "SFMono-Regular", Consolas, "Liberation Mono", monospace'


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, t, w, h, title, desc):
        self.t, self.w, self.h = t, w, h
        self.out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f"font-family='{FONT}' role=\"img\" aria-labelledby=\"title desc\">",
            f'<title id="title">{esc(title)}</title><desc id="desc">{esc(desc)}</desc>',
            f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{t["muted"]}"/></marker></defs>',
            f'<rect width="{w}" height="{h}" rx="16" fill="{t["surface"]}"/>',
        ]

    def text(self, x, y, s, size=13, fill=None, weight=400, anchor="start", mono=False):
        fam = f" font-family='{MONO}'" if mono else ""
        self.out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                        f'fill="{fill or self.t["ink"]}" text-anchor="{anchor}"{fam}>{esc(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke=None, rx=10, dash=False, width=1.5):
        st = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ""
        da = ' stroke-dasharray="5 4"' if dash else ""
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{st}{da}/>')

    def arrow(self, x1, y1, x2, y2):
        self.out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{self.t["muted"]}" '
                        f'stroke-width="1.5" marker-end="url(#arrow)"/>')

    def path(self, d):
        self.out.append(f'<path d="{d}" fill="none" stroke="{self.t["muted"]}" stroke-width="1.5" '
                        f'marker-end="url(#arrow)"/>')

    def save(self, name):
        with open(os.path.join(ASSETS, name), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(self.out + ["</svg>"]) + "\n")


# --------------------------------------------------------------------------- #
# 1. Task + pipeline
# --------------------------------------------------------------------------- #
def pipeline_svg(t, theme):
    s = Svg(t, 960, 668, "WebNLG RDF-to-text: the task and the delexicalised pipeline",
            "Three RDF triples about Alan Bean are turned into one English sentence. The pipeline "
            "normalises the triples, replaces names, dates and numbers with placeholders ENT1 to ENT4, "
            "lets the fine-tuned decoder write a sentence with placeholders using beam search, reranks "
            "the beams so every placeholder is used once, and pastes the real values back.")
    s.text(40, 42, "1 · THE TASK", 12, t["muted"], 700)
    # input box
    s.rect(40, 58, 420, 116, t["panel"], t["axis"])
    s.text(56, 82, "Input: a set of RDF triples (subject | relation | object)", 12.5, t["ink2"], 600)
    for i, line in enumerate(["Alan_Bean | birthPlace | Wheeler,_Texas",
                              'Alan_Bean | birthDate | "1932-03-15"',
                              "Alan_Bean | mission | Apollo_12"]):
        s.text(56, 108 + i * 22, line, 13, t["ink"], 500, mono=True)
    s.arrow(466, 116, 494, 116)
    s.rect(500, 58, 420, 116, t["s1_soft"], t["s1"])
    s.text(516, 82, "Output: one fluent English text", 12.5, t["ink2"], 600)
    s.text(516, 112, "Alan Bean was born in Wheeler, Texas on", 14.5, t["ink"], 500)
    s.text(516, 134, "15 March 1932 and flew on Apollo 12.", 14.5, t["ink"], 500)
    s.text(516, 160, "score = (BLEU + ROUGE-L) / 2 vs. human references", 11.5, t["ink2"])
    # why it is hard
    s.rect(40, 188, 880, 56, t["s2_soft"], t["s2"], dash=True)
    s.text(56, 211, "Why it is hard: in the hidden test set, 83 % of entity mentions are names never seen in "
           "training (dev: 0 %),", 12.5, t["ink"])
    s.text(56, 231, "and about 30 % of inputs use relations that never appear in training "
           "(films, music, scientists).", 12.5, t["ink"])

    s.text(40, 270, "2 · OUR PIPELINE  (same steps at training time; the reference gets the same placeholders)",
           12, t["muted"], 700)
    rows = [
        ("1", "Normalise", "underscores, camelCase", None,
         ["Alan Bean | birth place | Wheeler, Texas   ·   … | birth date | 1932-03-15   ·   …"], None),
        ("2", "Delexicalise", "names, dates, numbers → ENTn", None,
         ["ENT1 | birth place | ENT2   ·   ENT1 | birth date | ENT3   ·   ENT1 | mission | ENT4"],
         "ENT1 = Alan Bean · ENT2 = Wheeler, Texas · ENT3 = 15 March 1932 · ENT4 = Apollo 12"),
        ("3", "Generate", "fine-tuned decoder, beam 4", "s1",
         ["ENT1 was born in ENT2 on ENT3 and flew on ENT4."],
         "EOS blocked for the first 3 tokens  ·  no repeated 4-grams  ·  128 new tokens max"),
        ("4", "Rerank beams", "fewest problems, then log-prob", None,
         ["✓ ENT1–ENT4 all used   ✓ no invented ENT5   ✓ no loops   ✓ not empty"], None),
        ("5", "Relexicalise", "paste the values back", "s3",
         ["Alan Bean was born in Wheeler, Texas on 15 March 1932 and flew on Apollo 12."], None),
    ]
    y, rh, gap = 284, 64, 12
    for num, name, sub, accent, lines, note in rows:
        stroke = t[accent] if accent else t["axis"]
        soft = t[accent + "_soft"] if accent else t["panel"]
        s.rect(40, y, 200, rh, soft, stroke)
        s.text(56, y + 27, f"{num} · {name}", 14, t["ink"], 700)
        s.text(56, y + 47, sub, 11.5, t["ink2"])
        s.rect(256, y, 664, rh, t["panel"], t["grid"])
        if note:
            s.text(272, y + 26, lines[0], 13, t["ink"], 500, mono=True)
            s.text(272, y + 48, note, 11.5, t["ink2"], 400, mono=(num == "2"))
        else:
            s.text(272, y + 38, lines[0], 13, t["ink"], 500, mono=True)
        if num != "5":
            s.arrow(140, y + rh + 1, 140, y + rh + gap - 1)
        y += rh + gap
    s.save(f"pipeline-{theme}.svg")


# --------------------------------------------------------------------------- #
# 2. Architecture
# --------------------------------------------------------------------------- #
def architecture_svg(t, theme):
    s = Svg(t, 960, 540, "Two-stage training and the decoder-only transformer",
            "Stage one pretrains a decoder-only transformer on next-token prediction over GPT-2 "
            "tokenised text with 512-token context. Stage two fine-tunes all of its weights on WebNLG "
            "prompt and description pairs with the loss masked on the prompt; LoRA was compared. The "
            "model has a tied 50,257 by 512 token embedding, ten pre-LayerNorm blocks with grouped-query "
            "causal self-attention (8 query heads, 4 key-value heads, rotary position encoding) and a "
            "512-2048-512 GELU feed-forward network, a final LayerNorm and a tied output projection: "
            "54,664,785 parameters.")
    # left: two stages
    s.text(40, 42, "1 · TWO-STAGE TRAINING", 12, t["muted"], 700)
    s.rect(40, 58, 400, 118, t["panel"], t["axis"])
    s.text(56, 84, "Pretraining (HW4P1)", 15, t["ink"], 700)
    s.text(56, 108, "next-token prediction on GPT-2-tokenised", 12.5, t["ink2"])
    s.text(56, 126, "text shards, 512-token windows", 12.5, t["ink2"])
    s.text(56, 156, "metric: character-level perplexity", 12, t["ink2"])
    s.arrow(240, 180, 240, 210)
    s.text(252, 200, "checkpoint loaded strictly", 11.5, t["muted"])
    s.rect(40, 214, 400, 164, t["s1_soft"], t["s1"])
    s.text(56, 240, "Supervised fine-tuning (HW4P2)", 15, t["ink"], 700)
    prompt = ["Write an English description of the", "following RDF triples.", "Triples:",
              "ENT1 | birth place | ENT2", "Description:"]
    for i, line in enumerate(prompt):
        s.text(56, 264 + i * 17, line, 11.5, t["muted"], 400, mono=True)
    s.text(56, 264 + 5 * 17 + 4, " ENT1 was born in ENT2.<eos>", 11.5, t["ink"], 700, mono=True)
    s.text(300, 264 + 2 * 17, "prompt:", 11, t["muted"], 600)
    s.text(300, 264 + 3 * 17, "loss masked", 11, t["muted"])
    s.text(300, 264 + 5 * 17 + 4, "← loss here", 11, t["ink2"], 600)
    s.rect(40, 392, 400, 120, t["panel"], t["grid"])
    s.text(56, 416, "Full fine-tuning vs. LoRA", 13.5, t["ink"], 700)
    s.text(56, 438, "Full: all 54.66 M weights trained (submitted)", 12, t["ink2"])
    s.text(56, 458, "LoRA r = 16 on q, k, v, out: 0.57 M trainable", 12, t["ink2"])
    s.text(56, 478, "Best dev score, raw names, 15 epochs:", 12, t["ink2"])
    s.text(56, 498, "Full 68.4  vs.  LoRA 57.5", 12.5, t["ink"], 700, mono=True)

    # right: model stack
    x0, w = 500, 420
    s.text(x0, 42, "2 · DECODER-ONLY TRANSFORMER · 54.66 M parameters", 12, t["muted"], 700)
    cx = x0 + w / 2

    def box(y, h, title, sub, fill, stroke, dash=False):
        s.rect(x0 + 40, y, w - 80, h, fill, stroke, dash=dash)
        s.text(cx, y + (h / 2 if not sub else h / 2 - 3), title, 13, t["ink"], 700, "middle")
        if sub:
            s.text(cx, y + h / 2 + 15, sub, 11, t["ink2"], 400, "middle")

    box(58, 46, "Token embedding  50,257 × 512", "weights tied with the output layer", t["panel"], t["axis"])
    s.arrow(cx, 106, cx, 124)
    # repeated block
    s.rect(x0 + 10, 128, w - 20, 270, "none", t["s1"], dash=True)
    s.text(x0 + 24, 148, "× 10 blocks", 12, t["s1"], 700)
    s.text(x0 + w - 24, 148, "pre-LayerNorm, residual", 11, t["ink2"], 400, "end")
    box(158, 30, "LayerNorm", None, t["panel"], t["axis"])
    s.arrow(cx, 190, cx, 200)
    box(202, 64, "Causal self-attention (GQA)", "8 query heads · 4 key/value heads · RoPE", t["s1_soft"], t["s1"])
    s.arrow(cx, 268, cx, 280)
    box(282, 30, "LayerNorm", None, t["panel"], t["axis"])
    s.arrow(cx, 314, cx, 324)
    box(326, 56, "Feed-forward", "512 → 2048 → 512, GELU, dropout 0.1", t["s1_soft"], t["s1"])
    # residual paths
    for ytop, ybot in ((154, 268), (278, 384)):
        xr = x0 + w - 22
        s.out.append(f'<path d="M{cx},{ytop} L{xr},{ytop} L{xr},{ybot} L{cx + 8},{ybot}" fill="none" '
                     f'stroke="{t["muted"]}" stroke-width="1.2" stroke-dasharray="3 3" marker-end="url(#arrow)"/>')
        s.text(xr + 4, (ytop + ybot) / 2, "+", 14, t["muted"], 700)
    s.arrow(cx, 400, cx, 414)
    box(418, 30, "Final LayerNorm", None, t["panel"], t["axis"])
    s.arrow(cx, 450, cx, 462)
    box(466, 46, "Output projection (tied)", "next-token logits over 50,257 GPT-2 tokens", t["panel"], t["axis"])
    s.save(f"architecture-{theme}.svg")


# --------------------------------------------------------------------------- #
# 3. Charts
# --------------------------------------------------------------------------- #
def style_axes(ax, t):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=10, length=0)


def leaderboard_chart(t, theme):
    steps = [
        ("Full SFT, raw names, greedy", RUNS["full_raw_greedy"]["leaderboard_public"], "base"),
        ("+ beam search", RUNS["full_raw_beam"]["leaderboard_public"], "base"),
        ("+ entity-swap augmentation", RUNS["entity_swap"]["leaderboard_public"], "worse"),
        ("Delexicalised names", RUNS["delex_names"]["leaderboard_public"], "gain"),
        ("+ date and number placeholders", RUNS["delex_names_numbers"]["leaderboard_public"], "gain"),
        ("+ templates for unseen relations",
         RUNS["delex_names_numbers"]["leaderboard_public_template_unseen_relations"], "worse"),
        ("Final: train + dev (private split)", RUNS["final_train_dev"]["leaderboard_private"], "final"),
    ]
    colours = {"base": t["axis"], "worse": t["s2"], "gain": t["s1"], "final": t["s3"]}
    plt.rcParams.update({"svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=100)
    fig.patch.set_facecolor(t["surface"])
    style_axes(ax, t)
    ys = list(range(len(steps)))[::-1]
    for y, (label, value, kind) in zip(ys, steps):
        ax.barh(y, value, height=0.62, color=colours[kind], zorder=2)
        approx = label in ("+ entity-swap augmentation", "Delexicalised names")
        txt = f"≈ {value:.1f}" if approx else f"{value:.2f}"
        ax.text(value + 0.6, y, txt, va="center", ha="left", fontsize=10.5, color=t["ink"],
                fontweight="bold" if kind in ("gain", "final") else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels([s[0] for s in steps], color=t["ink"], fontsize=10.5)
    ax.set_xlim(0, 60)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8, zorder=0)
    ax.set_xlabel("Kaggle score = (BLEU + ROUGE-L) / 2   (public split unless marked)", color=t["ink2"], fontsize=10)
    ax.set_title("Leaderboard score after each change", loc="left", color=t["ink"], fontsize=13,
                 fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, f"leaderboard-{theme}.svg"), facecolor=t["surface"])
    plt.close(fig)


def dev_curves_chart(t, theme):
    series = [
        ("full_raw_beam", t["s2"], "-", "Full SFT, raw names"),
        ("entity_swap", t["s2"], "--", "Entity-swap augmentation"),
        ("delex_names", t["s1"], "--", "Delexicalised names"),
        ("delex_names_numbers", t["s1"], "-", "+ date / number placeholders"),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=100)
    fig.patch.set_facecolor(t["surface"])
    style_axes(ax, t)
    for rid, colour, ls, label in series:
        run = RUNS[rid]
        ys = run["dev_score"]
        xs = list(range(1, len(ys) + 1))
        lb = run["leaderboard_public"]
        lb_txt = f"≈ {lb:.1f}" if run.get("leaderboard_approximate") else f"{lb:.2f}"
        ax.plot(xs, ys, ls, color=colour, linewidth=2, zorder=3, label=f"{label}  (leaderboard {lb_txt})")
        best = max(range(len(ys)), key=ys.__getitem__)
        ax.plot(xs[best], ys[best], "o", color=colour, markersize=7, markeredgecolor=t["surface"],
                markeredgewidth=2, zorder=4)
        ax.annotate(f"{ys[best]:.1f}", (xs[best], ys[best]), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=9.5, fontweight="bold", color=t["ink"])
    ax.set_xlim(0.5, 35.5)
    ax.set_ylim(55, 72)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8, zorder=0)
    ax.set_xlabel("Epoch", color=t["ink2"], fontsize=10)
    ax.set_ylabel("Dev score, all references", color=t["ink2"], fontsize=10)
    ax.set_title("Dev score per epoch: raw-name runs look better on dev but score far lower on the test set",
                 loc="left", color=t["ink"], fontsize=12, fontweight="bold", pad=12)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    for txt in leg.get_texts():
        txt.set_color(t["ink"])
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, f"dev-curves-{theme}.svg"), facecolor=t["surface"])
    plt.close(fig)


def main():
    os.makedirs(ASSETS, exist_ok=True)
    for theme, t in THEMES.items():
        pipeline_svg(t, theme)
        architecture_svg(t, theme)
        leaderboard_chart(t, theme)
        dev_curves_chart(t, theme)
    print("figures written to", ASSETS)


if __name__ == "__main__":
    main()
