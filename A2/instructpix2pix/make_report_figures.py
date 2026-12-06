"""Build the English figures and summary numbers for the A2.2 LaTeX report.

Reads the result zips exported by A2_Server.ipynb (section 12) and, for the post-hoc
ip2p example figure, the test images kept locally in A2/runs/ip2p_long_2000/evaluation.

    python make_report_figures.py --exports ../exports --out ../figures/report
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

RUNS = {  # label -> (zip stem, selected snapshot)
    "ip2p_20k": ("ip2p_long_2000", "step-4000"),
    "ip2p_10k": ("ip2p_long", "step-4000"),
    "mb_20k": ("magicbrush_long_2000", "step-10000"),
    "mb_10k": ("magicbrush_long", "step-10000"),
}
METRICS = [("clip_target_similarity", "CLIP target sim. ↑"), ("paired_mae", "Pixel MAE ↓"),
           ("clip_input_similarity", "CLIP input sim. ↑"), ("clip_direction_similarity", "CLIP direction sim. ↑")]
NAMES = {"ip2p": "IP2P-1000 (synthetic)", "mb": "MagicBrush (real)"}
C_PRE, C_FT, C_REP = "#6b6b6b", "#1f5fa8", "#d9822b"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


class Run:
    def __init__(self, exports, label):
        stem, self.selected = RUNS[label]
        self.zip = zipfile.ZipFile(Path(exports) / f"{stem}.zip")
        self.root = f"runs/{stem}/"

    def read(self, name):
        return self.zip.read(self.root + name)

    def json(self, name):
        return json.loads(self.read(name))

    def csv(self, name):
        return pd.read_csv(io.BytesIO(self.read(name)))

    def screen(self):
        s = pd.DataFrame(self.json("selection.json")["screen"])
        pre = s[s.label == "pretrained"].iloc[0]
        s = s[s.label != "pretrained"].copy()
        s["step"] = s.label.str.split("-").str[1].astype(int)
        return pre, s.sort_values("step")

    def test(self, label):
        n = self.json("paired_analysis.json")["clip_target_similarity"]["n"]
        return self.csv(f"evaluation/test_{label}_n{n}/metrics.csv")


def fig_loss(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    for ax, key in zip(axes, ["ip2p", "mb"]):
        df = runs[f"{key}_20k"].csv("train_loss.csv")
        w = 200
        ax.plot(df.step, df.loss, color=C_FT, alpha=.15, lw=.4)
        ax.plot(df.step, df.loss.rolling(w, min_periods=w // 4).mean(), color=C_FT, lw=1.6,
                label=f"rolling mean ({w} logged steps)")
        ax.set_ylim(0, 0.2)
        ax.set_title(NAMES[key]); ax.set_xlabel("Optimizer step"); ax.set_ylabel("Noise-prediction MSE")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_loss.png", dpi=200); plt.close(fig)


def fig_val_steps(runs, out):
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.0))
    for r, key in enumerate(["ip2p", "mb"]):
        pre, main = runs[f"{key}_20k"].screen()
        _, rep = runs[f"{key}_10k"].screen()
        for c, (m, title) in enumerate(METRICS):
            ax = axes[r, c]
            ax.plot(main.step, main[m], "o-", ms=3, color=C_FT, label="20k run")
            ax.plot(rep.step, rep[m], "s--", ms=2.5, lw=.9, color=C_REP, label="10k run (replicate)")
            ax.axhline(pre[m], color=C_PRE, ls=":", lw=1.2, label="pretrained")
            ax.set_xscale("log"); ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(title, fontsize=8.5)
            if r == 1:
                ax.set_xlabel("Step (log)", fontsize=8)
            if c == 0:
                ax.set_ylabel(NAMES[key], fontsize=8.5)
    axes[0, 0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_val_steps.png", dpi=200); plt.close(fig)


def fig_tradeoff(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, key in zip(axes, ["ip2p", "mb"]):
        run = runs[f"{key}_20k"]
        g = run.csv("guidance_tradeoff.csv")
        for label, color, name in [("pretrained", C_PRE, "pretrained"), (run.selected, C_FT, f"fine-tuned ({run.selected})")]:
            p = g[g.label == label].sort_values("image_guidance")
            ax.plot(p.direction, p.input, "o-", color=color, ms=3.5, label=name)
            for _, row in p.iterrows():
                ax.annotate(f"{row.image_guidance:g}", (row.direction, row.input), fontsize=6.5,
                            xytext=(3, 2), textcoords="offset points", color=color)
        ax.set_title(NAMES[key]); ax.set_xlabel("CLIP direction similarity (edit follows target)")
        ax.set_ylabel("CLIP input similarity (content kept)")
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "fig_tradeoff.png", dpi=200); plt.close(fig)


def fig_scatter(runs, out):
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.0))
    for r, key in enumerate(["ip2p", "mb"]):
        run = runs[f"{key}_20k"]
        a, b = run.test("pretrained"), run.test(run.selected)
        for c, m in enumerate(["clip_target_similarity", "clip_direction_similarity"]):
            ax = axes[r, c]
            ax.scatter(a[m], b[m], s=4 if key == "mb" else 9, alpha=.45 if key == "mb" else .7, color=C_FT, lw=0)
            lo, hi = min(a[m].min(), b[m].min()), max(a[m].max(), b[m].max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=.7)
            better = int((b[m] > a[m]).sum())
            ax.set_title(f"{NAMES[key]}: {dict(METRICS)[m]}", fontsize=8)
            ax.text(.03, .95, f"above diagonal: {better}/{len(a)}", transform=ax.transAxes, fontsize=7, va="top")
            ax.set_xlabel("pretrained", fontsize=8); ax.set_ylabel(f"fine-tuned ({run.selected})", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(out / "fig_test_scatter.png", dpi=200); plt.close(fig)


R, GAP, CAPTION_H, HEADER_H = 256, 6, 34, 30


def _font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    try:
        return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}", size)
    except OSError:
        return ImageFont.load_default()


def _fit(draw, text, font, width):
    """Shorten text with an ellipsis so it fits in one line of the given pixel width."""
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def row_sheet(rows, headers, path):
    """rows: list of (caption, [4 images]). Each row gets its instruction on a line above the images."""
    width = 4 * R + 3 * GAP
    sheet = Image.new("RGB", (width, HEADER_H + len(rows) * (CAPTION_H + R + GAP)), "white")
    draw = ImageDraw.Draw(sheet)
    head, cap, bold = _font(17, bold=True), _font(17), _font(17, bold=True)
    for j, t in enumerate(headers):
        x = j * (R + GAP) + (R - draw.textlength(t, font=head)) / 2
        draw.text((x, 5), t, fill="black", font=head)
    for n, (label, text, images) in enumerate(rows):
        y = HEADER_H + n * (CAPTION_H + R + GAP)
        draw.rectangle([0, y, width, y + CAPTION_H - 4], fill="#eef2f7")
        draw.text((8, y + 7), label, fill="#1f3f6b", font=bold)
        x0 = 8 + draw.textlength(label + "  ", font=bold)
        draw.text((x0, y + 7), _fit(draw, text, cap, width - x0 - 8), fill="black", font=cap)
        for j, im in enumerate(images):
            sheet.paste(im.convert("RGB").resize((R, R)), (j * (R + GAP), y + CAPTION_H))
    sheet.save(path)


def split_composite(img, n_rows=6, top=24):
    """Cut the notebook's qualitative_test.png (header of 24 px, rows of 4 x 256 px) into tiles."""
    return [[img.crop((j * R, top + i * R, (j + 1) * R, top + (i + 1) * R)) for j in range(4)] for i in range(n_rows)]


def fig_qualitative(runs, out, local_eval=None, n=6):
    """First n test examples whose outputs were not blocked by the safety checker in either model.

    The rule is fixed in advance (no cherry-picking by quality); blocked outputs are black images and
    carry no information about editing. Uses the full local test outputs when available, otherwise
    the notebook's composite of test examples 0-5.
    """
    for key in ["ip2p", "mb"]:
        run = runs[f"{key}_20k"]
        a, b = run.test("pretrained"), run.test(run.selected)
        clean = [i for i in range(len(a)) if not (a.safety_flagged[i] or b.safety_flagged[i])]
        local = Path(local_eval) if key == "ip2p" and local_eval and Path(local_eval).is_dir() else None
        if local:
            picked = clean[:n]
            tiles = []
            for i in picked:
                panel = Image.open(local / f"test_pretrained_n{len(a)}/{i:04d}_input_target_prediction.png")
                tiles.append([panel.crop((j * R, 0, (j + 1) * R, R)) for j in range(3)]
                             + [Image.open(local / f"test_{run.selected}_n{len(a)}/{i:04d}_prediction.png")])
        else:
            picked = [i for i in clean if i < 6][:n]
            composite = split_composite(Image.open(io.BytesIO(run.read("figures/qualitative_test.png"))))
            tiles = [composite[i] for i in picked]
        rows = [(f"#{i}", f'"{a.prompt[i]}"', imgs) for i, imgs in zip(picked, tiles)]
        row_sheet(rows, ["Input", "Reference target", "Pretrained", f"Fine-tuned ({run.selected})"],
                  out / f"fig_qual_{key}.png")
        skipped = [i for i in range(max(picked) + 1) if i not in picked]
        print(f"[{key}] qualitative test examples {picked} (skipped, safety-flagged: {skipped}):",
              json.dumps([a.prompt[i] for i in picked]))


def fig_ip2p_posthoc(runs, local_eval, out, k=2):
    """Largest per-image gains and losses (CLIP target), unflagged in both. Chosen after seeing test."""
    run = runs["ip2p_20k"]
    a, b = run.test("pretrained"), run.test(run.selected)
    d = pd.DataFrame(dict(i=a["index"], prompt=a.prompt, delta=b.clip_target_similarity - a.clip_target_similarity,
                          ok=~(a.safety_flagged | b.safety_flagged)))
    d = d[d.ok].sort_values("delta")
    picked = list(d.tail(k).itertuples())[::-1] + list(d.head(k).itertuples())
    rows = []
    for row in picked:
        panel = Image.open(local_eval / f"test_pretrained_n100/{row.i:04d}_input_target_prediction.png")
        imgs = [panel.crop((j * R, 0, (j + 1) * R, R)) for j in range(3)]
        imgs.append(Image.open(local_eval / f"test_{run.selected}_n100/{row.i:04d}_prediction.png"))
        tag = "gain" if row.delta > 0 else "loss"
        rows.append((f"#{row.i} ({tag}, Δ {row.delta:+.3f})", f'"{row.prompt}"', imgs))
    row_sheet(rows, ["Input", "Reference target", "Pretrained", f"Fine-tuned ({run.selected})"],
              out / "fig_ip2p_posthoc.png")
    print("[ip2p] post-hoc rows:", [(r.i, round(r.delta, 3), r.prompt) for r in picked])


def numbers(runs):
    for label, run in runs.items():
        sel = run.json("selection.json")
        print(f"\n== {label}: selected {sel['selected']} beats_pretrained={sel['beats_pretrained']}")
        print(pd.DataFrame(sel["full"])[["label", "n", "flagged"] + [m for m, _ in METRICS]].round(4).to_string(index=False))
        a, b = run.test("pretrained"), run.test(run.selected)
        print("test means pretrained:", a[[m for m, _ in METRICS]].mean().round(4).to_dict(), "flagged", int(a.safety_flagged.sum()))
        print("test means fine-tuned:", b[[m for m, _ in METRICS]].mean().round(4).to_dict(), "flagged", int(b.safety_flagged.sum()))
        print("sec/img:", round(a.seconds.mean(), 3), round(b.seconds.mean(), 3))
        pa = run.json("paired_analysis.json")
        for m, _ in METRICS:
            x, u = pa[m], pa["unflagged_both"][m]
            print(f"  {m:28s} d={x['delta']:+.4f} CI=[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] "
                  f"{x['finetune_better']}/{x['finetune_worse']} | unflagged(n={u['n']}) d={u['delta']:+.4f} "
                  f"CI=[{u['ci95'][0]:+.4f},{u['ci95'][1]:+.4f}]")
        loss = run.csv("train_loss.csv")
        print("loss mean first/last 500 steps:", round(loss[loss.step <= 500].loss.mean(), 4),
              round(loss[loss.step > loss.step.max() - 500].loss.mean(), 4), "| speed", run.json("speed.json"))
    for key in ["ip2p", "mb"]:
        _, m = runs[f"{key}_20k"].screen(); _, r = runs[f"{key}_10k"].screen()
        j = m.merge(r, on="step", suffixes=("_20k", "_10k"))
        diff = (j.clip_target_similarity_20k - j.clip_target_similarity_10k).abs()
        print(f"[{key}] replicate |diff| CLIP target on screen: mean {diff.mean():.4f}, max {diff.max():.4f} at step {int(j.step[diff.idxmax()])}")


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--exports", default=str(here.parent / "exports"))
    ap.add_argument("--local_eval", default=str(here.parent / "runs" / "ip2p_long_2000" / "evaluation"))
    ap.add_argument("--out", default=str(here.parent / "figures" / "report"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    runs = {k: Run(args.exports, k) for k in RUNS}
    fig_loss(runs, out); fig_val_steps(runs, out); fig_tradeoff(runs, out); fig_scatter(runs, out)
    fig_qualitative(runs, out, args.local_eval)
    if Path(args.local_eval).is_dir():
        fig_ip2p_posthoc(runs, Path(args.local_eval), out)
    numbers(runs)


if __name__ == "__main__":
    main()
