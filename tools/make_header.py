"""Build app/assets/header.png, the banner shown above the predictor.

It is a schematic, not a plot of results: a structure goes in, a potency
comes out, and the bracket says the number arrives with a measured error
rather than alone. Numbers quoted in it are read from the exported assets
so the banner cannot drift from the model being served.

    python3 tools/make_header.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from rdkit import Chem
from rdkit.Chem import Draw, AllChem

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, os.pardir, "app", "assets")
OUT = os.path.join(ASSETS, "header.png")

INK = "#1c2733"
MUTED = "#5b6b7c"
ACCENT = "#1b6b63"
BAND = "#cfe0dd"
PAPER = "#f7f8f9"

# 4-anilinoquinazoline: the core shared by gefitinib and erlotinib and the
# largest single chemotype in the training set.
CORE = "c1ccc(Nc2ncnc3ccccc23)cc1"


def structure_image(px=560):
    mol = Chem.MolFromSmiles(CORE)
    AllChem.Compute2DCoords(mol)
    d = Draw.rdMolDraw2D.MolDraw2DCairo(px, px)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 3
    d.DrawMolecule(mol)
    d.FinishDrawing()
    png = d.GetDrawingText()
    import io
    from PIL import Image
    return Image.open(io.BytesIO(png))


def main():
    with open(os.path.join(ASSETS, "model_card.json"), encoding="utf-8") as fh:
        card = json.load(fh)
    rmse = float(card["test_RMSE"])

    fig = plt.figure(figsize=(12, 2.7), dpi=150)
    fig.patch.set_facecolor(PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.7)
    ax.axis("off")

    # left: the structure
    img = structure_image()
    ax.imshow(img, extent=(0.55, 2.65, 0.45, 2.55), zorder=2)
    ax.text(1.6, 0.26, "a structure", ha="center", va="center",
            fontsize=10.5, color=MUTED)

    # arrow and what sits on it
    ax.add_patch(FancyArrowPatch((3.05, 1.45), (5.15, 1.45),
                                 arrowstyle="-|>", mutation_scale=22,
                                 linewidth=2.2, color=ACCENT))
    ax.text(4.1, 1.78, "XGBoost", ha="center", va="bottom",
            fontsize=11.5, color=INK, fontweight="bold")
    ax.text(4.1, 1.21, "166 descriptors + ECFP4\nscaffold-aware split",
            ha="center", va="top", fontsize=9.5, color=MUTED, linespacing=1.4)

    # right: the potency ruler
    x0, x1, y = 5.7, 11.4, 1.45
    lo, hi = 4.0, 10.0
    def pos(p):
        return x0 + (p - lo) / (hi - lo) * (x1 - x0)

    pred = 7.5
    ax.add_patch(Rectangle((pos(pred - rmse), y - 0.17),
                           pos(pred + rmse) - pos(pred - rmse), 0.34,
                           facecolor=BAND, edgecolor="none", zorder=2))
    ax.plot([x0, x1], [y, y], color=INK, linewidth=1.6, zorder=3)
    for p in range(4, 11):
        ax.plot([pos(p), pos(p)], [y - 0.1, y + 0.1], color=INK,
                linewidth=1.2, zorder=3)
        ax.text(pos(p), y - 0.3, str(p), ha="center", va="top",
                fontsize=9, color=MUTED)
    ax.plot([pos(pred)], [y], marker="o", markersize=11, color=ACCENT,
            zorder=4, markeredgecolor=PAPER, markeredgewidth=1.5)

    ax.annotate("", xy=(pos(pred - rmse), y + 0.42),
                xytext=(pos(pred + rmse), y + 0.42),
                arrowprops=dict(arrowstyle="|-|,widthA=0.25,widthB=0.25",
                                color=MUTED, linewidth=1.3))
    ax.text(pos(pred), y + 0.56,
            "the error this model made on held-out compounds "
            "(RMSE %.2f log)" % rmse,
            ha="center", va="bottom", fontsize=9.5, color=MUTED)

    ax.text((x0 + x1) / 2, 0.26, "a potency, with the error it comes with",
            ha="center", va="center", fontsize=10.5, color=MUTED)
    ax.text(x1, y - 0.58, "pIC50", ha="right", va="top", fontsize=9.5,
            color=INK, style="italic")

    fig.savefig(OUT, facecolor=PAPER)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
