"""Draws docs/figures/moe_architecture.{png,svg,pdf}. Usage: python docs/figures/draw_moe.py [still.jpg]
still.jpg: 600x200 evaluation frame (head | wrist | left/right touch) used for the input thumbnails."""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from PIL import Image

OUT = pathlib.Path(__file__).with_name("moe_architecture")
INK, MUTE, LINE = "#1b1f27", "#5c6470", "#a9b0bb"
HEAD, WRIST, TOUCH, ALL, Q = "#2f6fb7", "#2a9d8f", "#d9542b", "#7a5aa6", "#1b1f27"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "svg.fonttype": "none"})
fig = plt.figure(figsize=(17, 10.2), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(-8, 88); ax.axis("off")


def tint(c, a):
    r, g, b = matplotlib.colors.to_rgb(c)
    return tuple(1 - a * (1 - v) for v in (r, g, b))


def box(x, y, w, h, title, sub="", c=LINE, fill="white", fs=12, lw=1.6, z=3, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fill, ec=c, lw=lw, zorder=z, ls=ls))
    n = sub.count("\n") + 1 if sub else 0
    ax.text(x + w / 2, y + h / 2 + (0.95 * n if sub else 0), title, ha="center", va="center", fontsize=fs, weight="bold", color=INK, zorder=z + 1)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.35, sub, ha="center", va="center", fontsize=fs - 2.6, color=MUTE, zorder=z + 1, linespacing=1.25)


def line(pts, c=INK, lw=1.8, arrow=True, ls="-", z=2):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color="white", lw=lw + 4, zorder=z, solid_capstyle="butt")
    ax.plot(xs, ys, color=c, lw=lw, zorder=z + 0.1, ls=ls, solid_joinstyle="round")
    if arrow:
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=14), zorder=z + 0.2)


def txt(x, y, s, fs=10, c=INK, ha="center", w="normal", **k):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va="center", weight=w, zorder=9, **k)


# ---------------------------------------------------------------- panel (a)
txt(2, 85.8, "(a)  Evidence-typed MoE on top of $\\pi_{0.5}$", 15, ha="left", w="bold")
ax.add_patch(FancyBboxPatch((80, 15.5), 54.5, 55.5, boxstyle="round,pad=0,rounding_size=1.6", fc="#f6f7f9", ec=LINE, lw=1.3, ls=(0, (5, 3)), zorder=0))
txt(107, 17.4, "Evidence MoE (new, trained)", 11.5, MUTE, w="bold")

yh, yw, yt, ya = 55, 44, 33, 23
im = Image.open(sys.argv[1] if len(sys.argv) > 1 else "/workspace/openpi_data/presentation_videos/stills/03_gear_touch_ablation_a.jpg").convert("RGB")
crops = [(im.crop((28, 0, 228, 200)), yh, HEAD, "Head camera"), (im.crop((286, 0, 486, 200)), yw, WRIST, "Wrist camera")]
for c, y, col, name in crops:
    ax.imshow(c, extent=(3, 11.4, y - 4.2, y + 4.2), zorder=3, aspect="auto")
    ax.add_patch(Rectangle((3, y - 4.2), 8.4, 8.4, fill=False, ec=col, lw=2.4, zorder=4))
for i, c in enumerate((im.crop((514, 0, 600, 98)), im.crop((514, 102, 600, 200)))):
    ax.imshow(c, extent=(3 + i * 4.4, 7 + i * 4.4, yt - 2.6, yt + 2.6), zorder=3, aspect="auto")
    ax.add_patch(Rectangle((3 + i * 4.4, yt - 2.6), 4, 5.2, fill=False, ec=TOUCH, lw=2.4, zorder=4))
txt(1.5, yh, "Head", 10.5, HEAD, w="bold", rotation=90); txt(1.5, yw, "Wrist", 10.5, WRIST, w="bold", rotation=90)
txt(1.5, yt, "Touch", 10.5, TOUCH, w="bold", rotation=90); txt(7.2, yt - 4.1, "2 fingers, last 4 frames", 9, MUTE)

box(16, yw - 4.2, 11, yh - yw + 8.4, "SigLIP", "image\nencoder", fs=12)
box(16, yt - 3.6, 11, 7.2, "AnyTouch 2", "frozen", TOUCH, tint(TOUCH, .07), fs=11.5)
for y, c in ((yh, HEAD), (yw, WRIST), (yt, TOUCH)):
    line([(11.6, y), (16, y)], c)
    for j in range(4):  # drawn as 4 squares
        ax.add_patch(Rectangle((30 + j * 1.5, y - 1.2), 1.15, 2.4, fc=tint(c, .55), ec=c, lw=1, zorder=5))
    line([(27, y), (30, y)], c, arrow=False)
txt(33, yh + 2.6, "256 tokens", 9, MUTE); txt(33, yw + 2.6, "256 tokens", 9, MUTE); txt(33, yt + 2.6, "2 x 9 tokens", 9, MUTE)

# pi0.5
ax.add_patch(FancyBboxPatch((44, 63), 33, 19.5, boxstyle="round,pad=0,rounding_size=1.4", fc="#eef1f5", ec=LINE, lw=1.3, zorder=0))
txt(60.5, 80.7, "$\\pi_{0.5}$  (as in OpenVTLA)", 11.5, MUTE, w="bold")
box(46, 66, 13, 11.5, "VLM", "PaliGemma 2B\nLoRA", fs=12.5)
box(63, 66, 12, 11.5, "Action expert", "Gemma 300M\nLoRA", fs=11.5)
line([(59, 71.7), (63, 71.7)], MUTE); txt(61, 73.3, "K, V", 8.5, MUTE)
txt(33, 75.5, "Instruction", 10.5, w="bold"); line([(38, 75.5), (46, 75.5)], MUTE)
txt(69, 60.2, "noisy actions $x_t$, time $t$", 10); line([(69, 61.3), (69, 66)], MUTE)
# tokens -> VLM
for y, c, x, yy in ((yh, HEAD, 39.2, 72.5), (yw, WRIST, 40.6, 70.2), (yt, TOUCH, 42, 67.9)):
    line([(x, y), (x, yy), (46, yy)], c, lw=1.5, z=1.5)
    ax.add_patch(Circle((x, y), .5, fc=c, ec="none", zorder=6))

# evidence rails
box(93, yh - 3.6, 19, 7.2, "Expert 1: head", "reads head camera only", HEAD, tint(HEAD, .10), 11)
box(93, yw - 3.6, 19, 7.2, "Expert 2: wrist", "reads wrist camera only", WRIST, tint(WRIST, .10), 11)
box(93, yt - 3.6, 19, 7.2, "Expert 3: touch", "reads touch only", TOUCH, tint(TOUCH, .10), 11)
box(93, ya - 3.6, 19, 7.2, "Expert 4: joint", "reads all evidence", ALL, tint(ALL, .10), 11)
for y, c, x in ((yh, HEAD, 82.2), (yw, WRIST, 83.6), (yt, TOUCH, 85)):
    line([(36, y), (93, y)], c, lw=2.4, z=1.2)
for y, c, x, d in ((yh, HEAD, 82.2, 1.2), (yw, WRIST, 83.6, 0), (yt, TOUCH, 85, -1.2)):
    line([(x, y), (x, ya + d), (93, ya + d)], c, lw=1.5, z=1.1)
    ax.add_patch(Circle((x, y), .5, fc=c, ec="none", zorder=6))
txt(61, yh + 1.9, "raw evidence, before the VLM mixes the senses", 10, MUTE, style="italic")

# h, router
yh0 = 74
line([(75, yh0), (124.4, yh0)], Q, 2.4); txt(79, yh0 + 1.9, "$h$", 14, w="bold")
box(93, 62, 19, 6.6, "Router", "softmax, keep top 2", INK, "white", 11.5)
line([(89, yh0), (89, 66.4), (93, 66.4)], Q, 1.8, z=1.6); ax.add_patch(Circle((89, yh0), .5, fc=Q, zorder=6))
line([(89, 66.4), (89, ya + 2.6), (93, ya + 2.6)], Q, 1.5, ls=(0, (3, 2)), z=1.6)
for y in (yh, yw, yt):
    line([(89, y + 2.3), (93, y + 2.3)], Q, 1.5, z=1.6)
txt(87.9, 49.6, "query", 9.5, INK, rotation=90)
line([(86.6, yt), (86.6, 63.8), (93, 63.8)], TOUCH, 1.5, z=1.4); ax.add_patch(Circle((86.6, yt), .5, fc=TOUCH, zorder=6))

# gates
xg = 118.6
line([(112, 65.3), (xg, 65.3), (xg, 62)], INK, 1.5)
txt(xg, 67.6, "weights $w$\n(example)", 9.2, MUTE, linespacing=1.1)
for y, c, g in ((yh, HEAD, 0), (ya, ALL, 0), (yt, TOUCH, .65), (yw, WRIST, .35)):  # unused first, below the used
    on = g > 0
    line([(112, y), (xg - 2.1, y)], c if on else LINE, 2 if on else 1.3, arrow=False)
    ax.add_patch(Circle((xg, y), 2.1, fc=tint(c, .25 + g) if on else "white", ec=c if on else LINE, lw=1.8, zorder=5))
    txt(xg, y, f"{g:.2f}" if on else "0", 9.5, INK if on else MUTE, w="bold")
    line([(xg + 2.1, y), (126.6, y), (126.6, 51.6 if y > 49 else 46.4)], c if on else LINE, 2 if on else 1.2, arrow=not on or y == yw, z=1.6 if on else 1.3)
ax.add_patch(Circle((126.6, 49), 2.5, fc="white", ec=INK, lw=1.8, zorder=6)); txt(126.6, 49, "$\\Sigma$", 15)
# residual
line([(129.1, 49), (131.8, 49), (131.8, 58.6), (126.6, 58.6), (126.6, yh0 - 2.3)], INK, 2.2, z=2.4)
txt(130.6, 64.5, "residual\n(init = 0)", 9.5, MUTE, linespacing=1.15)
ax.add_patch(Circle((126.6, yh0), 2.2, fc="white", ec=INK, lw=2, zorder=6)); txt(126.6, yh0, "+", 17, w="bold")
box(138, yh0 - 4, 10.5, 8, "Action\nhead", fs=12)
line([(128.8, yh0), (138, yh0)], Q, 2.4); line([(148.5, yh0), (153, yh0)], Q, 2.4); txt(156.2, yh0, "$v_t$", 16)
txt(145.5, yh0 - 6.3, "flow velocity of a\n50-step action chunk", 9.5, MUTE, linespacing=1.2)
txt(147, 48, "Step 0 of training\nequals the base model:\nthe residual starts at 0", 10, MUTE, linespacing=1.35)
txt(147, 36.5, "$v_t = \\mathrm{Head}(h + \\sum_e w_e\\, O_e z_e)$", 12.2)

# ---------------------------------------------------------------- panels (b), (c)
ax.plot([2, 158], [12.6, 12.6], color=LINE, lw=1)
txt(2, 10.2, "(b)  Inside one expert", 13.5, ha="left", w="bold")
y0 = 2
box(17, y0 - 3, 17, 6, "Cross-attention", "8 heads, width 512", fs=11)
line([(11.5, y0 + 1.2), (17, y0 + 1.2)], Q); txt(6.6, y0 + 1.2, "$h$ (query)", 10)
line([(11.5, y0 - 1.5), (17, y0 - 1.5)], TOUCH); txt(6.2, y0 - 1.5, "own evidence", 9.5, TOUCH)
txt(25.5, y0 - 4.7, "+ a learned null token: may find nothing", 9, MUTE)
box(39, y0 - 3, 12, 6, "SwiGLU", "feed-forward", fs=11); line([(34, y0), (39, y0)])
box(56, y0 - 3, 12, 6, "Output $O_e$", "init = 0", fs=11); line([(51, y0), (56, y0)]); line([(68, y0), (71.5, y0)])
txt(74, y0, "$O_e z_e$", 11.5)

txt(80, 10.2, "(c)  Router training: tell the phases apart, do not prescribe a sense", 13.5, ha="left", w="bold")
ex = ((HEAD, "head"), (WRIST, "wrist"), (TOUCH, "touch"), (ALL, "joint"))
for k, (name, vals) in enumerate((("free space", (.5, .35, .03, .12)), ("in contact", (.08, .37, .4, .15)))):
    y = 5 - 4.6 * k; x = 90
    txt(89, y, name, 10.5, ha="right")
    for (c, n), v in zip(ex, vals):
        ax.add_patch(Rectangle((x, y - 1.4), 22 * v, 2.8, fc=tint(c, .75), ec="white", lw=1.5, zorder=4)); x += 22 * v
x = 90
for c, n in ex:
    ax.add_patch(Rectangle((x, -5.6), 1.4, 1.4, fc=tint(c, .75), zorder=4)); txt(x + 1.9, -4.9, n, 9.2, MUTE, ha="left"); x += 6.4
txt(115.5, 5.2, "$\\mathcal{L} = \\mathcal{L}_{flow} + \\lambda_{1} H(\\mathrm{phase}\\,|\\,\\mathrm{expert}) + \\lambda_{2}(\\log E - H(\\mathrm{expert}))$", 10.8, ha="left")
txt(115.5, .6, "Routing must differ between phases. Which expert\nserves which phase is decided by the flow loss.", 10, MUTE, ha="left", linespacing=1.35)
txt(115.5, -4.9, "Bars and weights are illustrative, not measured.", 9.2, MUTE, ha="left", style="italic")

for ext in ("png", "svg", "pdf"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=200)
