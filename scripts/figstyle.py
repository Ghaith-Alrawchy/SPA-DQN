"""Shared figure settings: fonts, sizes and the light-blue frame used for every figure of the paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "normal", "savefig.dpi": 400, "savefig.bbox": "tight",
                     "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42})


def add_frame(path, pad=40, width=8, colour=(143, 184, 224)):
    from PIL import Image, ImageDraw
    im = Image.open(path).convert("RGB"); W, H = im.size
    out = Image.new("RGB", (W + 2 * (pad + width), H + 2 * (pad + width)), "white"); out.paste(im, (pad + width, pad + width))
    ImageDraw.Draw(out).rectangle([0, 0, out.width - 1, out.height - 1], outline=colour, width=width)
    out.save(path, quality=95, dpi=(400, 400))
