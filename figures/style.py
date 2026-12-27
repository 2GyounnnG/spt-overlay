"""Common look of the paper's figures. Claude, 2026-12-26."""
import os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = Path(os.environ.get("SPT_FIGURE_OUTPUT", HERE / "rendered"))

def load_data(name):
    with (DATA / name).open() as stream:
        return json.load(stream)

plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Liberation Sans","Arial","Helvetica","DejaVu Sans"],"font.size":7.5,"axes.titlesize":8.5,"axes.labelsize":8,"legend.fontsize":7.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"xtick.major.width":.7,"ytick.major.width":.7,"xtick.major.size":3,"ytick.major.size":3,"axes.titlelocation":"left","legend.frameon":False,"pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":300,"axes.unicode_minus":True,"mathtext.fontset":"custom","mathtext.rm":"Liberation Sans","mathtext.it":"Liberation Sans:italic","mathtext.bf":"Liberation Sans:bold"})
FILM,ZERO,OLD,SECOND,GREY,TRUTH,TWO="#D55E00","#0072B2","#E0A100","#222222","#7A7A7A","#000000","#B0508A"; BAND="#E8EEF3"
def letter(fig,x,y,s): fig.text(x,y,s,fontsize=11,fontweight="bold",ha="left",va="bottom")
def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{name}.pdf")
    fig.savefig(OUTPUT / f"{name}.png", dpi=200)
    print("saved", name)
