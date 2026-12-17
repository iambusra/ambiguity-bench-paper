"""Render the implemented inference/analysis workflow as publication figures."""
from pathlib import Path
import argparse
import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ambiguity-workflow-mpl"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ambiguity-paper-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "ambiguity-paper-cache"))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'build/figures')
OUT = parser.parse_args().out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(4.1, 3.2))
fig.subplots_adjust(left=.015, right=.985, top=.99, bottom=.01)
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis('off')


def box(x, y, title, detail, color, width=.43, height=.13):
    ax.add_patch(FancyBboxPatch((x-width/2,y-height/2), width,height,
                 boxstyle='round,pad=0.008,rounding_size=0.018',
                 linewidth=.85,edgecolor='#4B5563',facecolor=color,zorder=3))
    ax.text(x,y+.018,title,ha='center',va='center',fontsize=9.2,
            fontweight='bold',color='#182B36',zorder=4)
    ax.text(x,y-.026,detail,ha='center',va='center',fontsize=7.9,
            color='#283E4A',zorder=4)


def arrow(start, end):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=10,
                              linewidth=1,color='#4B5563',zorder=2))


box(.5,.91,'Benchmark data','recordings and metadata','#edf1f5',width=.55)
box(.25,.70,'Model inputs','permitted modalities, options','#E4EFF7')
box(.75,.70,'Validated readings','pair identifiers','#EDF0F2')
box(.25,.49,'Model adapters','checkpoint or API formatting','#E4EFF7')
box(.25,.28,'Saved predictions','request identifiers','#E4EFF7')
box(.75,.44,'Scoring','recording and pair outcomes','#F9EADF')
box(.75,.18,'Reports','tables, figures, pair examples','#F9EADF')
arrow((.37,.837),(.25,.773))
arrow((.63,.837),(.75,.773))
arrow((.25,.627),(.25,.563))
arrow((.25,.417),(.25,.353))
arrow((.473,.28),(.527,.44))
arrow((.75,.627),(.75,.513))
arrow((.75,.367),(.75,.253))
fig.savefig(OUT/'system_workflow.png',dpi=240)
fig.savefig(OUT/'system_workflow.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
print('Rendered system_workflow.png and system_workflow.pdf')
