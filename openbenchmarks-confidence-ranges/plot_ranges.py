import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=json.load(open("ci.json"))
INK="#1f2328"; MUTED="#59636e"; DOT="#2557a7"; BAR="#9fb6dd"; GRID="#e6e8eb"
def chart(rows, title, sub, xlim, fname, theirs=None):
    rows=rows[::-1]
    fig,ax=plt.subplots(figsize=(8.5,0.32*len(rows)+1.4),dpi=150)
    for i,r in enumerate(rows):
        name,val,lo,hi=r[0],r[1],r[-2],r[-1]
        ax.plot([lo,hi],[i,i],color=BAR,lw=5,solid_capstyle="round",zorder=1)
        if theirs: ax.plot([val-r[2],val+r[2]],[i,i],color=DOT,lw=2,zorder=2)
        ax.scatter([val],[i],s=34,color=DOT,edgecolor="white",linewidth=1.5,zorder=3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=8.5,color=INK)
    ax.set_xlim(*xlim); ax.tick_params(axis="x",labelsize=8.5,colors=MUTED); ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",color=GRID,lw=0.8); ax.set_axisbelow(True)
    for s in ["top","right","left"]: ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.text(0.01,0.985,title,fontsize=11.5,fontweight="bold",color=INK,va="top")
    fig.text(0.01,0.985-0.33/ (0.32*len(rows)+1.4),sub,fontsize=8.5,color=MUTED,va="top")
    fig.tight_layout(rect=(0,0,1,1-0.62/(0.32*len(rows)+1.4)))
    fig.savefig(fname,facecolor="white"); plt.close(fig)
chart(d["fact"],"Factual lookup: accuracy with 95% ranges (300 questions)",
      "Dot = published accuracy. Bar = 95% range from question sampling (Wilson interval).",(86,100.5),"factual_lookup_ranges.png")
chart(d["hard"],"Hard retrieval, search & fetch: published ± vs 95% range (100 tasks)",
      "Dark line = published ± (spread over 3 runs). Light bar = 95% range from task sampling (Wilson interval).",(30,95),"hard_retrieval_ranges.png",theirs=True)
