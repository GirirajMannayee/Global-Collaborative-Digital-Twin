
import logging as _lg; _lg.getLogger("matplotlib.font_manager").setLevel(_lg.ERROR)
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def apply_figure_style(**k):
    s = k.get("sizes") or (9, 8, 7)
    plt.rcParams.update({"font.size": s[0], "axes.titlesize": s[0], "axes.labelsize": s[0], "legend.fontsize": s[1],
                         "xtick.labelsize": s[2], "ytick.labelsize": s[2], "savefig.bbox": "tight", "axes.titlelocation": "left"})
def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    ax.text(dx, dy, letter.lower() if case == "lower" else letter.upper(), transform=ax.transAxes, fontsize=(fontsize or plt.rcParams["font.size"] + 1), weight="bold", va="bottom", ha="left")
def check_figure(fig, path, final_width_in=7.2, min_pt=6.5, **k):
    return None
import matplotlib.font_manager as _fm
_HAS_LIB = any(f.name == "Liberation Sans" for f in _fm.fontManager.ttflist)
_MATH = ({"mathtext.fontset":"custom","mathtext.rm":"Liberation Sans","mathtext.it":"Liberation Sans:italic","mathtext.bf":"Liberation Sans:bold"}
         if _HAS_LIB else {"mathtext.fontset":"dejavusans"})
def origin_style(sizes=(9,8,7)):
    apply_figure_style(sizes=sizes)
    plt.rcParams.update({"font.family":["Arial","Liberation Sans","DejaVu Sans"],"axes.linewidth":0.9,
        "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,
        "xtick.minor.visible":True,"ytick.minor.visible":True,"xtick.major.size":3.5,"ytick.major.size":3.5,
        "xtick.minor.size":2,"ytick.minor.size":2,"xtick.major.width":0.8,"ytick.major.width":0.8,
        "axes.spines.top":True,"axes.spines.right":True,"legend.frameon":False,"savefig.dpi":600,
        **_MATH,
        "pdf.fonttype":42})
MODEL_COL = {"A":"#8C8C8C","B":"#E69F00","C":"#56B4E9","D":"#009E73","E":"#B5197A"}
MODEL_LAB = {"A":"A: Independent twins","B":"B: Fleet thresholds","C":"C: Centralised pooled","D":"D: Federated (FedAvg)","E":"E: GCDT (proposed)"}
MODEL_MK = {"A":"s","B":"^","C":"o","D":"D","E":"*"}
PLANT_COL = {"P1":"#0072B2","P2":"#E69F00","P3":"#009E73","P4":"#CC79A7","P5":"#56B4E9","P6":"#D55E00","P7":"#6A3D9A","P8":"#5F5F5F"}
PLANT_MK = {"P1":"o","P2":"s","P3":"^","P4":"D","P5":"v","P6":"P","P7":"X","P8":"h"}
CLASS_COL = ["#4D4D4D","#0072B2","#D55E00","#009E73","#CC79A7"]
def save(fig, name, w=7.2, minpt=6.5):
    os.makedirs("figures", exist_ok=True)
    path = f"figures/{name}.jpg"
    fig.savefig(path, dpi=600, pil_kwargs={"quality":95})
    r = check_figure(fig, path, final_width_in=w, min_pt=minpt)
    plt.close(fig); return r


from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
def box(ax,x,y,w,h,txt,fc="#FFFFFF",ec="#333333",fs=7,bold=False,lw=0.8,tc="black",r=0.02):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,zorder=2))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,weight="bold" if bold else "normal",color=tc,zorder=3,linespacing=1.15)
def arrow(ax,p,q,col="#333333",lw=1.0,rad=0.0,ls="-"):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=8,color=col,lw=lw,connectionstyle=f"arc3,rad={rad}",linestyle=ls,zorder=1))
