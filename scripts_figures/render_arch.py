"""Arch B. Tensor dimensions, residual branches, training loss and nested fusion."""
from line10_fig_style_lock import WIDTH_MM, INK, canvas, finish
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

BLUE, MINT, AMBER, ROSE = "#1D4E89", "#126E5D", "#925008", "#962D34"
BG = {BLUE: "#EAF2FA", MINT: "#E6F5F1", AMBER: "#FEF4E6", ROSE: "#FBECEB", INK: "#F1F4F5"}

def render():
    height = 479
    width = WIDTH_MM * 72 / 25.4
    fig = canvas(height * 25.4 / 72)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, s, size=7, color=INK, bold=False, align="center"):
        ax.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha=align, va="center", linespacing=1.28, zorder=5)

    def box(x, y, w, h, s, color=INK, *, bold=False, white=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.8",
                                    lw=.75, ec=color, fc="white" if white else BG[color], zorder=2))
        label(x+w/2, y+h/2, s, color=color if bold else INK, bold=bold)

    def wire(points, color, dashed=False):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, lw=.8, ls="--" if dashed else "-", zorder=2.5)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", lw=.8,
                                    color=color, mutation_scale=6.5, shrinkA=0, shrinkB=.6, zorder=3))

    def operator(x, y, s, col):
        ax.add_patch(Circle((x,y), 5.5, lw=.8, ec=col, fc="white", zorder=2))
        label(x,y,s,8,col,True)

    def heading(x,y,letter,title):
        label(x,y,letter,11,INK,True,"left")
        label(x+14,y,title,8.8,INK,True,"left")

    heading(8,12,"a","Factorized NeuralCHANS (M4) computational graph")
    label(441,12,"Tensor shapes [batch, width]",7,align="right")

    # All three additive branches combine a scaled nonlinear head and a linear skip.
    def skip(y, top, col, dim):
        wire([(83,y-9),(88,y-9),(88,top),(343,top),(343,y-5.5)],col,True)
        label(218,top-6,"Linear skip ("+dim+" → 1)",color=col)

    def inputbox(y, name, body, col):
        box(8,y-19,75,38,"",col)
        label(45.5,y-12,name,7.5,col,True)
        label(45.5,y+5,body)

    y=54
    inputbox(y,"Pool  [B, dp]","Climate · 1-km cover\nRescue · context",BLUE)
    box(94,y-14,91,28,"Drop(0.2) → Lin(128)\nLN → GELU → Drop(0.3)",BLUE)
    box(200,y-14,88,28,"Lin(64) → LN → GELU\nLinear(64 → 1)",BLUE)
    box(299,y-9,31,18,"× αp",BLUE,bold=True,white=True)
    for l,r in [(83,94),(185,200),(288,299),(330,337.5)]:
        wire([(l,y),(r,y)],BLUE)
    label(192.5,y+20,"[B, 128]",color=BLUE)
    operator(343,y,"+",BLUE)
    skip(y,32,BLUE,"dp")

    y=119
    inputbox(y,"Micro  [B, 246]","e10, e150, Δe (192)\nGeom (14), struct (40)",MINT)
    box(94,y-15,58,30,"Drop(0.25)\nLin(246 → 128)\nLN → GELU",MINT)
    box(162,y-15,51,30,"ResBlock\n(d = 128)",MINT,bold=True)
    operator(227,y,"×",MINT)
    box(241,y-16,58,32,"LN → GELU\nLin(128 → 32)\nGELU → Lin(1)",MINT)
    box(307,y-9,25,18,"× αm",MINT,bold=True,white=True)
    for l,r in [(83,94),(152,162),(213,221.5),(232.5,241),(299,307),(332,337.5)]:
        wire([(l,y),(r,y)],MINT)
    label(157,y+21,"[B, 128]",color=MINT)
    operator(343,y,"+",MINT)
    skip(y,95,MINT,"246")

    y=165
    inputbox(y,"Gate  [B, 46]","1-km cover\nRescue kernels",AMBER)
    box(94,y-12,77,24,"Linear(46 → 128)\ng = σ(·)",AMBER)
    box(188,y-9,48,18,"0.5 + g",AMBER,bold=True,white=True)
    wire([(83,y),(94,y)],AMBER)
    wire([(171,y),(188,y)],AMBER)
    wire([(227,156),(227,124.5)],AMBER)
    label(240,146,"[B, 128] elementwise gate",color=AMBER,align="left")

    y=216
    inputbox(y,"CHANS  [B, dc]","Land use · GPW\n25-km percolation",ROSE)
    box(94,y-15,90,30,"Drop(0.15) → Lin(64)\nLN → GELU → Drop(0.3)",ROSE)
    box(194,y-15,44,30,"ResBlock\n(d = 64)",ROSE,bold=True)
    box(247,y-15,53,30,"LN → GELU\nLin(64 → 1)",ROSE)
    box(308,y-9,25,18,"× αc",ROSE,bold=True,white=True)
    for l,r in [(83,94),(184,194),(238,247),(300,308),(333,337.5)]:
        wire([(l,y),(r,y)],ROSE)
    label(189,y+21,"[B, 64]",color=ROSE)
    operator(343,y,"+",ROSE)
    skip(y,193,ROSE,"dc")

    box(376,121,67,55,"",INK,white=True)
    label(409.5,132,"Output  [B, 1]",7.5,INK,True)
    label(409.5,153,"ŷ = b₀ + Φ\n+ Ψ − Ω",8.2,INK,True)
    for rail,turn,entry,col,symbol in [(54,369,135,BLUE,"+Φ"),(119,360,148,MINT,"+Ψ"),(216,368,163,ROSE,"−Ω")]:
        wire([(348.5,rail),(turn,rail),(turn,entry),(376,entry)],col)
        label(357,rail-7,symbol,color=col,bold=True)

    # Unrolled residual block, shared by the 128- and 64-dimensional branches.
    box(8,250,435,44,"",INK)
    label(16,260,"ResBlock(d)",7.5,INK,True,"left")
    starts = [(15,85,"LN → GELU → Drop(p)"),(113,65,"Linear(d → d)"),
              (191,85,"LN → GELU → Drop(p)"),(289,76,"Linear(d → d) × 0.5")]
    for x,w,s in starts:
        box(x,272,w,15,s,white=True)
    for l,r in [(100,113),(178,191),(276,289),(365,386.5)]:
        wire([(l,279.5),(r,279.5)],INK)
    wire([(78,264),(392,264),(392,274)],INK)
    wire([(78,264),(78,272)],INK)
    operator(392,279.5,"+",INK)
    wire([(397.5,279.5),(411,279.5)],INK)
    label(425,279.5,"out")

    heading(8,310,"b","Study-deconfounded loss")
    heading(233,310,"c","Nested hybrid distillation (M5)")
    label(8,326,"24 studies per mini-batch",7.5,align="left")
    label(8,343,"L = MSE(pool) / σp² + 1.5 MSE(Ms ŷ, Ms y) / σw²",7,align="left")
    label(8,354,"      + 0.25 Lrank + 0.20 MSE(mean Φs, mean ys) / σp²",7,align="left")
    for top,title,detail,col in [
        (365,"Study centering  Ms","Subtract the study mean in each mini-batch.",BLUE),
        (401,"Pairwise softplus rank","For within-study Δy > 0: wij · softplus(−3 Δŷij).",MINT),
        (437,"Regularization and validation","AdamW: lr 1.2e−3, wd 0.04 · 5 inner folds × 3 seeds",AMBER)]:
        box(8,top,210,30,"",col)
        label(15,top+9,title,7.5,col,True,"left")
        label(15,top+21,detail,7,align="left")

    label(233,326,"Teachers fitted within each outer training fold",7.5,align="left")
    teachers=[("1-km CHANS Ridge",BLUE),("M1  10-m struct. Ridge + GBDT",BLUE),
              ("M2  10-m AlphaEarth probe",MINT),("M3  10-m full PCA GBDT",MINT),
              ("M4 RS-only · BioTIME zero-shot",AMBER),("M4  Factorized NeuralCHANS",ROSE)]
    for i,(s,col) in enumerate(teachers):
        ty=341+i*23
        box(233,ty-8,107,16,s,col)
        wire([(340,ty),(358,398.5)],col)
    box(358,369,85,60,"",INK)
    label(400.5,379,"M5 hybrid fusion",7.5,INK,True)
    label(400.5,405,"Ridge NNLS, w ≥ 0\nInner-CV λ\n{0, 0.5, 1.5, 3}",7)
    label(339,473,"Outer test folds used in training: 0",7,align="center")
    return fig

if __name__ == "__main__":
    finish(render(), "arch")

