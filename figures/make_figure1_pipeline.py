"""Figure 1: GCRO pipeline (two-column width).

Query-side stages (retrieval, KG construction, entity inventory) run once per
query and are independent of the candidate budget N. The candidate generator is
external (self-consistency pool in the main experiments). Per-candidate features
are scored by the frozen linear weight vector; the top-scoring candidate wins.

Regenerates: 论文20260908内容/figure1_v2.{png,pdf}
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'serif', 'font.size': 8.2})

fig, ax = plt.subplots(figsize=(7.16, 3.35))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.set_axis_off()

EC, FC_EMPT, FC_FILL = 'black', 'white', '#ececec'

def box(x, y, w, h, text, fc=FC_FILL, ec=EC, lw=0.9, fs=None, ls='-', bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35',
                                fc=fc, ec=ec, lw=lw, linestyle=ls,
                                mutation_aspect=0.45))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs or 8.2, fontweight='bold' if bold else 'normal', linespacing=1.25)

def arrow(x1, y1, x2, y2, style='-|>', lw=0.9, ls='-', color=EC, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, lw=lw,
                                 linestyle=ls, color=color, mutation_scale=11,
                                 connectionstyle=f'arc3,rad={rad}'))

# ---- query-side (once per query) ----
band = FancyBboxPatch((1.0, 30.5), 98, 13.6, boxstyle='round,pad=0.4',
                      fc='#f7f7f7', ec='#999999', lw=0.7, linestyle=(0, (4, 3)),
                      mutation_aspect=0.45)
ax.add_patch(band)
ax.text(2.6, 42.4, 'once per query (independent of $N$)', fontsize=7.6,
        style='italic', color='#444444', ha='left', va='center')

box(3, 33, 13, 7.2, 'Question\n$q$', bold=True)
box(20, 33, 15.5, 7.2, 'BM25 retrieval\ntop-5 docs $\\mathcal{D}_q$')
box(40, 33, 17, 7.2, 'KG extraction\n(Qwen2.5-7B)')
box(61.5, 33, 16.5, 7.2, 'Knowledge graph\n$G=(V,E)$', fc=FC_EMPT, lw=1.2)
box(83, 33, 15, 7.2, 'Entity inventory\n+ query subgraph', fs=7.8)

arrow(16.2, 36.6, 19.7, 36.6); arrow(35.8, 36.6, 39.7, 36.6)
arrow(57.3, 36.6, 61.2, 36.6); arrow(78.3, 36.6, 82.7, 36.6)

# ---- external candidate pool ----
pool = FancyBboxPatch((3, 12.5), 24, 13, boxstyle='round,pad=0.4',
                      fc='#ffffff', ec='#555555', lw=1.0, linestyle=(0, (5, 3)),
                      mutation_aspect=0.45)
ax.add_patch(pool)
ax.text(15, 23.7, 'external candidate generator', fontsize=7.6, ha='center',
        va='center', style='italic', color='#444444')
for i, y in enumerate((19.8, 17.4, 15.0)):
    ax.add_patch(FancyBboxPatch((5.5, y), 5.6, 1.9, boxstyle='round,pad=0.18',
                                fc='#ececec', ec='black', lw=0.6, mutation_aspect=0.45))
    ax.text(13.8, y + 0.95, f'$a_{{{i+1}}}$', fontsize=8, ha='left', va='center')
ax.text(20.5, 16.6, r'$\vdots$', fontsize=10, ha='left', va='center')
ax.text(15, 13.7, 'self-consistency pool ($N{=}5/15/30$)', fontsize=7.4,
        ha='center', va='center', color='#444444')

# ---- scoring chain ----
box(41.5, 14.5, 20.5, 9.5,
    'feature vector $\\varphi(a_i)$\n'
    r'$S_{\mathrm{doc}},\,S_{\mathrm{graph}},\,S_{\mathrm{path}},\,S_{\mathrm{cite}}$' + '\n'
    r'$P_{\mathrm{unsup}},\,P_{\mathrm{struct}},\,P_{\mathrm{verb}}$', fs=7.6)
box(68, 14.5, 14.5, 9.5, 'linear score\n$\\hat{w}^{\\top}\\varphi(a_i)$', fs=7.9)
box(68, 14.5, 14.5, 9.5, '', fc='none', ec='none')  # spacer no-op

box(86.5, 14.5, 11.5, 9.5, r'$\arg\max_i$' + '\nAnswer $a^{*}$', bold=True, fs=8.0)

arrow(27.4, 19.2, 41.1, 19.2)
arrow(62.3, 19.2, 67.6, 19.2)
arrow(82.8, 19.2, 86.1, 19.2)

# entity inventory / subgraph -> features (vertical adjudication arrow)
arrow(90.5, 32.7, 90.5, 24.3, lw=1.2)
ax.text(92.0, 28.5, 'graph-side\nevidence', fontsize=7.4, ha='left', va='center',
        color='#444444', rotation=90)

# per-candidate label
ax.text(51.7, 11.6, 'per candidate ($\\times N$)', fontsize=7.6, style='italic',
        color='#444444', ha='center')

# retrieval -> pool context (docs feed the generator too)
arrow(27.7, 33.0, 15.0, 25.8, rad=-0.25, ls=(0, (2.5, 2)))
ax.text(24.3, 30.4, 'docs as context', fontsize=7.2, color='#444444',
        ha='center', va='center', rotation=-38)

fig.tight_layout(pad=0.3)
out = '/home/gaiyiming/Paper/论文20260908内容/figure1_v2'
fig.savefig(out + '.png', dpi=300, bbox_inches='tight')
fig.savefig(out + '.pdf', bbox_inches='tight')
print('written', out + '.png / .pdf')
