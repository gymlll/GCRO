"""Figure 2: Standard RAG (top) versus graph-conditioned answer selection (bottom).

Same retrieved evidence in both rows. In standard RAG the (optional) graph would
shape the prompt context; in GCRO the graph never touches the context — it
adjudicates among candidates after generation.

Regenerates: 论文20260908内容/figure2_v2.{png,pdf}
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'serif', 'font.size': 8.0})

fig, ax = plt.subplots(figsize=(3.5, 3.15))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_axis_off()

def box(x, y, w, h, text, fc='#ececec', ec='black', lw=0.8, fs=7.4, ls='-', bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35',
                                fc=fc, ec=ec, lw=lw, linestyle=ls, mutation_aspect=0.5))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.2)

def arrow(x1, y1, x2, y2, lw=0.8, ls='-', rad=0.0, color='black'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', lw=lw,
                                 linestyle=ls, color=color, mutation_scale=9,
                                 connectionstyle=f'arc3,rad={rad}'))

# ---------- (a) standard RAG ----------
ax.text(2, 95, '(a) Standard RAG', fontsize=8.2, fontweight='bold', ha='left')
box(2, 80, 16, 9, 'Question', bold=True)
box(24, 80, 20, 9, 'BM25 top-5\n(retrieved docs)')
box(50, 80, 24, 9, 'LLM\n(docs stuffed into context)', fs=7.1)
box(80, 80, 18, 9, 'Answer', fc='white', lw=1.1, bold=True)
arrow(18.5, 84.5, 23.5, 84.5); arrow(44.5, 84.5, 49.5, 84.5); arrow(74.5, 84.5, 79.5, 84.5)

# ---------- (b) GCRO ----------
ax.text(2, 68, '(b) GCRO (this work)', fontsize=8.2, fontweight='bold', ha='left')
box(2, 52, 16, 9, 'Question', bold=True)
box(24, 52, 20, 9, 'BM25 top-5\n(same docs)', fc='white', lw=1.1)
box(50, 58.5, 24, 9, 'candidate pool\n(same context, $N$ samples)', fs=7.1)
box(80, 55.5, 18, 9, 'Answer', fc='white', lw=1.1, bold=True)

arrow(18.5, 56.5, 23.5, 56.5)
arrow(44.5, 57.5, 49.5, 61.5, rad=0.15)          # docs -> generation (context unchanged)
arrow(74.5, 61.0, 79.8, 58.8, rad=0.12)          # pool -> adjudicated answer

# graph branch
box(24, 33, 20, 9, 'knowledge graph\nfrom the same docs', fs=7.1)
arrow(34, 51.7, 34, 42.4)                        # docs -> KG
box(50, 33, 24, 9, 'graph-conditioned\nscoring of each candidate', fs=7.1)
arrow(44.5, 37.5, 49.5, 37.5)                    # KG -> scorer
arrow(62, 58.2, 62, 42.4, rad=0.0, ls=(0, (2.5, 2)))  # pool -> scorer (dashed: candidates read-only)
ax.text(63.5, 50.0, 'adjudicate', fontsize=7.0, color='#444444', rotation=90,
        ha='left', va='center')
arrow(74.5, 36.2, 86, 32.6, rad=-0.25, lw=1.1)   # scorer -> answer (selection)
ax.text(76.5, 30.2, 'selects $a^{*}$', fontsize=7.0, color='#444444', ha='center')

# key contrast note
ax.text(50, 20, 'the graph never modifies the prompt;\nit only scores the generated candidates',
        fontsize=7.4, style='italic', ha='center', va='center', color='#333333')

fig.tight_layout(pad=0.25)
out = '/home/gaiyiming/Paper/论文20260908内容/figure2_v2'
fig.savefig(out + '.png', dpi=300, bbox_inches='tight')
fig.savefig(out + '.pdf', bbox_inches='tight')
print('written', out + '.png / .pdf')
