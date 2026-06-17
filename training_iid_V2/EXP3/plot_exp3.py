"""
EXP3 Figures
EXP3_6: domain_num  → 8 vertical bar charts  (4 models per figure)
EXP3_7: persona_num → 5 dumbbell/dot charts  (4 models per figure)
Output: EXP3_6/figures/  &  EXP3_7/figures/  @ 600 DPI PDF
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

ROOT   = os.path.dirname(os.path.abspath(__file__))
DIR6   = os.path.join(ROOT, 'EXP3_6', 'figures')
DIR7   = os.path.join(ROOT, 'EXP3_7', 'figures')
os.makedirs(DIR6, exist_ok=True)
os.makedirs(DIR7, exist_ok=True)

# ── Global Style (plt.md) ─────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'DejaVu Serif',
    'font.size':         16,
    'font.weight':       'bold',
    'axes.titlesize':    24,
    'axes.titleweight':  'bold',
    'axes.labelsize':    20,
    'axes.labelweight':  'bold',
    'xtick.labelsize':   16,
    'ytick.labelsize':   16,
    'legend.fontsize':   15,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.linewidth':    0.8,
    'xtick.direction':   'in',
    'ytick.direction':   'in',
    'pdf.fonttype':      42,
    'ps.fonttype':       42,
    'figure.facecolor':  '#FFFFFF',
    'axes.facecolor':    '#FFFFFF',
})

OCEAN = {
    'sea_foam':    '#bfdfd2',
    'deep_teal':   '#53999d',
    'ocean_blue':  '#4098ac',
    'sky_blue':    '#7cc0ce',
    'beach_sand':  '#dcc992',
    'sunset_coral':'#ecb66b',
    'coral_reef':  '#ec9e59',
    'deep_coral':  '#ec8e5a',
}
SPINE_CLR  = '#000000'
LIGHT_GRAY = '#CCCCCC'

def setup_ax(ax, grid_axis='y'):
    ax.spines['left'].set_color(SPINE_CLR);   ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_color(SPINE_CLR); ax.spines['bottom'].set_linewidth(0.8)
    ax.spines['top'].set_visible(False);      ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', colors=SPINE_CLR, width=0.8, direction='in', labelsize=16)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=LIGHT_GRAY, linestyle='--', linewidth=0.5, zorder=0)

def savefig(fig, path):
    fig.savefig(path, dpi=600, bbox_inches='tight', format='pdf')
    plt.close(fig)
    print(f'  Saved: {path}')


# ══════════════════════════════════════════════════════════════════════════════
# EXP3_6  Data — domain_num
# ══════════════════════════════════════════════════════════════════════════════
MODELS_6 = ['Our Method', 'GLM-5', 'Qwen2.5-72B', 'Qwen3-32B']

# (domain_num, our_method, glm5, qwen25_72b, qwen3_32b)
DATA_6 = [
    (1, 0.4953, 0.4524, 0.4350, 0.4370),
    (2, 0.4967, 0.4545, 0.4503, 0.4564),
    (3, 0.5354, 0.5136, 0.4979, 0.5100),
    (4, 0.5738, 0.5063, 0.5143, 0.5325),
    (5, 0.5665, 0.5298, 0.5393, 0.5529),
    (6, 0.5949, 0.5331, 0.5710, 0.5640),
    (7, 0.5940, 0.5508, 0.5620, 0.5526),
    (8, 0.6283, 0.6349, 0.6414, 0.6184),
]

# Colors per model (Our Method gets ocean_blue, baselines get warm tones)
COLORS_6 = [
    OCEAN['ocean_blue'],
    OCEAN['sunset_coral'],
    OCEAN['coral_reef'],
    OCEAN['deep_teal'],
]

# ── EXP3_6: one vertical bar chart per domain_num ────────────────────────────
print('\n── EXP3_6: Domain Num Bar Charts ──')

for row in DATA_6:
    domain_num = row[0]
    accs = list(row[1:])

    fig, ax = plt.subplots(figsize=(8, 6.5))
    setup_ax(ax)

    x = np.arange(len(MODELS_6))
    bars = ax.bar(x, accs, color=COLORS_6, edgecolor=SPINE_CLR,
                  linewidth=0.8, width=0.52, zorder=2)

    # 数值标签
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + 0.004,
                f'{val:.4f}',
                ha='center', va='bottom',
                fontsize=16, fontweight='bold', color='#333333')

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS_6, fontsize=16, fontweight='bold')

    # adaptive y 轴：根据当前图数据自动计算
    y_pad = (max(accs) - min(accs)) * 0.35
    ax.set_ylim(min(accs) - y_pad, max(accs) + y_pad)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
    ax.set_ylabel('Accuracy', fontsize=20, fontweight='bold')
    ax.set_title(f'# Train Domains = {domain_num}', fontsize=24, fontweight='bold')

    plt.tight_layout()
    savefig(fig, os.path.join(DIR6, f'domain_{domain_num}.pdf'))


# ══════════════════════════════════════════════════════════════════════════════
# EXP3_7  Data — persona_num
# ══════════════════════════════════════════════════════════════════════════════
MODELS_7 = ['Our Method', 'GLM-5', 'Qwen2.5-72B', 'Qwen3-32B']

# (train_num, test_num, our_method, glm5, qwen25_72b, qwen3_32b)
DATA_7 = [
    (10, 52, 0.4893, 0.4893, 0.4798, 0.5115),
    (20, 42, 0.5457, 0.5005, 0.4738, 0.5195),
    (30, 32, 0.5624, 0.5217, 0.4891, 0.5380),
    (40, 22, 0.5460, 0.4874, 0.4661, 0.4884),
    (50, 12, 0.5596, 0.5072, 0.4747, 0.5181),
]

# Colors per model — same mapping as EXP3_6 for consistency
COLORS_7 = [
    OCEAN['ocean_blue'],
    OCEAN['sunset_coral'],
    OCEAN['coral_reef'],
    OCEAN['deep_teal'],
]

# Markers: Our Method = filled star, baselines = filled circles
MARKERS_7 = ['*', 'o', 'o', 'o']
SIZES_7   = [260, 120, 120, 120]

all_accs_7 = [row[2:] for row in DATA_7]
x_min_7 = min(v for row in all_accs_7 for v in row)
x_max_7 = max(v for row in all_accs_7 for v in row)
x_lo = x_min_7 - 0.012
x_hi = x_max_7 + 0.012

# ── EXP3_7: one lollipop chart per persona_num ───────────────────────────────
print('\n── EXP3_7: Persona Num Lollipop Charts ──')

for row in DATA_7:
    train_num, test_num = row[0], row[1]
    accs = list(row[2:])

    fig, ax = plt.subplots(figsize=(6.4, 6.5));   ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_color(SPINE_CLR); ax.spines['bottom'].set_linewidth(0.8)
    ax.spines['top'].set_visible(False);      ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', colors=SPINE_CLR, width=0.8, direction='in', labelsize=16)
    ax.tick_params(axis='y', left=False, labelleft=False)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=LIGHT_GRAY, linestyle='--', linewidth=0.5, zorder=0)

    y_pos = np.arange(len(MODELS_7))

    # adaptive x 范围
    data_span = max(accs) - min(accs)
    x_pad_l = data_span * 0.6
    x_lo = min(accs) - x_pad_l
    x_hi = accs[0] + 0.06     # Our Method acc + 0.06

    for i, (model, acc, color) in enumerate(zip(MODELS_7, accs, COLORS_7)):
        is_ours = (i == 0)

        # 棒棒糖茎线
        ax.plot([x_lo, acc], [i, i],
                color=color, linewidth=2.0,
                solid_capstyle='round', zorder=2)

        # 端点
        if is_ours:
            ax.scatter(acc, i, marker='*', s=420,
                       color='#F5C518', edgecolors='#B8860B',
                       linewidths=0.9, zorder=5)
        else:
            ax.scatter(acc, i, facecolors='white', edgecolors=color,
                       s=130, linewidths=1.8, zorder=4)

        # 模型名：线的正上方，左对齐从 x_lo 开始
        ax.text(x_lo, i + 0.22, model,
                va='bottom', ha='left',
                fontsize=16, fontweight='bold', color='#333333')

        # 数值：端点右侧
        ax.text(acc + data_span * 0.15, i, f'{acc:.4f}',
                va='center', ha='left',
                fontsize=16, fontweight='bold', color='#333333')

    ax.set_ylim(-0.6, len(MODELS_7) - 0.4)
    ax.set_xlim(x_lo, x_hi)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
    ax.set_xlabel('Accuracy', fontsize=20, fontweight='bold')
    ax.set_title(f'# Train Personas = {train_num}',
                 fontsize=24, fontweight='bold')

    plt.tight_layout()
    savefig(fig, os.path.join(DIR7, f'persona_{train_num}.pdf'))

print('\nAll 13 figures saved.')
