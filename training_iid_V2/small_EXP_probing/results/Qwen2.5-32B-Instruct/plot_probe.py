#!/usr/bin/env python3
"""
Plot layer-wise probe accuracy for Qwen2.5-32B-Instruct.
Style follows plt.md (Ocean palette, DejaVu Serif, 600 DPI PDF).

Improvements over v1:
- Smoothed trend lines (Gaussian) over faint raw lines
- Onset/peak annotated with top arrows, not bottom text
- Legend moved outside plot (right side), no overlap
- Stronger color contrast between conditions
- Subtle shaded region for "late layers" (last 25%)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import gaussian_filter1d
from pathlib import Path

# ---------------------------------------------------------------------------
# Global style (plt.md spec)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'font.family':       'DejaVu Serif',
    'font.size':         16,
    'font.weight':       'bold',
    'axes.titlesize':    22,
    'axes.titleweight':  'bold',
    'axes.labelsize':    20,
    'axes.labelweight':  'bold',
    'xtick.labelsize':   16,
    'ytick.labelsize':   16,
    'legend.fontsize':   14,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.linewidth':    0.8,
    'xtick.direction':   'in',
    'ytick.direction':   'in',
    'pdf.fonttype':      42,
    'ps.fonttype':       42,
    'figure.facecolor':  '#FFFFFF',
    'axes.facecolor':    '#FFFFFF',
    'mathtext.fontset':  'dejavuserif',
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

# Cold baselines vs warm LH conditions — maximally separated
COND_COLOR = {
    'C_None':  '#888888',           # mid gray
    'C_Ctrl':  OCEAN['deep_teal'],  # cold teal
    'C_LH':    OCEAN['coral_reef'], # warm orange
    'C_LH+F':  '#b03a2e',           # deep red
}
COND_ORDER = ['C_None', 'C_Ctrl', 'C_LH', 'C_LH+F']
COND_LABEL = {
    'C_None':  r'$C_{\mathrm{None}}$',
    'C_Ctrl':  r'$C_{\mathrm{Ctrl}}$',
    'C_LH':    r'$C_{\mathrm{LH}}$',
    'C_LH+F':  r'$C_{\mathrm{LH+F}}$',
}
SMOOTH_SIGMA = 2.5


def setup_ax(ax):
    ax.spines['left'].set_color('#000000')
    ax.spines['bottom'].set_color('#000000')
    ax.tick_params(axis='both', colors='#000000', width=0.8)
    ax.grid(axis='y', color='#E0E0E0', linestyle='--', linewidth=0.5, zorder=0)


def annotate_vline(ax, x, label, color, y_arrow, y_text, side='right'):
    """Draw a vertical dashed line with a top arrow annotation."""
    ax.axvline(x, color=color, linestyle='--', linewidth=1.0, alpha=0.6, zorder=1)
    offset = 1.2 if side == 'right' else -1.2
    ax.annotate(
        label,
        xy=(x, y_arrow), xycoords='data',
        xytext=(x + offset * 4, y_text), textcoords='data',
        fontsize=13, fontweight='bold', color=color,
        ha='left' if side == 'right' else 'right',
        arrowprops=dict(arrowstyle='->', color=color, lw=1.2),
    )


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).parent
df = pd.read_csv(RESULTS_DIR / "probe_results.csv")
pivot = df.pivot(index='layer', columns='condition', values='accuracy')
layers = pivot.index.to_numpy()
N_LAYERS = len(layers)

gap = pivot['C_LH'].to_numpy() - pivot['C_Ctrl'].to_numpy()
onset_mask = gap > 0.05
onset_layer = int(np.where(onset_mask)[0][0]) if onset_mask.any() else None
peak_layer  = int(np.argmax(gap))
peak_gap    = float(gap.max())
# Chance: mean of 1/n_options across all test instances (mixed 2/3/4/5/6-option questions)
chance      = 0.2115

print(f"Onset layer : {onset_layer}")
print(f"Peak layer  : {peak_layer}  gap={peak_gap*100:.1f}%")

# ---------------------------------------------------------------------------
# Figure 1: Probe accuracy curves
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6.5))
setup_ax(ax)

# Shaded "late layers" region (last 25%) — label at top-right inside
late_start = int(N_LAYERS * 0.75)
ax.axvspan(late_start, N_LAYERS - 1, color='#F2F2F2', zorder=0)

# Chance line
ax.axhline(chance, color='#BBBBBB', linestyle=':', linewidth=1.4,
           zorder=1, label=f'Chance ({chance:.1%})')

# Raw (faint) + smoothed (bold) lines
smoothed = {}
for cond in COND_ORDER:
    raw = pivot[cond].to_numpy()
    sm  = gaussian_filter1d(raw, sigma=SMOOTH_SIGMA)
    smoothed[cond] = sm
    color = COND_COLOR[cond]
    ax.plot(layers, raw, color=color, linewidth=0.7, alpha=0.20, zorder=2)
    ax.plot(layers, sm,  color=color, linewidth=2.4, alpha=1.0,
            label=COND_LABEL[cond], zorder=3)

y_min = pivot.min().min()
y_max = pivot.max().max()
y_range = y_max - y_min

# Onset annotation — dot on C_LH (orange), arrow text in blue
if onset_layer is not None:
    ax.axvline(onset_layer, color=OCEAN['ocean_blue'], linestyle='--',
               linewidth=1.0, alpha=0.55, zorder=1)
    y_tip = smoothed['C_LH'][onset_layer]
    ax.scatter([onset_layer], [y_tip], color=OCEAN['coral_reef'],
               s=55, zorder=6, clip_on=False)
    ax.annotate(
        f'Onset L={onset_layer}',
        xy=(onset_layer, y_tip),
        xytext=(onset_layer + 4, y_tip + y_range * 0.30),
        fontsize=13, fontweight='bold', color=OCEAN['ocean_blue'],
        ha='left', va='bottom',
        arrowprops=dict(arrowstyle='->', color=OCEAN['ocean_blue'],
                        lw=1.3, connectionstyle='arc3,rad=-0.2'),
    )

# Peak annotation — dot on C_LH at peak, arrow from upper-left
ax.axvline(peak_layer, color='#b03a2e', linestyle='--',
           linewidth=1.0, alpha=0.55, zorder=1)
y_tip_lh = smoothed['C_LH'][peak_layer]
ax.scatter([peak_layer], [y_tip_lh], color=OCEAN['coral_reef'],
           s=55, zorder=6, clip_on=False)
ax.annotate(
    f'Peak gap L={peak_layer} ({peak_gap*100:.1f}%)',
    xy=(peak_layer, y_tip_lh),
    xytext=(peak_layer - 14, y_tip_lh + y_range * 0.22),
    fontsize=13, fontweight='bold', color='#b03a2e',
    ha='center', va='bottom',
    arrowprops=dict(arrowstyle='->', color='#b03a2e',
                    lw=1.3, connectionstyle='arc3,rad=0.2'),
)

# "Late layers" label
ax.text(late_start + 0.8, y_min + y_range * 0.03,
        'Late\nlayers', fontsize=11, color='#AAAAAA',
        fontweight='bold', va='bottom', ha='left')

ax.set_xlabel('Layer')
ax.set_ylabel('Balanced Accuracy')
ax.set_title('Layer-wise Probe Accuracy',
             fontsize=18, fontweight='bold', family='DejaVu Serif', pad=48)
ax.set_xlim(0, N_LAYERS - 1)
ax.set_ylim(y_min - y_range * 0.18, y_max + y_range * 0.18)

# Legend: horizontal, below the title
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12),
          ncol=5, frameon=False, handlelength=1.6,
          columnspacing=1.0, handletextpad=0.5)

plt.tight_layout()
out1 = RESULTS_DIR / "probe_accuracy.pdf"
fig.savefig(out1, dpi=600, bbox_inches='tight')
print(f"Saved: {out1}")
plt.close()

# ---------------------------------------------------------------------------
# Figure 2: Gap curve (C_LH - C_Ctrl)
# ---------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(9, 6.5))
setup_ax(ax2)

gap_smooth = gaussian_filter1d(gap * 100, sigma=SMOOTH_SIGMA)

ax2.fill_between(layers, gap * 100, 0,
                 where=(gap > 0),
                 color=OCEAN['sunset_coral'], alpha=0.18, zorder=0)
ax2.fill_between(layers, gap * 100, 0,
                 where=(gap > 0.05),
                 color=OCEAN['coral_reef'], alpha=0.30, zorder=0)

# Raw faint + smoothed bold
ax2.plot(layers, gap * 100, color=OCEAN['deep_coral'],
         linewidth=0.8, alpha=0.3, zorder=2)
ax2.plot(layers, gap_smooth, color=OCEAN['deep_coral'],
         linewidth=2.4, zorder=3, label=r'$C_{\mathrm{LH}} - C_{\mathrm{Ctrl}}$ (smoothed)')

ax2.axhline(5, color='#888888', linestyle=':', linewidth=1.4,
            label='5% threshold', zorder=1)
ax2.axhline(0, color='#000000', linewidth=0.6, alpha=0.3, zorder=1)

if onset_layer is not None:
    ax2.axvline(onset_layer, color=OCEAN['ocean_blue'], linestyle='--',
                linewidth=1.0, alpha=0.7, zorder=1)
    ax2.text(onset_layer + 0.8, gap_smooth.max() * 0.60,
             f'Onset\nL={onset_layer}',
             color=OCEAN['ocean_blue'], fontsize=13, fontweight='bold',
             va='top')

ax2.axvline(peak_layer, color='#b03a2e', linestyle='--',
            linewidth=1.0, alpha=0.8, zorder=1)
ax2.text(peak_layer - 1.2, gap_smooth.max() * 0.95,
         f'Peak L={peak_layer}\n({peak_gap*100:.1f}%)',
         color='#b03a2e', fontsize=13, fontweight='bold', ha='right')

ax2.set_xlabel('Layer')
ax2.set_ylabel('Accuracy Gap (%)')
ax2.set_title(r'Life History Signal: $C_{\mathrm{LH}} - C_{\mathrm{Ctrl}}$')
ax2.set_xlim(0, N_LAYERS - 1)
ax2.legend(loc='upper left', frameon=False)

plt.tight_layout()
out2 = RESULTS_DIR / "probe_gap.pdf"
fig2.savefig(out2, dpi=600, bbox_inches='tight')
print(f"Saved: {out2}")
plt.close()
