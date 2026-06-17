#!/usr/bin/env python3
"""
Plot gap curves separately:
  probe_gap2.pdf — C_LH - C_Ctrl
  probe_gap3.pdf — C_LH - C_None
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from pathlib import Path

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
    'deep_teal':    '#53999d',
    'ocean_blue':   '#4098ac',
    'sky_blue':     '#7cc0ce',
    'sunset_coral': '#ecb66b',
    'coral_reef':   '#ec9e59',
    'deep_coral':   '#ec8e5a',
}

SMOOTH_SIGMA = 2.5

def setup_ax(ax):
    ax.spines['left'].set_color('#000000')
    ax.spines['bottom'].set_color('#000000')
    ax.tick_params(axis='both', colors='#000000', width=0.8)
    ax.grid(axis='y', color='#E0E0E0', linestyle='--', linewidth=0.5, zorder=0)


def plot_gap(ax, layers, gap_raw, gap_sm, fill_color, line_color,
             onset_layer, peak_layer, peak_gap, label):
    ax.fill_between(layers, gap_raw * 100, 0,
                    where=(gap_raw > 0),
                    color=fill_color, alpha=0.15, zorder=0)
    ax.plot(layers, gap_raw * 100, color=line_color,
            linewidth=0.7, alpha=0.25, zorder=2)
    ax.plot(layers, gap_sm, color=line_color, linewidth=2.4,
            zorder=3, label=label)
    ax.axhline(5,  color='#888888', linestyle=':', linewidth=1.4,
               label='5% threshold', zorder=1)
    ax.axhline(0,  color='#000000', linewidth=0.6, alpha=0.3, zorder=1)

    if onset_layer is not None:
        ax.axvline(onset_layer, color=OCEAN['ocean_blue'], linestyle='--',
                   linewidth=1.0, alpha=0.65, zorder=1)
        ax.text(onset_layer + 0.8, gap_sm.max() * 0.62,
                f'Onset\nL={onset_layer}',
                color=OCEAN['ocean_blue'], fontsize=13, fontweight='bold', va='top')

    ax.axvline(peak_layer, color='#b03a2e', linestyle='--',
               linewidth=1.0, alpha=0.65, zorder=1)
    ax.text(peak_layer - 1.5, gap_sm.max() * 0.96,
            f'Peak L={peak_layer}\n({peak_gap*100:.1f}%)',
            color='#b03a2e', fontsize=13, fontweight='bold', ha='right')

    ax.set_xlabel('Layer')
    ax.set_ylabel('Accuracy Gap (%)')
    ax.set_xlim(0, len(layers) - 1)
    ax.legend(loc='upper left', frameon=False)


# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).parent
df    = pd.read_csv(RESULTS_DIR / "probe_results.csv")
pivot = df.pivot(index='layer', columns='condition', values='accuracy')
layers = pivot.index.to_numpy()

gap_ctrl = (pivot['C_LH'] - pivot['C_Ctrl']).to_numpy()
gap_none = (pivot['C_LH'] - pivot['C_None']).to_numpy()

gap_ctrl_sm = gaussian_filter1d(gap_ctrl * 100, sigma=SMOOTH_SIGMA)
gap_none_sm = gaussian_filter1d(gap_none * 100, sigma=SMOOTH_SIGMA)

onset_mask_ctrl  = gap_ctrl > 0.05
onset_layer_ctrl = int(np.where(onset_mask_ctrl)[0][0]) if onset_mask_ctrl.any() else None
peak_layer_ctrl  = int(np.argmax(gap_ctrl))
peak_gap_ctrl    = float(gap_ctrl.max())

onset_mask_none  = gap_none > 0.05
onset_layer_none = int(np.where(onset_mask_none)[0][0]) if onset_mask_none.any() else None
peak_layer_none  = int(np.argmax(gap_none))
peak_gap_none    = float(gap_none.max())

# ---------------------------------------------------------------------------
# Figure 1: C_LH - C_Ctrl  →  probe_gap2.pdf
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6.5))
setup_ax(ax)
plot_gap(ax, layers, gap_ctrl, gap_ctrl_sm,
         OCEAN['coral_reef'], OCEAN['deep_coral'],
         onset_layer_ctrl, peak_layer_ctrl, peak_gap_ctrl,
         r'$C_{\mathrm{LH}} - C_{\mathrm{Ctrl}}$')
ax.set_title(r'Life History Signal: $C_{\mathrm{LH}} - C_{\mathrm{Ctrl}}$')
plt.tight_layout()
out = RESULTS_DIR / "probe_gap2.pdf"
fig.savefig(out, dpi=600, bbox_inches='tight')
print(f"Saved: {out}")
plt.close()

# ---------------------------------------------------------------------------
# Figure 2: C_LH - C_None  →  probe_gap3.pdf
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6.5))
setup_ax(ax)
plot_gap(ax, layers, gap_none, gap_none_sm,
         OCEAN['sky_blue'], OCEAN['deep_teal'],
         onset_layer_none, peak_layer_none, peak_gap_none,
         r'$C_{\mathrm{LH}} - C_{\mathrm{None}}$')
ax.set_title(r'Life History Signal: $C_{\mathrm{LH}} - C_{\mathrm{None}}$')
plt.tight_layout()
out = RESULTS_DIR / "probe_gap3.pdf"
fig.savefig(out, dpi=600, bbox_inches='tight')
print(f"Saved: {out}")
plt.close()
