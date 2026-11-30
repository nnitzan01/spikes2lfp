"""Reframed manuscript figures with short legends, as one PDF (preliminary drafts for internal review)."""
import sys
from pathlib import Path

from PIL import Image
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer

FIG = Path(sys.argv[1])
OUT = Path(sys.argv[2])

styles = getSampleStyleSheet()
title = ParagraphStyle('t', parent=styles['Title'], fontSize=16, leading=20, alignment=TA_LEFT, spaceAfter=6)
h = ParagraphStyle('h', parent=styles['Heading2'], fontSize=11.5, leading=14, spaceBefore=2, spaceAfter=4)
body = ParagraphStyle('b', parent=styles['Normal'], fontSize=8.6, leading=11, spaceAfter=3)
note = ParagraphStyle('n', parent=body, textColor='#7a4b00', backColor='#fff6e5', borderPadding=3, spaceBefore=3, spaceAfter=5)

LEGENDS = {
    'fig2': ('Figure 2 | Model comparison and performance (v1 Figure 3, updated)', [
        '<b>A</b> Network schematic: v1 Figure 3A (placeholder; to be redrawn for the causal CNN).',
        '<b>B</b> Held-out broadband LFP (black) and predictions (red) from one VISp channel (session 1044385384, channel 5, the v1 example), '
        'for the current-bin linear model used in v1, a linear model with 1 s of spike history, and the CNN. The stretch is at the '
        '90th percentile of fit among the stretches of the test block. Test R² for this channel over the whole test block: 0.19, 0.65, 0.76.',
        '<b>C</b> Broadband R² by aligned channel for the active task (test block, black) and passive replay (blue); mean ± SEM, 89 sessions. '
        'Red dashed lines: layer 4 borders.',
        '<b>D</b> Targets schematic: v1 Figure 3D (placeholder).',
        '<b>E</b> Example predictions of broadband and the eight band-power envelopes on the same channel; each trace scaled by its 99th percentile.',
        '<b>F</b> Test R² by aligned channel and target (mean, 89 sessions).',
        '<b>G</b> R² after smoothing target and prediction (4-250 ms), per band envelope (mean ± SEM). Dotted: spikes shifted by 30-120 s '
        '(null). The slow modulation of 100-400 Hz power is predicted (R² ≈ 0.5 at 250 ms; 0.87-0.93 above the shift null, 48/48 mice).',
        '<b>H</b> As F, with target and prediction smoothed over 250 ms.',
        '<b>I</b> R² at 250 ms smoothing for models retrained on all units (black) or without the units within 100 µm of the channel '
        '(grey); dots are sessions. The high-band R² remains (100-200 Hz 0.50 vs 0.49; 200-400 Hz 0.52 vs 0.45): not spike bleed-through.']),
    'fig3': ('Figure 3 | The prediction is trial-specific, not a stimulus clock, and needs spike history more than nonlinearity', [
        '<b>a</b> Test R² (median over pooled channels; dots are sessions) of the ridge with the current bin only, with 1 s history, '
        'with 1 s history plus stimulus and behaviour inputs, stimulus and behaviour alone, the CNN-LSTM, an LSTM only, and the CNN. '
        'Black broadband, blue 0.5-4 Hz. Adding spike history raises the ridge from 0.20 to 0.60 (broadband).',
        '<b>b</b> CNN minus the 1 s ridge, per session: +0.086 broadband, +0.18 at 0.5-4 Hz, +0.15 at 4-8 Hz (48/48 mice each, '
        'q < 1e-13). The CNN-LSTM gains much less (+0.03 broadband).',
        '<b>c</b> Model R² (0.69 broadband) against the stimulus clock (condition-average template, 0.37), the model given spikes from another '
        'presentation of the same image (0.15), and spikes shifted by 30-120 s.',
        '<b>d</b> Model vs template R², broadband: model higher in 89/89 sessions (48/48 mice; +0.29).',
        '<b>e</b> Template R² vs model R² with spikes swapped between presentations of the same image: below the template in every session '
        '(−0.25; 48/48 mice); the prediction depends on the single-trial spikes.']),
    'fig4': ('Figure 4 | Region removal: VISp carries the broadband LFP, the other visual areas the 4-25 Hz envelopes', [
        '<b>a</b> Fraction of the full R² lost when each region’s units are replaced by their training mean (inference), per band; dots '
        'are sessions.',
        '<b>b</b> Fraction lost when the model is retrained without the region (broadband, 0.5-4, 4-8 Hz).',
        '<b>c</b> VISp minus other visual cortex, per session (grey) and median (black: inference; red: retrained). Inference: +0.35 broadband '
        '(42/48 mice), +0.01 at 0.5-4 Hz (n.s.), −0.18 at 4-8 Hz, −0.43 at 8-12 Hz, −0.28 at 12-25 Hz. Retrained: VISp leads broadband '
        '(+0.08, 45/48 mice) and weakly at 0.5-4 Hz (+0.05, q 0.02).',
        '<b>d-e</b> Fraction of each channel’s R² lost when VISp (d) or the other visual areas (e) are removed, by depth; mean ± SEM over '
        'sessions, 3-channel smoothing; grey ≈ layer 4.',
        '<b>f</b> Single areas: fraction of R² lost (black broadband, green 4-8 Hz).']),
    'fig5': ('Figure 5 | Laminar profile of each source’s contribution: VISp carries the L4 sink; the LGN positive control fails', [
        '<b>a</b> Median CSD (image onset, broadband) of the recorded LFP, the prediction, and the exact Shapley contribution of VISp, the '
        'other visual areas, LGN and LP (red = sink; channels relative to the L4 centre). The prediction reproduces the recorded CSD.',
        '<b>b</b> Fraction of each contribution’s CSD power (early window) in L2/3, L4 and L5/6, next to the projection density '
        'of each source’s axons in VISp layers (Allen Mouse Connectivity Atlas).',
        '<b>c</b> L4 fraction relative to VISp, per session (black early, grey late): other visual − VISp −0.07 early (q 0.054) and −0.11 late '
        '(7/48 mice above 0, q 2e-7).',
        '<b>d</b> Correlation of predicted and recorded CSD, 0-750 ms (median 0.88).']),
    'fig6': ('Figure 6 | Contributions are trial-specific; the hippocampus contributes through timing only', [
        '<b>a-b</b> R² lost when a region is removed vs when only its single-trial timing is removed (its spikes swapped between '
        'presentations of the same image), broadband; dots are sessions. On the identity line all of the contribution is trial-specific.',
        '<b>c</b> Trial-specific fraction (swapped / removed) per region (colour broadband, grey 0.5-4 Hz): 0.6-0.7 for cortex; 1.9 for '
        'hippocampus, whose mistimed spikes hurt more than its absence (swapped − removed +0.022, 47/48 mice). Same in the CNN-LSTM.',
        '<b>d</b> Shapley contributions of each region to the layer 4 broadband LFP after image onset (median, IQR shaded).',
        '<b>e</b> Normalised magnitude of each region’s contribution (solid) and its own firing (dotted), VISp and other visual cortex.',
        '<b>f</b> Extra delay of the other visual areas’ contribution behind their own firing, relative to VISp’s, over the whole flash '
        'cycle (+34 ms, 40/48 mice) and while the image is on (+28 ms, 39/48 mice).']),
    'fig7': ('Figure 7 | Experience: shared images on the novel vs the familiar day', [
        '<b>a-d</b> Contribution at layer 4 (a, c) and firing rate (b, d) of the other visual areas (a, b) and VISp (c, d) after the '
        'images shown on both days, on the familiar (blue) and novel (red) day; median and IQR over 41 mice.',
        '<b>e-f</b> Per mouse, the novel-familiar change in contribution against the change in evoked firing, per window.',
        '<b>g-h</b> The change in contribution not explained by the change in firing (regression residual), with the intercept and its '
        'bootstrap CI.']),
    'fig8': ('Figure 8 | Which neurons the prediction relies on', [
        '<b>a</b> Ground-truth simulation (recorded spike trains, 4 generative models, 30 draws each): finding the true '
        'drivers (AUC) by mean-baseline attribution, ridge weight, spike-LFP correlation, stLFP and firing rate.',
        '<b>b</b> Real data: R² lost (4-8 Hz, inference) when the top units by each measure are removed; median over 89 sessions, IQR for '
        'attribution. Mean-baseline attribution beats the ridge weight by +0.024 broadband, +0.082 at 0.5-4 Hz and +0.076 at 4-8 Hz '
        '(45-48/48 mice).',
        '<b>c</b> Firing-rate control: test-block attribution of each top unit (selected on the training block) against the closest-rate '
        'unit of its own area (672 pairs within 25%).',
        '<b>d</b> Area mean |attribution per spike| of the higher visual areas against their anatomical hierarchy score; grey dots are '
        'session × area.',
        '<b>e</b> VISp units by layer: |attribution per spike| at the layer 4 channels (session medians).',
        '<b>f</b> Rank stability of unit attribution across model initialisations (seeds 1-2 vs 0; 89 sessions): Spearman 0.96 / 0.92 / 0.90, '
        'top-10% Jaccard 0.80 / 0.69 / 0.63 (broadband / 0.5-4 / 4-8 Hz).']),
}
NOTES = {
    'fig2': 'Panels A and D are the v1 schematics, to be inserted.',
    'fig3': 'The CNN is now the main model. Its gain over the ridge is much larger than the CNN-LSTM’s, so the nonlinear-model case '
            'rests on the CNN; claims about the biology are kept only where the CNN and the CNN-LSTM agree.',
    'fig4': 'Changed from v2: at 0.5-4 Hz VISp and the other visual areas are tied in the CNN (the CNN-LSTM gave the other visual areas '
            'the slow band). With equal unit counts per region (robustness run), a VISp unit outweighs an other-visual unit in every band '
            '(log10 ratio +0.40 / +0.25 / +0.25, 47-48/48 mice, both models): the other areas win the envelopes by unit numbers.',
    'fig5': '<b>The LGN positive control fails.</b> LGN’s contribution has no stronger layer-4 sink than VISp’s (L4 fraction 0.34 vs '
            '0.38), although its axons target L4 (0.55). The laminar profile of a contribution therefore does not show where a source’s '
            'axons end; the anatomy-match claim is dropped.',
    'fig6': 'Panels a-c come from the region-clock analysis, panels d-f from the Shapley event contributions. Within the hippocampus, '
            'DG’s trial-specific contribution is about twice CA1’s in both models.',
    'fig7': '<b>Weak in v3.</b> Only the post-image window survives for the other visual areas (intercept −0.034 [−0.062, −0.008]); '
            'VISp shows nothing. The robust novelty result is in the hippocampus instead (about 35% smaller contribution on the novel day, '
            'both models, after unit-count and rate controls; REVISION_STATUS section 4). Candidate to replace this figure.',
    'fig8': '<b>Panel d no longer holds well.</b> The per-session hierarchy gradient is −0.175 [−0.25, 0.00] (16/48 mice above 0, '
            'p 0.04; v2 −0.33, p 7e-9); mixed-model slope −0.019, p 0.02. Not model independent; candidate to move to the supplement or drop.',
}


def page_image(path, max_w, max_h):
    w, hgt = Image.open(path).size
    scale = min(max_w / w, max_h / hgt)
    return RLImage(str(path), width=w * scale, height=hgt * scale)


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=12 * mm, bottomMargin=12 * mm,
                        title='Reframed figures (preliminary)', author='Nitzan, Ji & Buzsaki')
W, H = A4[0] - 28 * mm, A4[1] - 24 * mm
story = [Paragraph('Local and network sources of the laminar field potential in mouse visual cortex', title),
         Paragraph('Preliminary main figures of the reframed manuscript, with short legends. Drafts for judging the story, not '
                   'final layout. All panels come from the 89-session v3 results (causal dilated CNN, blocked split, mean-baseline '
                   'attribution); "sessions" are 89 sessions from 48 mice.', body),
         Spacer(1, 6),
         Paragraph('Figure 1 | Experimental design', h),
         Paragraph('v1 Figure 1, unchanged: recording configuration and signal flow across the visual hierarchy, example LFP and '
                   'spikes, recording locations, change-detection task, and session structure (active task, receptive-field '
                   'mapping, spontaneous epoch, passive replay).', body),
         Paragraph('Text check: the number of mice is 48, not 58.', note),
         Spacer(1, 6),
         Paragraph('Order', h)]
for key, (t, _) in LEGENDS.items():
    story.append(Paragraph(t, body))
story.append(PageBreak())
for key, (t, panels) in LEGENDS.items():
    story.append(Paragraph(t, h))
    story.append(page_image(FIG / f'{key}.png', W, H * 0.62))
    story.append(Spacer(1, 4))
    if key in NOTES:
        story.append(Paragraph(NOTES[key], note))
    for p in panels:
        story.append(Paragraph(p, body))
    story.append(PageBreak())
doc.build(story)
print('saved', OUT)
