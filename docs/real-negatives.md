# Real undamaged negatives (#7)

Every KATE-CD tile contains damage, so a model trained on it never sees an undamaged scene and its false-alarm rate cannot be measured there.
This page adds reviewed undamaged Maxar tiles, uses half of them for training and half for measuring false alarms.

**Result:** the false-alarm rate is now measurable. Training on real negatives lowers it strongly, but mostly because the model flags less of everything. No model here is good at finding damage in raw Antakya imagery.

Every number comes from the JSON files in [`real-negatives/`](real-negatives/) (`mean_std`: mean and sample std over seeds 0–2).

```bash
uv run damagelens-train --name shift_s0 --shift-px 16 --seed 0
uv run damagelens-train --name real_s0 --shift-px 16 --seed 0 --real-negatives gaziantep-west kilis-center
uv run damagelens-train --name both_s0 --shift-px 16 --seed 0 --real-negatives gaziantep-west kilis-center --negatives 200
# same for seeds 1 and 2, then once per model:
uv run damagelens-false-alarm --model runs/real_s0/model.pt runs/real_s1/model.pt runs/real_s2/model.pt --buildings antakya-center \
  --snow-mask docs/snow-cloud-mask/calibration.json --out docs/real-negatives/real.json
```

## Data

Four areas of 1024 m × 1024 m, 16 tiles each, 0.5 m, cut without per-tile registration. Whole cities are kept in one split.

| area | split | reviewed undamaged | skipped |
|---|---|---|---|
| `gaziantep-west` | training | 15 | 1 |
| `kilis-center` | training | 16 | 0 |
| `sanliurfa-center` | false alarms only | 13 | 3 |
| `adana-east` | false alarms only | 16 | 0 |

A tile was skipped when it showed damage or rubble, or when the reviewer was unsure.

**Who marked the tiles:** Claude Opus 5.6 drafted the status of all 64 tiles from the images. İbrahim reviewed them and made the final decision. The manifests carry `drafted_by`.

Detection is checked on the 24 reviewed tiles of `antakya-center`, none of whose tiles were used for training here. A building counts as flagged when at least 20 % of its polygon is predicted as damaged.

## At each model's own threshold

All three models use ±16 px shift augmentation. `shift` is trained on KATE-CD only, `real` adds the 31 real negatives, `both` also adds 200 synthetic ones. Thresholds were chosen on KATE-CD validation. Snow, cloud and missing pixels are left out of the false-alarm rates.

| | `shift` | `real` | `both` |
|---|---|---|---|
| KATE-CD test F1 (38 tiles, pixel level) | 0.560 ± 0.008 | 0.580 ± 0.021 | 0.552 ± 0.003 |
| False alarms, Şanlıurfa (% of pixels) | 2.69 ± 0.38 | 0.43 ± 0.38 | 0.04 ± 0.07 |
| False alarms, Adana (% of pixels) | 1.87 ± 2.64 | 0.05 ± 0.05 | 0.00 ± 0.00 |
| False regions per km², Şanlıurfa | 18.1 ± 2.5 | 4.3 ± 3.8 | 0.4 ± 0.7 |
| False regions per km², Adana | 13.4 ± 14.2 | 1.3 ± 0.6 | 0.0 ± 0.0 |
| Antakya: destroyed buildings flagged (%, n = 114) | 38.0 ± 5.1 | 9.4 ± 3.3 | 1.5 ± 2.5 |
| Antakya: damaged buildings flagged (%, n = 176) | 6.4 ± 2.7 | 0.4 ± 0.3 | 0.0 ± 0.0 |
| Antakya: intact buildings flagged (%, n = 360) | 4.4 ± 1.1 | 0.6 ± 0.3 | 0.0 ± 0.0 |

- False alarms fall with real negatives in both cities and in all three seeds, but so does the share of destroyed buildings that are found.
- KATE-CD test F1 is similar for all three, so it does not show this difference.
- **The baseline is weak too:** `shift` finds only 38 % of the destroyed Antakya buildings.

## At the same false-alarm rate

To separate "better" from "more cautious", each model's threshold was set so that it flags the same share of the pooled Şanlıurfa and Adana pixels. The table shows the destroyed Antakya buildings found (%).
These thresholds are set on the test areas. They describe the trade-off and must not be used as operating points.

| false-alarm rate | `shift` | `real` | `both` |
|---|---|---|---|
| 0.1 % | 2.0 ± 1.8 | 7.3 ± 5.8 | 5.8 ± 4.0 |
| 0.25 % | 6.4 ± 0.5 | 14.3 ± 8.0 | 10.2 ± 5.1 |
| 0.5 % | 15.2 ± 2.2 | 19.0 ± 9.6 | 12.3 ± 5.3 |
| 1 % | 25.7 ± 2.5 | 24.9 ± 8.8 | 16.1 ± 7.6 |
| 2 % | 38.6 ± 6.1 | 34.2 ± 5.8 | 20.5 ± 11.0 |

| | `shift` | `real` | `both` |
|---|---|---|---|
| AUC, destroyed vs intact buildings | 0.82 ± 0.01 | 0.73 ± 0.01 | 0.72 ± 0.06 |

- `real` has the higher mean up to a 0.5 % false-alarm rate, with a large spread between seeds. From 1 % on the advantage is gone.
- Inside Antakya, `shift` separates destroyed from intact buildings best.
- Adding synthetic negatives on top of the real ones did not help.

A possible reason, not tested: every raw Maxar tile in training is undamaged, so the model can learn "raw Maxar means no damage". Training on damaged raw tiles together with these negatives (#3) would test this.

## Limits

- **xBD no-damage buildings, also listed in #7, were not tried.** The models already flag too little on raw Maxar scenes, and xBD did not transfer to Türkiye in earlier runs (F1 0.14 zero-shot, no gain from pretraining; see the main README). This is a judgement, not a measurement.
- The test set is small: 29 undamaged tiles and 114 destroyed buildings from one city.
- KATE-CD has no coordinates, so it may show some of the same Antakya buildings in other images.
- Antakya tiles were aligned tile by tile when they were cut; the undamaged tiles were not.
- Some Antakya tiles may still miss damage polygons (discussed in #3). This can lower or raise the detection numbers.
- "Undamaged" means that no damage is visible at 0.5 m. It is one person's review of machine-drafted marks, not a field survey.
