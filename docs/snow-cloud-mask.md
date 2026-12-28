# Snow and cloud mask (#6)

The February 2023 post images contain snow and cloud. `pick_dates` chooses the clearest date, but it does not say which pixels are unusable.
`damagelens.mask` marks those pixels so that they are left out of predictions and scores: they become "no prediction", not "no damage".

Every number below is pixel level and comes from the JSON files in [`snow-cloud-mask/`](snow-cloud-mask/).

```bash
uv run damagelens-mask calibrate                                  # grid search, then one score on the holdout tiles
uv run damagelens-mask grid-check                                 # would a wider grid help? (tune tiles only)
uv run damagelens-mask effect --model runs/kate_robust/model.pt   # effect on a model's predictions
uv run damagelens-mask figure --out docs/figures/snow_cloud_mask.png
uv run damagelens-summarize ... --snow-mask docs/snow-cloud-mask/calibration.json   # use it; damagelens-eval has the same option
```

## Method

A pixel is masked when it is bright, close to grey and locally smooth, and belongs to a large enough connected region.
Missing mosaic pixels (0, 0, 0) are masked too. Only the post image is used by default; `--mask-pre` in `damagelens-summarize` adds the pre image.

## Reference set

Eight 512 px tiles at 0.5 m from Maxar Open Data: four from cloudy scenes and four urban. Half are for tuning, half are the holdout.
Scene ids, dates and centres are pinned in `reference/snowcloud/manifest.json`; the polygons are in `reference/snowcloud/annotations/`.

**Who drew the polygons:** Claude Opus 5.6 drafted seven tiles from the images, without looking at the mask output. İbrahim reviewed, corrected and approved them.
İbrahim drew `antakya-south-a` and part of `nurdagi-a` by hand. The drafted tiles carry `drafted_by` in the manifest.
Areas where snow, haze and ground could not be told apart are marked `unsure` and are not scored.

## Choosing the parameters

324 combinations were scored on the four tune tiles. A combination was allowed only if it hides at most 1 % of the damage pixels of KATE-CD **validation**; 263 passed.

| parameter | chosen |
|---|---|
| `bright` (minimum channel above) | 150 |
| `grey` (channel spread below) | 20 |
| `smooth` (local standard deviation below) | 0.08 |
| `min_area` (px) | 1600 |
| `grow` (px) | 0 |

Tune F1 is 0.958, and 0.02 % of the KATE-CD validation damage pixels are hidden.
Every chosen value lies on the edge of the grid, so a wider grid was tried on the tune tiles only. Its best F1 is 0.965, with `grey` 15 and the other four values unchanged.
The gain is small and the holdout had already been scored, so the parameters were kept.

## Result on the holdout tiles

| mask | precision | recall | F1 | usable bright pixels hidden |
|---|---|---|---|---|
| **chosen parameters** | 0.967 | 0.758 | **0.850** | 14.8 % |
| first prototype | 0.832 | 0.464 | 0.596 | 40.0 % |
| `snow_cloud_fraction` rule, per pixel | 0.694 | 0.452 | 0.548 | 60.1 % |

"Usable bright pixels" are the white roofs, concrete and light rubble drawn as `bright` in the reference.

![Mask against the reference](figures/snow_cloud_mask.png)

- **Thick cloud works, thin dark haze does not.** Recall is 0.915 on `islahiye-a` and 0.459 on `antakya-south-b`, where much of the haze is darker than the brightness threshold.
- **Large, smooth, white surfaces are still masked.** In `kahramanmaras-044` the mask hides 7,699 of 34,945 usable bright pixels, mostly on one large pale surface. In `antakya-037` it hides none.

## Effect on damage predictions (`kate_robust`)

| data | masked pixels | F1 without mask | F1 with mask | predicted damage hidden |
|---|---|---|---|---|
| KATE-CD validation (44 tiles) | 1.7 % | 0.510 | 0.510 | < 0.01 % |
| raw Maxar, Kahramanmaraş centre | 1.5 % | – | – | 0 % |
| raw Maxar, Antakya centre | 0.1 % | – | – | 0 % |

**The mask does not improve the damage score on this data.** It removes no predicted damage in the two raw scenes, so it does not show that snow or cloud causes false damage there.
The model marks only 0.07 % (Kahramanmaraş) and 0.01 % (Antakya) of the raw pixels as damaged, so there is little for the mask to remove. That is the known domain gap; the effect should be measured again after fine-tuning on raw Maxar labels.
What the mask does provide is that unusable pixels are reported as "no prediction" instead of silently counting as undamaged.

## Limits

- **Snow is barely tested.** The holdout tiles contain no snow polygons. The tune tiles have 12,361 snow pixels, most of them in `kahramanmaras-west`, where 80 % are masked. The holdout score is a cloud score.
- The set is small (eight tiles), so the scores depend strongly on single tiles.
- The reference is one person's review of machine-drafted polygons, not independent hand labelling.
- KATE-CD test was not used for tuning and is not reported here. An early pipeline check with the prototype parameters did run on it; nothing was chosen from that run.
