# Registration: phase correlation vs ORB + RANSAC (#5)

Reproduce (KATE-CD test split plus the two raw Maxar labelling areas; about 20 min on CPU):

```bash
uv run damagelens-align-compare --kate test --maxar kahramanmaras-center antakya-center \
    --out runs/align_compare/all --figure docs/figures/registration_comparison.png
```

The raw Maxar tiles under `labels/*/tiles` are already phase-registered, so the script rebuilds unregistered mosaics
from the dates pinned in each manifest and caches them in `data/maxar_tr/raw/`.

Three methods are compared, each estimating the transform from the pre tile onto the post tile:

| method | what it does |
|---|---|
| `phase` | `register_phase` as used in the pipeline today: phase correlation on grey levels, translation only, rejected above 40 px |
| `phase_hann` | the same, with a Hann window applied to both tiles first (`estimate_shift(..., window=True)`) |
| `orb` | ORB keypoints (1500), cross-checked matches with ratio 0.8, affine model fitted with RANSAC (2 px, ≥ 12 inliers) |

![Registration comparison](figures/registration_comparison.png)

## KATE-CD with an added, known misregistration

**KATE-CD pairs are not perfectly co-registered.** With the window, phase correlation finds an offset of more than 4 px
between the untouched pre and post tiles in 42 % of test tiles (median 4.0 px, maximum 32.8 px).
Without the window, the median offset looks like 0.3 px, but 45 % of those estimates lie exactly on an axis (dx = 0 or dy = 0).
That is the artefact described below, not good co-registration.

This has two consequences:
- We cannot score methods against "zero offset". Instead, each test pre tile is moved by a known transform and we check whether a method's estimate moves by exactly that amount relative to its own estimate on the untouched pair (consistency error).
- It probably explains part of why shift augmentation helped the model: the training labels already contain misregistration.

| added shift (px) | phase: ≤ 1 px | phase_hann: ≤ 1 px | orb: ≤ 1 px | phase_hann median error |
|---|---|---|---|---|
| 2 | 32 % | **76 %** | 24 % | 0.22 px |
| 8 | 24 % | **79 %** | 13 % | 0.19 px |
| 16 | 26 % | **76 %** | 21 % | 0.23 px |
| 32 | 21 % | **66 %** | 18 % | 0.23 px |
| 8 + 2° rotation | 0 % | 0 % | **18 %** | 6.1 px (orb: 1.2 px) |

Notes:
- **The unwindowed `phase` snaps onto an axis.** The tile borders dominate the spectrum, and the correlation peak lands on dx = 0 or dy = 0 in 45 % of the untouched KATE-CD pairs (0 % with the window). So the estimate does not follow the true shift. The Hann window removes this, at about 1.5× the cost (≈ 70 vs ≈ 45 ms per tile).
- **ORB fails on 58 % of KATE-CD tiles** (fewer than 12 RANSAC inliers). When it succeeds, it is the only method that handles rotation, because phase correlation models translation only. It is also 30–50× slower (≈ 2.2 s per tile).
- **Failures of the phase methods** are estimates larger than 40 px, which are rejected (16–21 % with the window).

## Raw Maxar (Kahramanmaraş and Antakya centres, 128 tiles)

There is no ground truth here. We report the failure rate, the estimated shift, and the gain in correlation between the gradient images of pre and post (Sobel, 48 px border ignored).

| method | failed | median shift | median gradient corr. (before: 0.033) | tiles improved | ms / tile |
|---|---|---|---|---|---|
| phase | 32 % | 14.2 px | 0.056 | 74 % | 45 |
| phase_hann | 40 % | 22.4 px | 0.039 | 65 % | 71 |
| orb | **100 %** | – | – | – | 2754 |

- **ORB + RANSAC did not register a single raw tile.** The pre images are from July 2022 (Kahramanmaraş) and December 2022 (Antakya), the post images from 8 February 2023, with different off-nadir angles. Too few descriptor matches survive the ratio test to reach the 12 RANSAC inliers required.
- **The two phase variants disagree on raw tiles.** Both succeeded on 52 tiles, but agree within 2 px on only 12 % of them (median difference 11.8 px). The gradient correlation after alignment is low for every method (< 0.06), so it is a weak proxy.
- **The automatic estimates on raw tiles need a real reference.** The "median 12–16 px misregistration" quoted in the README came from the unwindowed `phase`, which the KATE-CD experiment shows to be unreliable. The next section gives that reference.

## Raw Maxar against hand-marked tie points

On 6 raw tiles (3 per area), 28 ground-level points were clicked in both the pre and the post tile with
`damagelens-tiepoints`. The points are in `labels/<area>/tiepoints/`. Kahramanmaraş tiles 037 and 045 and Antakya tiles 028 and 037 were not marked.
A method's residual on a tile is the median distance (px, 0.5 m GSD) between the aligned pre point and the clicked post point.

| alignment | failed | median residual over tiles (px) |
|---|---|---|
| none (raw pre tile as is) | 0 % | 8.1 |
| `phase` (current pipeline) | 33 % | 9.3 |
| `phase_hann` | 33 % | 20.0 |
| `orb` | 100 % | – |
| one constant shift per scene, from the tie points of the *other* tiles | 0 % | **5.1** |
| best translation for this tile (floor, see below) | 0 % | 4.4 |

- **The true offset is small and almost constant.** On every tile the clicked points give 5.4–9.3 px east and −0.9–3.3 px north-south, in both cities. That is about 3–5 m and looks like one georeferencing offset between the two acquisitions, not a different shift per tile.
- **The floor is about 4 px.** Even the best single translation for a tile leaves 4.4 px (median). This is the limit set by clicking precision on blurry post images, building lean (parallax) and local distortion. No translation-only method can do better here.
- **Per-tile phase correlation does not help on raw Maxar.** The unwindowed `phase` is slightly worse than no alignment (9.3 vs 8.1 px) and rejects a third of the tiles. On Antakya tile 045 it leaves 19 px where the raw tile was off by only 5 px. The Hann window, which wins on KATE-CD, fails worse here: 26–33 px off on two Kahramanmaraş tiles.
- **A single per-scene shift from a few tie points comes close to the floor.** It reaches 5.1 vs 4.4 px, evaluated leave-one-tile-out so it is not scored on its own points.
- **Caveats.** The sample is small: 6 tiles, 28 points, with a clicking uncertainty of a few pixels. The numbers rank the methods; they are not exact accuracies.

## Recommendation

- **For raw Maxar scenes, do not rely on per-tile automatic registration.** Either use one constant shift per scene, estimated from a handful of tie points, or leave the pair unaligned and rely on the model's shift augmentation. Measured residuals of about 5–8 px are well inside the ±16 px the shift-trained model tolerates.
- **On KATE-CD the Hann window is about three times as often correct to within 1 px**, so it remains the better estimator for co-registered benchmark pairs.
- **Do not switch the default of `register_phase` for now.** The labelling tool rebuilds tiles from the manifest with the current registration, and Bora's annotations are drawn on those tiles. Changing the default would move the pre images under existing labels. The window is therefore opt-in (`window=True`) until the team decides.
- **ORB + RANSAC in its current form is not usable on cross-season Maxar pairs.** Its one advantage, handling rotation, matters little here: the Maxar ARD imagery is orthorectified, so rotation between dates is not expected.

## Effect on model F1 (KATE-CD test, pixel level)

Two U-Nets were trained on KATE-CD with `damagelens-train`, on a Colab GPU, one run each, seed 0.
- `kate_base` has no augmentation beyond flips and rotations.
- `kate_robust` adds `--shift-px 16 --negatives 200`.

The decision threshold of each model was chosen on validation (stored in `model.json`). The test pre images are shifted by (px, 0.6·px) and then registered onto post before inference:

```bash
uv run damagelens-eval --model runs/kate_base/model.pt --shifts 0 8 16 [--register phase|phase_hann|orb]
```

| model | registration | F1, no shift | F1, 8 px | F1, 16 px |
|---|---|---|---|---|
| `kate_base` | none | 0.578 | 0.468 | 0.397 |
| `kate_base` | `phase` | 0.579 | 0.553 | 0.538 |
| `kate_base` | `phase_hann` | **0.583** | **0.567** | **0.568** |
| `kate_base` | `orb` | 0.538 | 0.548 | 0.510 |
| `kate_robust` | none | 0.541 | 0.538 | 0.517 |
| `kate_robust` | `phase` | 0.548 | **0.568** | 0.540 |
| `kate_robust` | `phase_hann` | **0.560** | 0.566 | **0.547** |
| `kate_robust` | `orb` | 0.541 | 0.548 | 0.529 |

- **Without registration, misregistration is costly for a model trained without shifts.** `kate_base` drops from 0.578 to 0.397 at 16 px.
- **Registration largely recovers it on KATE-CD.** Phase correlation brings it back to 0.538, and with the Hann window to 0.568, i.e. no loss at all. This matches the synthetic result above.
- **ORB + RANSAC lowers F1 even without any added shift** (0.578 → 0.538). Where it does find a transform, that transform is sometimes wrong, and a wrong warp costs more than not aligning.
- **The shift-augmented model hardly needs registration.** `kate_robust` stays at 0.52–0.54 unaligned up to 16 px, and registration adds at most ≈ 0.03.
- **On raw Maxar, rely on the shift augmentation rather than per-tile registration.** There the tie points show that per-tile registration does not reduce the offset.
- **Caveats.** Each number is one training run on a 38-tile test set, so differences of about 0.01–0.02 are within run-to-run noise (#11). Our `kate_base` reaches 0.578 and `kate_robust` 0.541; the progress report had 0.55 and 0.58 from other runs.

## Not done yet

- **More tie points** would tighten the raw-Maxar numbers. To add some, run:

```bash
uv run damagelens-tiepoints --area kahramanmaras-center --tiles 37 45
uv run damagelens-align-compare --tiepoints kahramanmaras-center antakya-center --out runs/align_compare/tiepoints
```

  Choose ground-level points visible on both dates: road markings, kerb corners, corners of walls at ground level, manholes. Avoid roof corners, the bases of tall buildings and cars. Roof corners and the bases of tall buildings move or are hidden as the viewing angle changes (parallax); cars move between dates.
