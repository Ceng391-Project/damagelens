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
- **Raw-scene accuracy is therefore not settled.** The "median 12–16 px misregistration" quoted in the README comes from the unwindowed `phase`, which the KATE-CD experiment shows to be unreliable.
- **Next step (still open in #5):** mark a few tie points (corners of buildings or roads) by hand on about 10 raw tiles to get a real reference.

## Recommendation

- On KATE-CD the Hann window is about three times as often correct to within 1 px, so it is the better estimator where the answer can be checked. On raw Maxar it is not yet shown to be better (more rejections, lower gradient correlation), so switch only after the tie-point check above.
- Do not switch the default of `register_phase` yet. The labelling tool rebuilds tiles from the manifest with the current registration, and Bora's annotations are drawn on those tiles. Changing the default would move the pre images under existing labels. The window is therefore opt-in (`window=True`) until the team decides.
- ORB + RANSAC in its current form is not usable on cross-season Maxar pairs. Its one advantage, handling rotation, matters little here: the Maxar ARD imagery is orthorectified, so rotation between dates is not expected.
- `damagelens-eval --register orb` now exists, so the effect on model F1 can be measured once a checkpoint is available. Note that the CPU-only venv makes training slow.

## Not done yet

- **Residual shift on raw Maxar against a real reference.** Mark tie points, then score every method against them:

```bash
uv run damagelens-tiepoints --area antakya-center          # 5 tiles; repeat for kahramanmaras-center
uv run damagelens-align-compare --tiepoints kahramanmaras-center antakya-center --out runs/align_compare/tiepoints
```

  Choose ground-level points that are visible on both dates: road markings, kerb corners, corners of walls at ground level, manholes. Do not use roof corners or the tops of tall objects, because their position moves with the viewing angle (parallax), not with misregistration. Mark 4–8 points spread over the tile (clicking in PRE zooms both panels in), and press `s` if the tile has no reliable points. The points are saved to `labels/<area>/tiepoints/` (committed). `best_translation` in the output is the lowest residual any translation-only method can reach on that tile.
- **Effect on model F1.** No trained checkpoint is available locally. Once one is, run:

```bash
uv run damagelens-eval --model <model.pt> --shifts 0 8 16 --register phase
uv run damagelens-eval --model <model.pt> --shifts 0 8 16 --register orb
```
