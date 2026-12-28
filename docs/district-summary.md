# Damage per neighbourhood (#12)

> **Preliminary numbers (28 December 2026).** The remaining Antakya tiles are still being labelled (#35, #36, #37) and the model is not fine-tuned on raw Maxar yet (#3).
> Shares, counts and ranking will change. Run the command again and replace the JSON files, the table and the figure when both are done.

`damagelens-summarize` gives damage per 48 m cell. `damagelens-district` gives it per neighbourhood (mahalle) and writes a map page.

```bash
uv run damagelens-district map antakya-center --open    # about 1 min on CPU; add --no-model for hand labels only
uv run damagelens-district boundaries antakya-center    # only for a new area: downloads its boundaries from OpenStreetMap
```

The output goes to `runs/district/<area>/`: `map.html` (one file, works offline), `districts.csv` and `summary.json`.
The numbers below come from the JSON files in [`district-summary/`](district-summary/), copied from those runs.

![District map of Antakya](figures/district_map_antakya.png)

## What is measured

- **Damaged share** is damaged pixels divided by *assessed* pixels in the neighbourhood. The assessed area includes streets, parks and the river, so this is not a share of buildings.
- **Assessed** is the part of the whole neighbourhood that was labelled or predicted. Snow, cloud, missing pixels, skipped tiles and unlabelled tiles are left out: they are unknown, not undamaged.
- **Ranking:** neighbourhoods with less than 25 % assessed are listed but not ranked or coloured. In Antakya, Cebrail would otherwise come first with 29.1 %, from only 7 % of its area. The 25 % limit is our choice, not a calibrated value.
- **Two sources, never mixed:** hand labels (damaged + destroyed, tiles marked done) and the model. The map shows both on the same colour scale.
- Boundaries are OpenStreetMap `admin_level=8` relations, pinned in `reference/districts/`. They cover 98.9 % of the Antakya scene and 74.6 % of the Kahramanmaraş scene.
- Pre and post are not registered here, because per-tile registration does not help on raw Maxar ([alignment.md](alignment.md)). `--register` turns it on.

## Result (preliminary)

Antakya centre, hand labels, pixel level. 24 of 64 tiles are labelled (38 % of the scene).

| neighbourhood | damaged share | destroyed | damaged | assessed |
|---|---|---|---|---|
| General Şükrü Kanatlı | 16.4 % | 45 | 60 | 68 % |
| Haraparası | 14.4 % | 6 | 43 | 47 % |
| Akevler | 10.1 % | 18 | 29 | 35 % |
| all labelled tiles | 12.6 % | 114 | 176 | 38 % |

**The model output cannot be used as a damage map yet.** On the same labelled pixels, where 12.6 % is damaged, `kate_robust` marks 0.02 %.
Over the whole scenes it marks 0.03 % (Antakya) and 0.10 % (Kahramanmaraş). This is the known domain gap (#3).
Kahramanmaraş has no hand labels, so its map shows only the model and says nothing reliable about damage there.
After fine-tuning, pass the new weights with `--model runs/<name>/model.pt`.

## Limits

- Only three neighbourhoods are ranked. More labelled tiles will change the order.
- A building cut by a tile border is drawn once per tile and can be counted twice.
- Labels are drawn on a 2023-02-08 image taken from above: collapsed floors and façade damage can be missed.
- If a model is fine-tuned on the Antakya labels, comparing it with the same labels here is not an evaluation. Use held-out tiles.
- OSM boundaries are volunteer data and were not checked against an official source.
