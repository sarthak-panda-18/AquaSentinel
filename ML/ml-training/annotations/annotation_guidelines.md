# AquaSentinel Annotation Guidelines

## 1. Primary Categories

| Folder | `primary_label` | `relevance` | Description |
| :--- | :--- | :--- | :--- |
| `pipeline_leakage/` | `PIPELINE_LEAKAGE` | `WATER_PROBLEM` | Leaking, spraying, or burst water supply/distribution pipes |
| `tap_faucet_leakage/` | `TAP_FAUCET_LEAKAGE` | `WATER_PROBLEM` | Dripping, broken, or continuously leaking taps/faucets |
| `tank_leakage_overflow/` | `TANK_LEAKAGE_OVERFLOW` | `WATER_PROBLEM` | Overhead/ground water tanks leaking or overflowing |
| `waterlogging_flooding/` | `WATERLOGGING_FLOODING` | `WATER_PROBLEM` | Standing water, flooded streets, or waterlogged areas |
| `drainage_sewage_overflow/` | `DRAINAGE_SEWAGE_OVERFLOW` | `WATER_PROBLEM` | Overflowing storm drains, manholes, or open sewage channels |
| `water_wastage/` | `WATER_WASTAGE` | `WATER_PROBLEM` | Unattended open hydrants, broken sprinklers, wasteful water flow |
| `infrastructure_damage/` | `INFRASTRUCTURE_DAMAGE` | `WATER_PROBLEM` | Damaged valve chambers, collapsed road/pipe structures, sinkholes |
| `normal_water_scene/` | `NORMAL_WATER_SCENE` | `NORMAL_WATER` | Normal water scenes with no infrastructure failure |
| `unrelated/` | `UNRELATED` | `UNRELATED` | Photos/documents unrelated to water or water infrastructure |

## 2. Difficult & Ambiguous Cases

- **Broken pipe actively leaking:** `PIPELINE_LEAKAGE` (`relevance=WATER_PROBLEM`).
- **Normal running tap (e.g. someone washing hands or filling a vessel):** `NORMAL_WATER_SCENE` (`relevance=NORMAL_WATER`), NOT `TAP_FAUCET_LEAKAGE`.
- **Flooded street with standing/accumulated water:** `WATERLOGGING_FLOODING` (`relevance=WATER_PROBLEM`).
- **Wet road after light rain without pooling or drainage failure:** `NORMAL_WATER_SCENE` (`relevance=NORMAL_WATER`).
- **Blue plastic sheet / tarpaulin resembling water:** `UNRELATED` (`relevance=UNRELATED`).
- **Unclear / ambiguous image where the problem cannot be established:** Do NOT force into a problem class. Set `review_status=UNCERTAIN` and `verified=false` so it is excluded from confirmed training until resolved.

## 3. Quality & Severity Rules

- `quality`: `GOOD`, `BLURRY`, `DARK`, `OBSTRUCTED`, `LOW_RESOLUTION`. Dark or blurry real-world incidents should be **kept and flagged**, not silently deleted.
- `severity`: `NONE` (for `NORMAL_WATER_SCENE` / `UNRELATED`), `LOW`, `MEDIUM`, `HIGH`, or `UNKNOWN`.
- `incident_id`: Group multiple photos of the *same* real-world incident under the same `incident_id` so `split_dataset.py` never leaks them across train/validation/test splits.
