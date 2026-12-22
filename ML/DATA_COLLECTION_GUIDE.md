# AquaSentinel — Data Collection Guide (`DATA_COLLECTION_GUIDE.md`)

## 1. Collection Targets (Production Goals)

> **Note:** These are collection goals for building a production-ready dataset, not current dataset counts.

| Category | Folder | Target Images |
| :--- | :--- | ---: |
| Pipeline leakage | `ml-training/dataset/raw/pipeline_leakage/` | 500–700 |
| Tap/faucet leakage | `ml-training/dataset/raw/tap_faucet_leakage/` | 400–600 |
| Tank leakage/overflow | `ml-training/dataset/raw/tank_leakage_overflow/` | 400–600 |
| Waterlogging/flooding | `ml-training/dataset/raw/waterlogging_flooding/` | 500–700 |
| Drainage/sewage overflow | `ml-training/dataset/raw/drainage_sewage_overflow/` | 500–700 |
| Water wastage | `ml-training/dataset/raw/water_wastage/` | 400–600 |
| Infrastructure damage | `ml-training/dataset/raw/infrastructure_damage/` | 400–600 |
| Normal water scenes | `ml-training/dataset/raw/normal_water_scene/` | 800–1,200 |
| Unrelated | `ml-training/dataset/raw/unrelated/` | 1,000–1,500 |

## 2. Diversity & Environmental Coverage Checklist

For each water-problem category, collect across:
- **Camera angles:** close-up, medium street-level, wide context, elevated/top-down.
- **Environments:** indoor (bathrooms, kitchens, basements, utility rooms) and outdoor (streets, alleys, parks, municipal mains).
- **Lighting:** bright daylight, overcast, dusk, and nighttime/streetlight illumination.
- **Weather:** dry background with isolated leak, rainy/wet pavement, post-monsoon flooding.
- **Damage severity:** slow drips, steady streams, pressurized bursts, structural collapse.
- **Indian real-world infrastructure:** PVC/GI/HDPE roadside pipes, municipal concrete overhead tanks, Sintex-style rooftop tanks, roadside storm drains, public standposts/handpumps, monsoon street waterlogging.
- **Hard negatives (`normal_water_scene`):** calm lakes, rivers, swimming pools, wet roads without flooding, normal running taps, clean fountains, rain puddles without infrastructure failure.
- **Hard unrelated (`unrelated`):** blue tarps/plastic sheets, shiny wet asphalt reflections, vehicles, animals, people, food, screenshots, charts, documents.
- **Challenging real-world quality:** slightly dark or slightly blurry field photos (flag as `DARK` or `BLURRY` rather than discarding if the incident is still human-verifiable).

## 3. Approved Sources & Licensing Rules

- **Permitted sources:**
  - Original field photographs collected by the project team.
  - Kaggle datasets with explicit open licenses (CC0, CC-BY, MIT).
  - Roboflow Universe datasets with compatible open licenses.
  - Wikimedia Commons / Flickr Creative Commons (`CC0`, `CC-BY`, `CC-BY-SA` with attribution recorded in `ml-training/annotations/dataset_sources.csv`).
  - Google Dataset Search (filter by open license).
- **Prohibited:**
  - Do not scrape arbitrary websites or download copyrighted stock images without license verification.
  - Do not fabricate images, source records, or annotation records.
