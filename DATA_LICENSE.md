# Data license (CC BY 4.0)

The datasets and numerical evidence artifacts authored for this paper
(Stage A semi-synthetic CSV and calibration tables, Stage B evaluation
JSON/CSV outputs, Stage C validation and GSA JSON, blockchain benchmark
JSON/CSV, simulation KPI files) are released under the Creative Commons
Attribution 4.0 International License (CC BY 4.0).

You are free to share and adapt the material for any purpose, even
commercially, provided you give appropriate credit, provide a link to the
license, and indicate if changes were made.

Full legal text: https://creativecommons.org/licenses/by/4.0/legalcode

## Third-party image datasets (not redistributed)

The following image corpora are **not** included in this repository. Obtain
them from their original sources and respect their respective licenses:

- CODD (Construction and Demolition waste object detection), Demetriou et al. 2024
- Site A conveyor-rig dataset, Zenodo record 17447590
- CDW-Seg, article DOI 10.1038/s41597-025-05243-x

## Rows derived from third-party annotations

Some CSV and JSON files hold per-object or per-image rows (image names, true
classes, boxes) taken from the CODD, Site A or Site B annotations. These rows
come from those datasets, and you should credit the original sources when you
reuse them:

- CODD: Demetriou et al. 2024, DOI 10.1016/j.wasman.2024.02.017. The data are
  on Mendeley Data (DOI 10.17632/wds85kt64j.3) under CC BY 4.0.
- Site A: Zenodo record 17447590, under CC BY 4.0.
- Site B (CDW-Seg): DOI 10.1038/s41597-025-05243-x.

Files with such rows:

- `stage_b/outputs/v2_three_seeds/matched_objects_seed{0,1,2}.csv` (CODD)
- `stage_b/outputs/stage_b_val/`, `stage_b/outputs/round8/`, `stage_b/outputs/dedup/`:
  `objects_*.csv`, `preds_*.csv`, `leakage_phash.csv`, `object_nn.csv`,
  `audit_sheet.csv` (CODD)
- `stage_b/outputs/dedup/audit_sheet_checked.csv` (CODD)
- `stage_b/outputs/round8/manifest.json` (image, truth, box; CODD)
- `evidence/stage_b/codd_conversion_audit.json` (CODD)
- `stage_b/outputs/xfac/matched_codd_ref_A.csv`, `matched_codd_ref_B.csv` (CODD),
  `matched_siteA.csv` (Site A), `matched_siteB.csv` (Site B)
- `evidence/stage_b/box_rule_per_image.csv`, `evidence/stage_b/cpu_vs_gpu_test_objects.csv`
  and its copy in `stage_b/outputs/round8/` (CODD)
- `stage_b/outputs/live_sample/manifest.json` and the `*_components.csv` files in
  `evidence/integration/` (CODD)

## Models and code

Source code and the Stage A model files (`models/xgboost_tuned.joblib`,
`models/label_encoders.joblib`) are under the MIT license (`LICENSE`).

The detector weights (`models/best_v2.pt`) are a YOLOv8n model fine-tuned with
Ultralytics. Ultralytics states that "All Ultralytics YOLO trained models fall
under the AGPL-3.0 License by default" (https://www.ultralytics.com/license),
so these weights are under AGPL-3.0
(https://www.gnu.org/licenses/agpl-3.0.html). The license text is in
`models/LICENSE-AGPL-3.0.txt`.
