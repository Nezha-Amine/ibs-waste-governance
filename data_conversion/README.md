# Label conversion (Site A and Site B)

These scripts rewrite third-party labels into the CODD 10-class YOLO scheme
used by Stage B. The same class maps appear in the Stage B notebooks under
`stage_b/notebooks/` (`stage_b_cross_facility.ipynb`,
`stage_b_fewshot_3seeds.ipynb`, `stage_b_siteA_resplit.ipynb`,
`stage_b_siteB_allpool.ipynb`).

Image datasets are not included in this repository. Download them
separately (see the top-level README).

| Site | Dataset | Source |
|------|---------|--------|
| Training / CODD reference | CODD (Demetriou et al., 2024) | See README dataset links |
| Site A | Lab conveyor-rig (YOLO) | https://zenodo.org/records/17447590 |
| Site B | CDW-Seg | https://doi.org/10.1038/s41597-025-05243-x |

```bash
python convert_siteA_labels.py --site-a-root /path/to/zenodo_siteA --out ./siteA_codd
python convert_siteB_labels.py --annotations /path/to/annotations.json \
  --images-root /path/to/cdw_seg_images --out ./siteB_codd
```
