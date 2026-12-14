# A Prototype AI-Enabled Blockchain Framework for Auditable Construction Waste Governance with a Component Identity Layer for Industrialized Building Systems

Nezha Amine, Abid Hassan, Rizwan Farooqui

This repository contains the code, trained models, network configuration and numerical evidence for the paper of the same title: the Stage A semi-synthetic generator and dataset, Stage A XGBoost and Stage B YOLOv8n weights with SHA-256 checksums, Stage B notebooks and evaluation outputs, Stage C disposition rules, Solidity contracts with compiled ABIs and Slither reports, a local Hyperledger Besu QBFT network configuration, benchmark, fault-injection, property-test and live-run scripts, Site A and Site B label-conversion utilities, and the JSON/CSV files behind the reported numbers. Code and the Stage A model files are under the MIT license, the detector weights `models/best_v2.pt` are under AGPL-3.0, and authored data are under CC BY 4.0 (see Licenses). Third-party image corpora (CODD, Site A conveyor-rig, CDW-Seg) are linked only and are not redistributed.

Citation: see CITATION.cff

Archived version: DOI to be added

## Folder map

| Path | Contents |
|------|----------|
| `stage_a/` | Semi-synthetic generator, training scripts, dataset CSV, milestone and extended outputs |
| `stage_b/notebooks/` | Notebooks for CODD training, dedup, thresholding, few-shot and cross-facility studies |
| `stage_b/stage_b_sgr_thresholds.py` | SGR-style threshold selection from the saved validation detections (`stage_b/outputs/stage_b_val/`); runs on CPU in about two minutes (107 s in a timed run on the development laptop): `python stage_b/stage_b_sgr_thresholds.py` |
| `stage_b/stage_b_selective_metrics.py` | Missed share, accuracy without a threshold, confidence ROC AUC and AURC per seed from the saved three-seed matches: `python stage_b/stage_b_selective_metrics.py` |
| `stage_b/outputs/` | Evaluation JSON/CSV/figures including `v2_three_seeds/`, `round8/`, `xfac/`, `fewshot/` (no third-party raw images) |
| `stage_c/` | `stage_c_disposition_v3.py` (authoritative rules), prior versions, GSA scripts and outputs |
| `contracts/src/` | `ComponentRegistry`, `GovernanceEngine` V1/V2/V3, `ComplianceCertificate` |
| `contracts/build/` | ABIs and solc 0.8.20 artifacts (copies in `scripts/`) |
| `contracts/slither/` | Slither 0.10.3 reports |
| `network/` | Genesis, docker-compose, start/stop scripts, local development keys (`TEST_KEYS.md`) |
| `scripts/` | Benchmark, fault, property-test and live-loop runners, and `record_model_hashes.py` (writes `evidence/integration/approved_model_hashes.json`); `scripts/legacy/` holds scripts from the first prototype that the paper results do not use |
| `data_conversion/` | Site A / Site B label converters to the CODD class map |
| `evidence/stage_a/` | Stage A metrics and extended analyses |
| `evidence/stage_b/` | Stage B training, threshold, dedup, cross-facility and few-shot summaries |
| `evidence/stage_c/` | Detector-to-decision propagation and Sobol GSA |
| `evidence/ledger/` | Benchmarks, delay, load, validator-fault replicas, centralized baselines |
| `evidence/oracle/` | Fault matrices, property tests, four-signer cases |
| `evidence/integration/` | Registry binding and live runs L1 to L12 |
| `models/` | `best_v2.pt`, `xgboost_tuned.joblib`, `label_encoders.joblib`, `SHA256SUMS.txt`, `LICENSE-AGPL-3.0.txt` (license of `best_v2.pt`) |

## Software versions

- Hyperledger Besu **26.6.0** (QBFT, chain ID 1337, four validators)
- solc **0.8.20**
- Python **3.13** (Stage A and chain-side environment)
- Ultralytics **8.4.215** for the reported Stage B training run; later Stage B runs recorded **8.4.216**, **8.4.218**, **8.4.223** and **8.4.230** (the Site A re-split did not record its version)
- web3.py **7.6.0**
- eth-tester **0.12.1b1** (in-memory chain for the reruns with the one-shot check)
- Slither **0.10.3**

See `requirements.txt` for the Python pin set.

### Installation

The pins are split by environment:

- `requirements-ledger.txt`: chain side (web3, eth-account, eth-abi, eth-tester with py-evm, py-solc-x). Enough for the benchmark, fault, property-test, throughput and centralized-baseline scripts. eth-tester installs py-evm only through its `py-evm` extra, so the file pins `eth-tester[py-evm]==0.12.1b1` and `py-evm==0.10.1b2`; without py-evm the in-memory chain (`--backend tester`) cannot start.
- `requirements-ml.txt`: Stage A, Stage B and Stage C analysis (numpy, pandas, scikit-learn, xgboost, shap, ultralytics, torch and related packages).
- `requirements.txt`: includes both files with `-r` lines.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements-ledger.txt   # chain side only
pip install -r requirements-ml.txt       # Stage A/B/C only
pip install -r requirements.txt          # both, needed for the live runs (live_loop*.py load the Stage A and Stage B models and write to the chain)
```

`scripts/throughput_faults.py` and `scripts/v2_bench_faults.py` also import `requests`, which web3 installs as a dependency.

## Model hashes

Checksums for the shipped weights are in `models/SHA256SUMS.txt`:

```text
105a6271ceec716866ad7247ca88b4e2e8cf20b685dd8e21fa3a35c8d1687ace  best_v2.pt
699fa08b07fdbbd5492e596e3c0d6d7f60cccfb9c6e73dc954a07664bb69078a  xgboost_tuned.joblib
48bec9cda6a7837d92f51e2d75cc12d8a7dee8053b2533873c2a0efd09d44ffe  label_encoders.joblib
```

Stage C rule files. The approved Stage C model hash is computed from the rule file itself, so the shipped `stage_c_disposition*.py` files are byte-identical to the copies used in the reported runs (`stage_c_disposition_v3.py`: SHA-256 `4240958a5da0d5b817f022ee2131225f4a89458f6a86a56ce35292f8c62c90cb`). Do not edit them, including their comments, or a rerun will record a different model hash. `.gitattributes` marks the rule files, the model files, the contract artifacts and the evidence JSON files as `-text`, so Git does not convert their line endings and a clone on Windows keeps their bytes and hashes.

Approved model hashes. `evidence/integration/approved_model_hashes.json` (from `python scripts/record_model_hashes.py`) records the SHA-256 of `scripts/stage_c_disposition_v3.py`, `models/best_v2.pt` and `models/xgboost_tuned.joblib`; for each live run L1 to L12, the model fields exactly as its evidence JSON records them (`model_hashes`, and `disposition_model_hash` and `n_signers` where present; L1 to L5 record neither); and the bytes32 model ids that the live scripts approve in the contract, recomputed from the shipped files with the formula in `scripts/live_loop_v3os.py` (lines 193, 194, 206) and `scripts/live_loop_v3.py` (lines 115, 116, 127). With `--n4` the approved disposition id is the pair hash of the Stage B and Stage C ids; without it, the Stage C id. The evidence JSONs do not record these ids, so they are recomputed, not copied.

Stage C thresholds. The comments in `stage_c_disposition*.py` say the thresholds were tuned with `test_stage_c.py`. That refers to an early prototype, in which the condition and provenance cut-offs were adjusted by hand toward the 78.7/14.4/6.8% split of the semi-synthetic Stage A dataset. The current rules, with the reuse-eligibility and blocking checks, give 53.7/9.8/36.6% at the defaults and no longer reproduce that split; the paper treats the values as declared defaults that were not fitted to real outcome data (Supplementary Section S3). `test_stage_c.py` is kept for transparency and is not used for any reported result. The 0.55 detector threshold was set on the Stage B risk-coverage curve and reproduced on validation data (paper, Section VI-B).

## Image datasets (download separately)

1. **CODD** (training and Stage B test metrics): Construction and Demolition waste object-detection dataset (Demetriou et al., 2024), DOI [10.1016/j.wasman.2024.02.017](https://doi.org/10.1016/j.wasman.2024.02.017). Use the Pascal VOC XML release; the notebooks under `stage_b/notebooks/` convert VOC to YOLO.
2. **Site A** (lab conveyor-rig): Zenodo record [17447590](https://zenodo.org/records/17447590). Convert labels with `data_conversion/convert_siteA_labels.py`.
3. **Site B** (CDW-Seg): article DOI [10.1038/s41597-025-05243-x](https://doi.org/10.1038/s41597-025-05243-x) (data also referenced as Figshare 10.6084/m9.figshare.28573229 in the Stage B notebooks). Convert with `data_conversion/convert_siteB_labels.py`.

## Running the integrated live runs

1. Download CODD from its original source (Demetriou et al., 2024; DOI 10.1016/j.wasman.2024.02.017).
2. Build a local sample directory. Copy `stage_b/outputs/live_sample/manifest.json` into that directory. Create an `images/` subdirectory and copy into it the 40 CODD test images named in the manifest. Each manifest entry is an object with fields `image` (filename), `truth` (material class) and `box` (`[x1, y1, x2, y2]` ROI). The live scripts load `images/<image>` for each entry.
3. Start the network: `cd network && ./start_network.sh`. Wait until `./check_consensus.sh` shows the block number increasing on all nodes.
4. From the repository root (with the Python environment active), run the four-signer package:
   `SAMPLE=/path/to/your/sample_dir bash scripts/run_v3c.sh`
   For earlier live configurations (L1 to L5), use `scripts/run_v3.sh`, `scripts/run_v3b.sh`, `scripts/run_v3b_live.sh` or `scripts/run_v3b_live2.sh` with the same `SAMPLE=` prefix (or set `IBS_SAMPLE`).

## Running Stage A

Run the scripts in this order. The first two run from the `stage_a` folder; the model scripts read `../data/` and write `../outputs/`, so run them from `stage_a/model`.

The outputs of the validator, m2, m25 and the extended analysis are shipped, and these scripts refuse to overwrite them, so the block below passes `--out` with a folder under `rerun/` at the repository root. `milestone1_improved_rf/` is not shipped, and m2 and `stage_a_extended.py` read it from the fixed path `stage_a/outputs/milestone1_improved_rf/`, so m1 runs to its default path. `stage_a_extended.py` also reads the shipped `stage_a/outputs/milestone2_xgboost_shap/` (fixed path), not the m2 rerun folder.

```bash
cd stage_a
python layer2a_dataset_builder.py      # writes data/ (seed 42; no overwrite guard, same content)
python ibs_real_data_validator.py --out ../rerun/stage_a/validation          # needs openpyxl
cd model
python m1_baseline_random_forest.py    # writes ../outputs/milestone1_improved_rf/ (not shipped; read by m2 and the extended analysis)
python m2_xgboost_shap.py --out ../../rerun/stage_a/milestone2_xgboost_shap  # reads the milestone 1 outputs
python m25_diagnostics.py --out ../../rerun/stage_a/milestone2_5_diagnostics
cd ../extended
python stage_a_extended.py --out ../../rerun/stage_a/extended                 # reads outputs/milestone1_improved_rf/ and outputs/milestone2_xgboost_shap/
```

Without `--out`, each script writes the default folder named in its `--help` and stops if that folder already holds its files. A second run of m1 needs `--force` or `--out` (and then m2 and the extended analysis still read the default folder).

The builder rewrites the CSV files in `stage_a/data/` with the same content; only the generation date in `calibration_sources.json` changes.

`stage_a/data/calibration_sources.json` is the generator's original source list and is kept as the generator writes it. The authoritative list of sources is Supplementary Table S1, with the calibration paragraph in Supplementary Section S7. Those add Loizou et al. (2021), Begum et al. (2010) and RICS (2023), which the json does not name. The json names some sources that the paper does not use (the Ireland EPA tonnages, the "ASCE Journal of Management in Engineering 2024" entry and BS EN 15978:2011), and its sentence that every parameter traces to a published source is superseded by Table S1, which also marks which sources only check the scale.

## Running the live runs L8 to L12

These runs use the one-shot contract build. Start the network and build the sample directory as described above, then run from the repository root:

```bash
export IBS_SAMPLE=/path/to/your/sample_dir
V3_ARTIFACT=contracts_artifact_v3os.json python scripts/live_loop_v3os.py --all-verify --exclude-operator --tamper-decision --tamper 4 --label L8 --sample "${IBS_SAMPLE}"
V3_ARTIFACT=contracts_artifact_v3os.json python scripts/live_loop_v3os.py --all-verify --exclude-operator --tamper-box --tamper 4 --label L9 --sample "${IBS_SAMPLE}"
# recommended configuration: four signers and the pair hash (--n4)
V3_ARTIFACT=contracts_artifact_v3os.json python scripts/live_loop_v3os.py --backend besu --n4 --all-verify --exclude-operator --tamper-decision --tamper 4 --label L10 --sample "${IBS_SAMPLE}"
V3_ARTIFACT=contracts_artifact_v3os.json python scripts/live_loop_v3os.py --backend besu --n4 --all-verify --exclude-operator --tamper-box --tamper 4 --label L11 --sample "${IBS_SAMPLE}"
V3_ARTIFACT=contracts_artifact_v3os.json python scripts/live_loop_v3os.py --backend besu --n4 --blind-third --exclude-operator --tamper-match --tamper 4 --label L12 --sample "${IBS_SAMPLE}"
```

Results go to `evidence/integration/live_loop_v3os_<label>.json` and `live_loop_v3os_<label>_components.csv`. The script does not overwrite existing files unless `--force` is given, so use a new `--label` or `--out` folder for a rerun.

## Paper results and where they come from

Table and section numbers follow the IEEE Access version of the paper; tables numbered S1 to S17 are in the Supplementary Material. Key values below were read from the listed evidence files in this repository.

| Paper item | What it shows | Evidence file | Key value |
|------------|---------------|---------------|-----------|
| Section VI-A, Table S9 | Stage A models vs Bayes-optimal | `evidence/stage_a/stage_a_extended_results.json` | XGBoost acc 0.776, AUC 0.854; Bayes-optimal 0.792 / 0.869 |
| Section VI-B text | Stage B three-seed detection | `stage_b/outputs/v2_three_seeds/test_summary_yolov8n.json` (copy: `evidence/stage_b/test_summary_yolov8n.json`) | mAP@50 0.803 +- 0.003, mAP@50-95 0.753 |
| Fig. 2 | Selective automation curve (coverage, accuracy, errors not committed vs threshold) | `evidence/stage_b/risk_coverage.csv` (also `stage_b/outputs/v2_three_seeds/risk_coverage.csv`) | at 0.55: coverage 83.3%, accuracy 91.7% (mean of 3 seeds) |
| Section VI-B text | Accuracy without a threshold, deferral quality | `evidence/stage_b/selective_metrics.json` (from `stage_b/stage_b_selective_metrics.py`) | missed 4.7%, accuracy 87.8%, error 0.122, confidence ROC AUC 0.83 +- 0.01, AURC 0.038 +- 0.004 (mean of 3 seeds) |
| Section V-B text | Re-check of the CODD conversion | `evidence/stage_b/codd_conversion_audit.json` (from `stage_b/notebooks/stage_b_codd_checks.ipynb`) | per-class test counts match (3,224 objects, 573 images); no unconverted labels or boxes outside the image; one duplicated box |
| Section VI-E text | Largest annotated box versus largest predicted box | `evidence/stage_b/box_rule_summary.json`, `box_rule_per_image.csv` (same notebook) | same object in 94.8% of 573 test images; 93.4% vs 96.5% pass 0.55; 96.4% vs 96.0% of those correct; 1.9% background |
| Table 5 | Thresholds selected on validation data | `evidence/stage_b/stage_b_val_summary.json`, `evidence/stage_b/sgr_summary.json` (from `stage_b/stage_b_sgr_thresholds.py`), `evidence/stage_b/round8_extra.json`, `evidence/stage_b/dedup_summary.json` | 0.55 -> cov 82.8%, acc 92.1%, record precision 89.3%; 0.86 -> 72.7% / 96.0%; SGR-style thresholds 0.70 (cov 79.3%, acc 94.1%) and 0.91 (cov 65.1%, acc 97.2%); point thresholds without near-duplicates 0.70 and 0.88 |
| Table 5 (bracketed intervals) | Bootstrap 95% intervals over test images, thresholds 0.55, 0.70, 0.86, 0.88 | `stage_b/outputs/round8/table5_bootstrap_070_088.json` (`python scripts/table5_bootstrap.py`, same procedure as the round 8 notebook; reproduces the 0.55 and 0.86 intervals exactly) | 0.88: accuracy [95.1, 97.9]%, record precision [94.8, 97.7]% |
| Section VI-B text | Near-duplicates | `evidence/stage_b/round8_extra.json`, `evidence/stage_b/stage_b_val_summary.json`, `evidence/stage_b/dedup_summary.json` | 309 of 573 test images flagged; 314 of 570 validation images; CPU vs GPU 3,224 objects, 0 label disagreements |
| Table 6 | Cross-site without adaptation | `evidence/stage_b/zero_shot_detection.json`, `evidence/stage_b/selective_automation_xfac.json` | Site A mAP@50 0.052, Site B 0.002; CODD reference 0.856 and 0.827. Cov., Acc., Miss and ECE are read directly; Int. = (errors among detected objects - errors committed at 0.55) / errors among detected objects |
| Table S4 | Site fine-tuning | `evidence/stage_b/siteA_resplit_summary.csv`; `evidence/stage_b/siteB_allpool_summary.csv` (full run: `stage_b/outputs/siteB_allpool/`) | Site B, 258 pool images: mAP@50 0.311 (640 px) and 0.317 (1024 px) |
| Section VI-C text | Detector errors through Stage C (current rules) | `evidence/stage_c/stage_c_live_detector_v3.json` (`python scripts/stage_c_live_detector.py`) | at 0.55: decision agreement 95.2%, material accuracy 91.7%, 11.9% to review; at 0.86: 97.8%, 95.8%, 22.7% |
| Supplementary Fig. S5 | Sobol total-order indices, reuse share | `evidence/stage_c/stage_c_gsa_v4_nosteel_3200.json` (copy of `stage_c/stage_c_gsa_v4_nosteel_3200.json`), from `stage_c/gsa_v4_nosteel.py` with `NC=3200` (`NC=3200 python stage_c/gsa_v4_nosteel.py --out rerun/stage_c_gsa_v4_nosteel_3200.json`; needs SALib). `NC` is read from the environment and sets the components per model run (`components_per_run` 3200, 2,304 model runs); without it the script uses 800 and writes `stage_c_gsa_v4_nosteel_800.json` | condition mean 0.75, reuse threshold 0.25; default split 53.7/9.8/36.6 |
| Table 7 | Ledger benchmark | `evidence/ledger/bench_faults_besu.json`, `evidence/ledger/bench_faults_v3_besu.json` | write medians 1.98 to 2.08 s; V3 disposition gas 281,787 |
| Table 7, Section VI-D text, Section S9 | Multi-sender throughput, five runs | `evidence/ledger/throughput_rep1.json` to `throughput_rep5.json` (`python scripts/throughput_faults.py --throughput-only --out evidence/ledger/throughput_repN.json`, each started after all four nodes reported the same height and three empty blocks; no validator is stopped) | 400 of 400 successful in each run; 16.97 to 21.08 s, 18.98 to 23.57 tx/s (median 23.14); at most 62 to 82 per block |
| Supplementary Section S7 | Development host specification | `evidence/ledger/host_spec_dev_host.txt` (recorded on 14 December 2026, the day of the throughput repetitions and runs L10 to L12) | Intel Core Ultra 7 155H, 16 cores, 22 logical processors, 16.5 GB memory; Docker Desktop 4.35.1, WSL 2 VM with 22 CPUs and 7.45 GiB; Besu 26.6.0 |
| Section VI-D text | Validator failure | `evidence/ledger/faults_rep1.json` to `faults_rep5.json` (five runs of `scripts/throughput_faults.py --faults-only`) | recovery 147 to 158 s after restart. The `throughput` block (40 senders, 400 transactions, 32.74 s, 12.22 tx/s) is the same in all five files because `--faults-only` copies it from a single earlier run; it is one measurement, not five. Table 7 now reports the five separate runs in `throughput_rep1.json` to `throughput_rep5.json`; the single earlier run is mentioned in Section S9. The file of that earlier run was not kept: the saved copy in the working folder was overwritten by the fifth replica and is identical to `faults_rep5.json` |
| Table S16 | Lifecycle under delay on the Linux host (file names use one-way delay: 200 = about 400 ms round trip) | `evidence/ledger/lifecycle_delay{0,50,100,200}.json` (byte-identical copies, with the host and netem records, in `evidence/ledger/wan_lifecycle_meta/`) | 16.0 s at 0, 50, 100 ms; 19.9 s at 200 ms |
| Section VI-D text | Lifecycle on the development host (Windows, Docker Desktop), three runs | `evidence/ledger/dev_host_lifecycle_delay{0,50,100}.json` (from `scripts/run_wan_experiments.sh`, run in Git Bash on the development host before the Linux runs; the files record no host field, and the labels name the delay that script requested) | median lifecycle 16.04, 16.01 and 16.02 s; 30 of 30 histories complete and ordered and 30 of 30 block heights in agreement in each run |
| Table S5 | Load under delay, 40 senders | `evidence/ledger/load_delay{0,50,100,200}.json` | 11.2 to 2.1 tx/s; median confirmation about 7 to 34 s |
| Table 8 | Registry binding, 200 components | `evidence/integration/registry_binding_v3b.json` (earlier run with the same decisions: `registry_binding_v3.json`) | 45 of 45 wrong registrations stopped, 32 by mismatch rule, 13 by R0; write median 1.97 s |
| Table 9 | Live runs L1 to L7 | `evidence/integration/live_loop_v3_*.json` (per-component rows in the matching `_components.csv`; see Live runs and their files below) | 36/36 honest components written in every run; altered components committed only in L3 (4/4). In the L3 file, `tampered_committed_wrong_material` counts the four altered records whose detected and registered materials differ; the paper's count of three wrong materials compares the written label with the true material in `live_loop_v3_blindthird_match_components.csv` |
| Tables S6, S7 | Offline substitution | `evidence/integration/registry_substitution_offline.json` (from `scripts/registry_substitution_offline.py`, about 7 minutes on CPU: 425 s in a timed run on the development laptop) and `evidence/integration/registry_substitution_mineral_coverage.json` (from `scripts/registry_substitution_mineral.py`) | random: 99.2% stopped (82.6% by mismatch); mineral, 1,697 objects per seed: 99.7% (91.6% by mismatch) |
| Table S6 (Wrong reg., Coverage), Section S9 (1.9% at 30%) | Committed records with a wrong registry entry and share committed, with and without the check | `evidence/integration/registry_substitution_coverage.json` (`python scripts/registry_substitution_coverage.py`, same draws as the offline substitution script) | random 30%: 0.43% wrong entries, 53.7% committed; look-alike 30%: 1.87%, 54.5%; without the check 83.3% committed |
| Table S17 | Centralized baselines | `evidence/ledger/db_baseline_results.json`, `evidence/ledger/db_anchor_baseline.json` | write medians 0.19 ms, 3.3 ms, 6.1 ms, 9.6 ms |
| Table 10, Table S14 | Fault injection V1, V2, V3 | `evidence/ledger/bench_faults_besu.json`, `evidence/ledger/bench_faults_v3_besu.json`; rerun with the one-shot check: `evidence/ledger/bench_faults_v3_besu_v3os.json`, `evidence/oracle/bench_faults_v3_tester_v3os.json` | V3 with the one-shot check: 25 attacks rejected (A26: a second valid quorum cannot replace a recorded disposition), 8 controls as specified; disposition gas mean 281,988 |
| Section VI-G text, Table S8 | Property tests | `evidence/oracle/v3_property_tests_v2_seed{1-5}.json` | 435 configuration changes, 4,674 submissions, 1,907 accepted |
| Section VI-G text, Supplementary Section S12 | Property tests with the one-shot check | `evidence/oracle/v3_property_tests_v3os_seed{1-5}.json` | 4,675 submissions, 1,694 accepted; 348 otherwise valid second dispositions, all rejected; 0 mismatches |
| Section VI-E, Table 9 (L8, L9) | Live runs with signers recomputing the decision, box in the input hash, dead band | `evidence/integration/live_loop_v3os_L8.json`, `live_loop_v3os_L9.json` and their `_components.csv` (from `scripts/live_loop_v3os.py`) | L8: 4 changed decisions refused by every signer, 0 written; L9: 2 box substitutions mounted, both signed and committed. In the L9 file, `tampered_committed_wrong_material` counts the altered records that were written with an automatic disposition; it does not compare materials. Both committed L9 records (components 17 and 20) carry the true material |
| Section VI-E, Table 9 (L10 to L12) | Recommended configuration: four signers, pair hash, one-shot build, revised script | `evidence/integration/live_loop_v3os_L10.json`, `live_loop_v3os_L11.json`, `live_loop_v3os_L12.json` and their `_components.csv` | L10 (repeats L8): 0 of 4 changed decisions written, 16 refusals (4 signers x 4); L11 (repeats L9): 2 box substitutions mounted, both committed; L12 (repeats L6 with the revised script): 0 of 4 written; 36 of 36 honest records written in each run |
| Table S17 | Co-signed log witnessed after every record | `evidence/ledger/db_anchor_baseline_v3os.json` (`python scripts/db_anchor_baseline.py --multisig`) | detects T1 to T5, not T6; median write 61 ms (20.7 ms for the K=10 witnessed log in the same run) |
| Table S15 | Four signers | `evidence/oracle/v3_n4_cases_besu.json` | 38 cases, 18 rejected, 20 accepted |

Stage A PR / learning-curve plots remain under `evidence/stage_a/Fig_stageA_pr.png` and `Fig_stageA_learning_curve.png`, and Stage B risk-coverage / reliability plots remain under `evidence/stage_b/`; they are supporting figures, not paper Fig. 2 or Supplementary Fig. S5.

Plotting code: Supplementary Figs. S1 and S3 are drawn by `stage_a/extended/stage_a_extended.py`. Fig. 1 is an architecture diagram with no plotting script. For Fig. 2 and Supplementary Figs. S2, S4 and S5 the plotting code is not in this release; the values they show are in the files listed in the table above (Fig. S5 and the Sobol results: `evidence/stage_c/stage_c_gsa_v4_nosteel_3200.json`, produced by `stage_c/gsa_v4_nosteel.py` with `NC=3200`).

`stage_b/outputs/v2_three_seeds/` holds the detector outputs of the three-seed run. The Stage C figures in the paper come from `scripts/stage_c_live_detector.py`, which applies the current rules (`stage_c_disposition_v3.py`) to those outputs.

`stage_b/outputs/dedup/audit_sheet.csv` lists the 50 flagged pairs that were checked visually (with `audit_grid_*.jpg` in the notebook output). The outcome of the visual check is in `stage_b/outputs/dedup/audit_sheet_checked.csv` (`same_object`: 8 yes, 39 no, 3 unsure), as reported in Supplementary Section S8.

### Live runs and their files

The L1 to L7 files carry no run label; the mapping below follows from their metadata (`mode`, `exclude_operator`, `tamper_match`, `n_signers`, `absent_signer`, `substituted_registrations`) and from the routes, outcomes and timings they record, compared with Table 9. L8 to L12 carry their label in the file name. All files are in `evidence/integration/`, each with a matching `_components.csv`.

| Run | Configuration (from the file) | Evidence file | Rerun on the in-memory chain (not in Table 9) |
|-----|-------------------------------|---------------|-----------------------------------------------|
| L1 | all three signers recompute, operator key counted, random altered components | `live_loop_v3_allverify.json` | |
| L2 | operator and blind third signer, operator key counted, random altered components | `live_loop_v3_blindthird.json` | |
| L3 | as L2, altered labels set to the registered material (`tamper_match`) | `live_loop_v3_blindthird_match.json` | |
| L4 | as L3, operator key excluded | `live_loop_v3_blindthird_exop_match.json` | |
| L5 | all three signers recompute, operator key excluded, `tamper_match` | `live_loop_v3_allverify_exop_match.json` | |
| L6 | four signers, operator and blind signer, operator key excluded | `live_loop_v3_blindthird_exop_match_n4.json` | `live_loop_v3_L6_n4_blindthird_tester.json` |
| L7 | four signers, regulator absent, operator key excluded | `live_loop_v3_allverify_exop_match_n4_absent-regulator.json` | `live_loop_v3_L7_n4_absent-regulator_tester.json` |
| L8 | one-shot build, all signers recompute, decisions altered | `live_loop_v3os_L8.json` | `live_loop_v3os_tamperdecision_tester_v3os.json` |
| L9 | one-shot build, all signers recompute, boxes altered | `live_loop_v3os_L9.json` | `live_loop_v3os_tamperbox_tester_v3os.json` |
| L10 | one-shot build, four signers, pair hash, all signers recompute, decisions altered | `live_loop_v3os_L10.json` | |
| L11 | one-shot build, four signers, pair hash, all signers recompute, boxes altered | `live_loop_v3os_L11.json` | |
| L12 | one-shot build, four signers, pair hash, operator and blind signer, `tamper_match` | `live_loop_v3os_L12.json` | |
| Registry binding | 200 components, 45 wrong registrations | `registry_binding_v3b.json` (earlier run with the same decisions: `registry_binding_v3.json`) | |

In `live_loop_v3os_L10.json` and `live_loop_v3os_L11.json` (and in L7), the `mode` field reads "all three signers recompute; operator only relays" although `n_signers` is 4. The label string is fixed in the script and does not change with `--n4`; `n_signers` gives the number of signers, and with `--all-verify --n4` all four recompute.

`live_loop.json`, `live_loop_allverify.json`, `live_loop_blindthird.json` and `registry_binding.json` are earlier runs that record no contract version; they are not the runs in Tables 8 and 9. `live_loop_v3os_clean_tester_v3os.json` is an in-memory run of the one-shot build without altered components.

### Rerunning the property tests

From the repository root, without the network (in-memory chain, eth-tester):

```bash
# earlier contract, without the one-shot check (evidence/oracle/v3_property_tests_v2_seed{1-5}.json); leave V3_ARTIFACT unset
for s in 1 2 3 4 5; do python scripts/v3_property_tests_before_one_shot.py --steps 1000 --seed $s; done
# contract with the one-shot check (evidence/oracle/v3_property_tests_v3os_seed{1-5}.json)
for s in 1 2 3 4 5; do V3_ARTIFACT=contracts_artifact_v3os.json python scripts/v3_property_tests.py --steps 1000 --seed $s --out rerun/property_tests/v3_property_tests_v3os_seed$s.json; done
```

`scripts/v3_property_tests_before_one_shot.py` is the script as it was run for the earlier files, with only the `--out` and `--force` options added. `scripts/v3_property_tests.py` always includes the one-shot repeat and expects it to be rejected, so it cannot regenerate the earlier files.

File names written by each command (paths relative to the repository root):

- First command (`v3_property_tests_before_one_shot.py`, no `--out`): `outputs/revision_dec2026/v3_property_tests_v2_seed<seed>.json`, the same file name as the shipped `evidence/oracle/v3_property_tests_v2_seed<seed>.json`.
- Second command (`v3_property_tests.py --out ...`): `rerun/property_tests/v3_property_tests_v3os_seed<seed>.json`, the file name of the shipped `evidence/oracle/v3_property_tests_v3os_seed<seed>.json`.
- `v3_property_tests.py` without `--out`: `outputs/property_tests/v3_property_tests_v2_seed<seed>.json`. The `_v2` in this default name does not mean the earlier contract; the content is a one-shot run. Pass `--out` to get the `_v3os` name.
- `v3_property_tests.py` loads the build named by `V3_ARTIFACT` and falls back to `contracts_artifact_v3.json` (before the one-shot check) when the variable is unset, so set `V3_ARTIFACT=contracts_artifact_v3os.json` as shown.

### Rerunning scripts without overwriting the evidence

Several scripts write into `evidence/` or an `outputs/` folder by default. Every such script in `scripts/`, `stage_a/`, `stage_b/` and `stage_c/` takes `--out` and stops with an error, naming the file, if its output file already exists; pass `--force` to overwrite. The default paths are unchanged. For a rerun, pass `--out` with a path in a new folder (for example `rerun/`); the scripts create the folder if it does not exist. For scripts that write a pair of files (`live_loop*.py`, `registry_binding*.py`), and for `stage_a/ibs_real_data_validator.py`, `stage_a/model/m*.py` and `stage_a/extended/stage_a_extended.py`, `--out` names a folder. A relative `--out` path is read from the repository root by `lifecycle_wan.py`, `live_loop.py`, `live_loop_v3.py`, `registry_binding*.py`, `v2_bench_faults.py`, `v3_bench_faults.py` and `v3_n4_cases.py`, and from the current folder by the others; the usage lines run the scripts in `scripts/` from the repository root, where the two agree. The shell runners (`run_v3*.sh`, `run_wan_experiments.sh`, `run_codespace.sh`) pass no `--out`, so they stop at the first step whose shipped file is present; run them in a separate copy of the repository. `stage_a/layer2a_dataset_builder.py` still rewrites `stage_a/data/` (with the same content, see Running Stage A).

Two scripts write under a different name or folder than the shipped files:

- `scripts/v3_bench_faults.py` writes `evidence/oracle/bench_faults_v3_<backend>.json` by default, while the shipped Besu results are in `evidence/ledger/` and the one-shot reruns carry a `_v3os` suffix. Each file records `n_per_operation` = 30. To write a rerun under the shipped names:
  `python scripts/v3_bench_faults.py --backend besu --n 30 --out evidence/ledger/bench_faults_v3_besu.json`
  `V3_ARTIFACT=contracts_artifact_v3os.json python scripts/v3_bench_faults.py --backend besu --n 30 --out evidence/ledger/bench_faults_v3_besu_v3os.json`
  `V3_ARTIFACT=contracts_artifact_v3os.json python scripts/v3_bench_faults.py --backend tester --n 30 --out evidence/oracle/bench_faults_v3_tester_v3os.json`
- `scripts/db_baseline.py` writes `db_baseline_results.json` in the current folder by default. The shipped file records `n_per_operation` = 100. To write it under the shipped name:
  `python scripts/db_baseline.py 100 --out evidence/ledger/db_baseline_results.json`
  Its scratch SQLite files (`b1.db`, `b1t.db`, `b2.db`, `b2t.db`) go to the system temporary folder (`tempfile.gettempdir()`, `/tmp` on Linux), or to `--dbdir DIR`. On native Windows the tamper tests stop with `PermissionError` (WinError 32), because each test deletes the scratch file while the previous test's connection is still open; run this script on Linux or in WSL.

Similarly, `scripts/v2_bench_faults.py` writes `evidence/ledger/bench_faults_<backend>.json`; the shipped in-memory result `bench_faults_tester.json` is in `evidence/oracle/`.

V1 and V2 benchmark and fault matrix. `evidence/ledger/bench_faults_besu.json` (Table 7 rows "Issue certificate, V1 / V2", and the V1 and V2 columns of Table 10 and Table S14) comes from `scripts/v2_bench_faults.py`, which loads `scripts/contracts_artifact.json`. That artifact holds a ComplianceCertificate build from before the A24 check: its bytecode has no "no disposition recorded" revert, which `contracts/src/ComplianceCertificate.sol` and the V3 builds (`contracts_artifact_v3.json`, `contracts_artifact_v3os.json`) contain. So the V1/V2 certificate figures were measured on a certificate contract that issues a certificate without checking for a recorded disposition. The source of that earlier build is not in this release; `contracts/slither/slither_ComplianceCertificate_before_A24.json` is a Slither report of a ComplianceCertificate version from before the A24 check, and `contracts/slither/README.md` describes the difference (`issueCertificate` ignored the `exists` flag returned by `getDisposition`). The earlier in-memory V3 fault matrix without the one-shot check (`bench_faults_v3_tester.json`) is also not in this release; `evidence/oracle/` holds only the rerun with the one-shot check, `bench_faults_v3_tester_v3os.json`.

## Contract version

`contracts/src/GovernanceEngineV3.sol` accepts one disposition per component (`require(!r.exists, ...)` in `submitDisposition`); its build is `contracts/build/contracts_artifact_v3os.json`. Evidence files whose names end in `_v3os` were produced with this build. The other V3 evidence files were produced before the check was added; that line is the only difference. Scripts select the build with the `V3_ARTIFACT` environment variable (`V3_ARTIFACT=contracts_artifact_v3os.json`). The `executed` mapping in `GovernanceEngineV3` is written when an administrator change runs but is never read by the contract (only its public getter exposes it); it is kept so that the deployed bytecode matches the one used in the reported runs.

The compiled builds are in `contracts/build/`, with copies in `scripts/`, where the scripts load them; `node contracts/build/compile_v3.js contracts/src rerun/contracts_artifact_v3os.json` rebuilds the current V3 build into a new file (needs the `solc` 0.8.20 npm package). Like the Python scripts, `compile_v3.js` refuses to overwrite an existing output file unless `--force` is given, and creates the output folder. Pass the source folder `contracts/src`; the default source folder, `contracts`, does not hold the `.sol` files, and the default output is `scripts/contracts_artifact_v3.json`, the shipped build from before the one-shot check. The Slither reports in `contracts/slither/` without `_v3os` in their names were produced from an earlier layout of the same source, so their line numbers are about 36 lower than the current files; the findings are the same.

## Licenses

- Code: MIT (`LICENSE`)
- Stage A model files (`models/xgboost_tuned.joblib`, `models/label_encoders.joblib`): MIT (`LICENSE`)
- Detector weights (`models/best_v2.pt`): AGPL-3.0. The weights are a YOLOv8n model fine-tuned with Ultralytics, and Ultralytics states that "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by default" (https://www.ultralytics.com/license). License text: `models/LICENSE-AGPL-3.0.txt` (copied from https://www.gnu.org/licenses/agpl-3.0.txt)
- Authored data and evidence tables: CC BY 4.0 (`DATA_LICENSE.md`)
- Third-party annotations: CSV and JSON files with per-object or per-image rows (image names, true classes, boxes) for CODD, Site A or Site B test images are derived from those datasets. Credit the original sources when you reuse these rows: CODD (Demetriou et al. 2024, DOI 10.1016/j.wasman.2024.02.017; data on Mendeley Data, DOI 10.17632/wds85kt64j.3, CC BY 4.0), Site A (Zenodo record 17447590, CC BY 4.0) and Site B (CDW-Seg, DOI 10.1038/s41597-025-05243-x). See `DATA_LICENSE.md` for the list of files.
