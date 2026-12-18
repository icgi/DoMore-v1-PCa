# DoMore-v1-PCa

DoMore-v1-PCa uses H&E-stained whole-slide images to predict the risk of biochemical recurrence after prostate cancer surgery. This repository supports reproduction of the study *Deep learning-based prediction of prostate cancer outcome from histopathology images*.

**To get DoMore-v1-PCa scores, start with [Run the pipeline](#run-the-pipeline).** Give it the original slides; it runs tumour segmentation for you. Use [standalone segmentation](#standalone-segmentation-optional) only when you need tumour masks without prognosis scores.

## Main projects

- **Prognosis prediction:** The published [whole-slide tumour segmentation model](https://github.com/icgi/automatic-tumour-segmentation-in-WSIs) identifies tumour regions. The **DoMore-v1-PCa** MobileNetV2-based ensembles combine predictions at 10x and 40x magnification into a patient-level prognosis.
- **Statistical analysis:** Compare predicted prognosis groups against clinical follow-up and produce study figures, including Kaplan-Meier curves for recurrence-free survival.
- **Model interpretability:** Use **UNI v1**, a pathology foundation model, to represent tumour tiles so they can be clustered and compared with DoMore-v1-PCa predictions.

## Requirements

- Linux (x86-64) with an NVIDIA GPU. The tumour segmentation implementation recommends at least 24 GB of GPU memory on the selected device.
- Docker with the NVIDIA Container Toolkit, usable without `sudo`.
- Python 3.8 for stain normalization, as required by the bundled SPAMS wheel. On Ubuntu, also install `python3.8-venv`, `libblas3`, `liblapack3`, `libgl1`, and `libglib2.0-0`.
- Python 3.8-3.11 and the OpenSlide library (`libopenslide0` on Ubuntu/Debian) for tiling.

## Installation

Clone the repository together with its tumour segmentation submodule.

```bash
git clone --recurse-submodules https://github.com/icgi/DoMore-v1-PCa.git
cd DoMore-v1-PCa
```

If Git reports `detected dubious ownership` on a mounted drive, prefer cloning into a local directory owned by your user. To resume the existing clone on a trusted mount where only trusted users can modify the checkout, run this from inside `DoMore-v1-PCa`:

```bash
repo=$(pwd -P)
git config --global --add safe.directory "$repo"
git config --global --add safe.directory "$repo/external/automatic-tumour-segmentation-in-WSIs"
git submodule update --init --recursive
git submodule status --recursive
```

For the full prognosis pipeline, prepare the environments once using the [segmentation setup script](scripts/setup_segmentation.sh) in its default mode (without `--docker-only`) and the [preprocessing setup script](scripts/setup_preprocessing.sh). These setup scripts install dependencies; they do not process any slides.

The frozen 10x and 40x DoMore-v1-PCa ensembles are included in `models/inference/`. Inference runs in NVIDIA's TensorFlow 1 container (release 22.09, pinned by digest), which Docker pulls automatically on first use.

## Run the pipeline

For each patient, the pipeline:

1. Segments the tumour in each whole-slide image (`.svs`, `.ndpi`, or `.tiff`).
2. Extracts 512 x 512 tumour tiles at 10x and 40x.
3. Applies Macenko stain normalization separately to each slide and magnification.
4. Runs the five-model DoMore-v1-PCa ensemble at 10x and 40x on all of the patient's tiles.
5. Writes both DoMore-v1-PCa scores and the combined prognosis class to `prognosis.csv`.

Use a new output directory for every run. Existing results are never overwritten.

If you installed segmentation in a custom environment, export the same `DOMORE_VENV_DIR` before running the pipeline, or pass its `bin/python` with `--segmentation-python` for a single-patient run.

### One patient

List all of the patient's slides after `--input`:

```bash
python3 scripts/run_domore_prognosis.py \
    --input /path/to/slideA.svs /path/to/slideB.svs \
    --unit-key patient_001 \
    --gpu 0 --batch-size 10 \
    --output results/pipeline/patient_001
```

`--batch-size` controls how many tiles the DoMore prognosis model scores together. Lower it only for an out-of-memory error during DoMore inference.

### Many patients

1. Create a CSV file with one row per slide, as in [examples/input_list.csv](examples/input_list.csv). Rows with the same `patient_id` are processed together as one patient.
2. Edit the settings at the top of [scripts/run_domore_prognosis_local.sh](scripts/run_domore_prognosis_local.sh):
    - `INPUT_LIST`: your CSV file.
    - `GPUS`: the host GPU indices to use, for example `(0)` or `(0 1)`. Each GPU processes one patient at a time.
    - `BATCH_SIZE`: the inference batch size described above.
    - `OUTPUT_ROOT`: a new output directory, for example `results/project_id`.
3. Run `bash scripts/run_domore_prognosis_local.sh`.

Each patient's results are written to `<OUTPUT_ROOT>/<patient_id>/`.

## Outputs

Each patient's output directory contains:

| Path | Contents |
| --- | --- |
| `prognosis.csv` | Patient-level prognosis (see below) |
| `pipeline.log` | Log of all steps |
| `segmentation/<slide>/` | Tumour mask, overlay, run metadata, and geometry JSON |
| `tiling/` | Saved 10x and 40x tiling plans used to re-extract tiles from the original slides for interpretability |
| `normalization/stains/` | Per-slide Macenko stain estimates |
| `inference/LOWRES/`, `inference/HIGHRES/` | Patient scores (`inference_results.csv`) and tile scores (`file_lists/`) |

Successful runs remove the raw and normalized prognosis tile images. Failed runs keep them for troubleshooting.

A batch run also writes `<OUTPUT_ROOT>/pipeline.log` and, once every patient has succeeded, `<OUTPUT_ROOT>/prognosis.csv` with one row per patient.

| `prognosis.csv` column | Meaning |
| --- | --- |
| `UnitKey` | Patient ID |
| `DoMore-v1-PCa_10x_score`, `DoMore-v1-PCa_40x_score` | Poor-prognosis probability of the ensemble model |
| `DoMore-v1-PCa_10x_class`, `DoMore-v1-PCa_40x_class` | `Poor` if the score is above threshold: 0.474 (10x) or 0.419 (40x); otherwise `Good` |
| `DoMore-v1-PCa_combined_class` | `Good` or `Poor` if both magnifications agree; `Uncertain` if they disagree |

## Standalone segmentation (optional)

Skip this section if you're running the full prognosis pipeline. To produce tumour masks without calculating DoMore-v1-PCa scores, build the Docker image once and run segmentation on the selected host GPU:

```bash
bash scripts/setup_segmentation.sh --docker-only
bash scripts/run_segmentation_docker.sh \
    --input /path/to/slide.svs --output results/segmentation/run1 --gpu 0
```

Setup needs network access for missing dependencies and the published checkpoint. The checkpoint stays in `models/segmentation/`, outside the image. The segmentation run has no network access and mounts the selected slides and model read-only.

`--input` accepts `.svs`, `.ndpi`, and `.tiff` files or directories containing them. Use a fresh output directory and select approved slide scratch storage with `--cache` if needed. Each slide gets a case directory with `result_segmentation.png`, probability maps, geometry, and `run_metadata.json`.

## Statistical analysis

From the repository root, plot biochemical recurrence-free survival and export survival statistics for the Good, Uncertain, and Poor groups of a completed batch. Set `--prognosis-root` to the directory containing each patient's `<patient_id>/prognosis.csv`:

```bash
bash scripts/run_survival_analysis.sh \
    --prognosis-root /DoMore/prognosis/run/folder/ \
    --outcomes-csv /path/to/outcomes.csv \
    --output-dir results/statistical_analysis/
```

The outcomes CSV needs `patient_id`, `time_to_event` (years after surgery), and `event` (`1`/`True` for biochemical recurrence, `0`/`False` for censored), as in [examples/outcomes.csv](examples/outcomes.csv). Every patient with a completed prognosis report needs exactly one matching row. Outcome records without a report are not plotted. Use a fresh output directory outside the batch. Omit `--outcomes-csv` to export just the combined `prognosis.csv`.

The run writes `kaplan_meier_combined.png` with at-risk counts and four aggregate tables:

| File | Contents |
| --- | --- |
| `concordance.csv` | Harrell's C-index for each resolution's continuous score and binary class, and the ordered combined class |
| `cox_summary.csv` | Unadjusted Cox hazard ratios versus Good, 95% confidence intervals, and two-sided Wald p-values |
| `overall_tests.csv` | Cox joint Wald and likelihood-ratio tests, and the log-rank test |
| `km_summary.csv` | Group sizes, events, censoring, and 5- and 10-year estimates with 95% confidence intervals and end-of-period at-risk counts |

Unavailable estimates are blank with a reason in `status`.

### Clinical Cox analysis (R)

Use this separate analysis to estimate univariable and adjusted hazard ratios for DoMore-v1-PCa and standard clinical markers. Install R with the `survival` package (included with R's recommended packages). The synthetic checks were run with R 3.6.3 and `survival` 3.1-8. From the repository root:

```bash
Rscript --vanilla scripts/statistical_analysis/run_clinical_cox_analysis.R \
    /path/to/clinical_cox_input.csv \
    results/statistical_analysis/clinical_cox
```

Use a fresh output directory and keep the clinical CSV outside version control. [The CSV template](examples/clinical_cox_input_template.csv) contains headers only. Join the saved prognosis, follow-up, and clinical data before running the command, with one row per unique `patient_id`. The script reads the following fields by name, not by position:

| Field | Encoding |
| --- | --- |
| `time_to_event`, `event` | Follow-up from surgery in years, nonnegative; `1`/`True` for biochemical recurrence and `0`/`False` for censored |
| `DoMore-v1-PCa_10x_score`, `DoMore-v1-PCa_40x_score` | Saved probabilities in `[0, 1]`; their arithmetic mean is the continuous marker (HR per 1.0 increase) |
| `DoMore-v1-PCa_combined_class` | `Good` (reference), `Uncertain`, `Poor`; legacy `agree_good`, `disagree`, `agree_poor` are also accepted |
| `age_10`, `psa_preop_log2` | Age already divided by 10 (HR per decade) and preoperative PSA already log2-transformed (HR per doubling) |
| `gleason_grade_group` | `1` through `5`, with `2` as reference |
| `epe`, `svi`, `surgical_margins`, `lni` | `0`/`False` (reference) or `1`/`True` |
| `capra_s_cat` | `low` (reference), `intermediate`, `high` |

| Output | Contents |
| --- | --- |
| `cox_models.csv` | Per-model sample, exclusion and event counts, apparent concordance, and fit status |
| `cox_coefficients.csv` | Hazard ratios, 95% confidence intervals, and two-sided coefficient Wald p-values |
| `cox_wald_tests.csv` | Overall Wald chi-square tests for each adjusted term and for univariable Gleason, CAPRA-S, and categorical DoMore |
| `cox_summaries.txt` | Formulas, R and `survival` versions, and full summaries for successful fits |

### Clinicopathological correlations

Use Python 3.11 and a populated CSV following the [clinical input template](examples/clinical_cox_input_template.csv), with one row per patient and both DoMore-v1-PCa scores. Run from the repository root:

```bash
python -m pip install -r requirements-statistics.txt
python scripts/statistical_analysis/plot_clinicopathological_correlations.py \
    --input-csv /path/to/clinical_data.csv \
    --output-dir results/statistical_analysis/clinicopathological_correlations
```

The script writes a Spearman correlation CSV and forest plot to a new output directory. Use `--features` to select columns; `--help` lists the choices.

### CAPRA-S reclassification (R)

The updated CAPRA-S adds 0 points for `Good` DoMore prognosis and 3 points for `Uncertain` or `Poor`. Updated groups are low (0-3), intermediate (4-7), and high (8-15). The original groups are taken as supplied, not recalculated.

Use the combined `prognosis.csv` from a completed [DoMore prognosis batch](#many-patients) and a clinical CSV with `patient_id`, `time_to_event`, `event`, `capra_s` (integer 0-12), and `capra_s_cat` (`low`, `intermediate`, or `high`). Every prognosis `UnitKey` needs exactly one clinical row. Patients with missing required clinical values are excluded from both models.

Use R 4.2 or newer for current `Hmisc` releases, or recreate the original R environment for a historical comparison. Install the dependencies with `install.packages(c("survival", "compareC", "Hmisc", "boot", "survIDINRI"))`. From the repository root, use a fresh output directory:

```bash
Rscript --vanilla scripts/statistical_analysis/run_capra_s_reclassification.R \
    results/project_id/prognosis.csv \
    /path/to/clinical_data.csv \
    results/statistical_analysis/capra_reclassification
```

For two or more cohorts, pass one `LABEL PROGNOSIS_CSV CLINICAL_CSV` triple per cohort, followed by the output directory. The script reports pooled (`combined`) and per-cohort results.

| Output | Contents |
| --- | --- |
| `capra_s_cohort_summary.csv`, `capra_s_reclassification.csv` | Patient, exclusion, event, and reclassification counts; original-to-updated group counts |
| `capra_s_concordance.csv` | Harrell's C and paired `compareC` p-values for numeric scores and ordered groups |
| `capra_s_idi_nri.csv` | 10-year IDI, category-free NRI (raw `M2` and `2 * M2`), and median improvement. NRI is category-free even when the predictor is an ordered group. |
| `capra_s_analysis_settings.csv` | Analysis settings |


`--audit-thresholds` exports the historical outcome-informed threshold search without changing the fixed main analysis.


## Interpretability analysis

This analysis compares tile appearance with DoMore-v1-PCa tile scores, using a completed batch from [Many patients](#many-patients). It:

1. Re-reads each 10x and 40x tile area from the slide at 20x (about 0.48 µm/pixel), giving 1024 x 1024 tiles for 10x and 256 x 256 tiles for 40x.
2. Extracts a UNI v1 feature vector for each tile.
3. Groups the tiles of each magnification into clusters with k-means (100 clusters by default).
4. Adds each tile's DoMore-v1-PCa score (the mean of the five ensemble models) and summarizes the scores for each cluster.

### Build

Use Docker on Linux x86-64. A full run needs an NVIDIA GPU, a CUDA 12.8-compatible driver, and the NVIDIA Container Toolkit. Request access to the [UNI v1 weights](https://huggingface.co/MahmoodLab/UNI) and place the approved `pytorch_model.bin` in `models/uni/` or another access-controlled directory.

Build from the repository root. The image includes Python, OpenSlide, the CUDA-enabled UNI runtime, and CPU clustering and figure dependencies.

```bash
docker build --platform linux/amd64 --pull -f Dockerfile.interpretability -t domore-interpretability:local .
```

### Run

Edit only the settings at the top of [scripts/run_interpretability_docker.sh](scripts/run_interpretability_docker.sh). Set `input_list` and `prognosis_batch` to the CSV and output directory of the same completed prognosis batch. The batch must contain the tile-level inference file lists. Keep `output_dir` outside the prognosis batch. Relative settings are resolved from the repository root.

Use absolute `scan_location` paths in the `patient_id,scan_location` CSV. Keep slide basenames unchanged; use custom mounts if companion files or symlink targets are outside the automatically mounted directories.

Preview first, then run on the GPU:

```bash
bash scripts/run_interpretability_docker.sh --plan-only
bash scripts/run_interpretability_docker.sh
```

The preview needs neither a GPU nor the UNI checkpoint and writes nothing. The full run uses `gpu`, `batch_size`, and `n_clusters` from the script; `n_clusters` defaults to 100 per grid. 

`lowres_tiles_per_patient` (default 100) and `highres_tiles_per_patient` (default 1,000) cap the number of tiles sampled to fit k-means, pooled across each patient's slides. All exported tiles still get a cluster assignment.

The launcher prints a fresh run directory under `/output`, visible under `$OUTPUT_ROOT` on the host. To choose the name, pass `--output-root /output/my_run`; the child directory must not already exist.

| Folder | Contents |
| --- | --- |
| `tiles/` | 20x tiles and `export_index.json` |
| `features/` | UNI features (one HDF5 file per slide and magnification) and `feature_index.json` |
| `clusters/` | Cluster centres for each magnification and `tile_clusters.csv` with each tile's cluster |
| `histotyping/` | `tile_clusters_with_histotyping.csv` with each tile's score, and score summaries for each cluster |

### Figures

Figures are optional and use the same Docker image.

Set `INTERPRETABILITY_RUN` to the **completed interpretability run** from the [previous step](#run). The run directory must be writable and contain both LOWRES and HIGHRES results.

```bash
INTERPRETABILITY_RUN='path/to/interpretability/output/run_...'
bash scripts/run_interpretability_figures.sh "$INTERPRETABILITY_RUN" --n-superclusters NUM
```

The launcher reads the existing tiles, clusters, and histotyping results without changing them.
To set a fixed number of superclusters for both magnifications, add `--n-superclusters`.


- `plot_cluster_tile_summary.py` writes one PDF per magnification to `cluster_tile_figures/` in the run directory. For each cluster, it shows the tile score distribution and the six tiles closest to the cluster centre, with at most two tiles per patient.
- `supercluster_analysis.py` groups similar clusters into superclusters, using both the UNI cluster centres and the median tile score. For each magnification it writes a figure, a membership CSV, and a provenance file under `superclusters/lowres/` and `superclusters/highres/` in the run directory.

## Data protection

Logs and outputs contain slide names and file paths. Keep slides, clinical data, and results in access-controlled storage and out of Git.
