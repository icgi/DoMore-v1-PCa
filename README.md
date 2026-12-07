# DoMore-v1-PCa
Inference and reproducibility pipeline for DL-based prediction of PCa outcome from histopathology images.

## End-to-end inference

After the one-time setup for [segmentation](#automatic-tumour-segmentation), [tiling](#tiling), and [normalization](#stain-normalization), install both [frozen ensembles](#domore-v1-pca-inference). From the repository root, run one command for a patient:

```bash
python3 scripts/run_pipeline.py \
	--input /path/to/slideA.svs \
	--unit-key example_patient \
	--gpu 0 --batch-size 10 \
	--output results/pipeline/example_run
```

List all of the patient's slides after `--input` if there is more than one. The launcher runs the existing segmentation, 10x/40x tiling, Macenko normalization, and pinned GPU inference commands without changing their algorithms. It uses the documented environments under `$HOME/.venvs/`; use `--segmentation-python`, `--tiling-python`, or `--normalization-python` to point to a different interpreter.

The report is `prognosis.csv` in the output directory. After tile extraction, each `segmentation/<slide>/` contains only `result_segmentation.png` and `segmentation_overlay.png`. The matching 5 MPP scan, geometry, probability maps, and other segmentation artifacts are retained in `segmentation/.artifacts/<slide>/`. The overlay does not affect tile selection or model inputs. Pass `segmentation/<slide>/` to the standalone tiling command as before; it finds the archived geometry and metadata automatically.

Raw tiles are in `tiling/<slide>/{LOWRES,HIGHRES}/`; normalized tiles are in `normalization/tiles/macenko/<slide>/{LOWRES,HIGHRES}/`. Macenko still runs separately for each slide and resolution, and inference still reads the original per-slide folders in input order. The run keeps the manifests and `inference/LOWRES/` and `inference/HIGHRES/` summaries. Inference does not start if normalization loses tiles.

After both resolutions pass validation, the runner publishes `tiles/raw/{LOWRES,HIGHRES}/` and `tiles/normalized/{LOWRES,HIGHRES}/`. Each of the four folders contains tiles from all of the patient's scans. Scan prefixes such as `scan_001__` avoid filename collisions; `tiles/scan_index.json` maps each prefix to its source slide. The combined PNGs are hard links to the originals, so the filesystem must support hard links. They do not store a second copy; treat the tiles as read-only because editing a linked file changes the original. Use a new output directory for every run, including after a failure.

As soon as the launcher creates the output directory, it writes `pipeline.log` there. Stage output stays visible in the terminal, and the log keeps stdout, stderr, stage timings, and failure details. To follow it from another terminal:

```bash
tail -F results/pipeline/example_run/pipeline.log
```

The log can contain slide names and paths. Keep it in approved access-controlled storage and out of Git. On a network mount, verify the share's access controls rather than relying only on Unix file modes.

To check a saved prediction, use the same slides, `UnitKey`, GPU environment, and inference batch size as the reference. The launcher disables cuDNN autotuning, as in the verified inference setup below. Compare to a reference CSV with the same headers:

```bash
cmp /path/to/reference_prognosis.csv results/pipeline/example_run/prognosis.csv
```

### Local CSV batch

When the local launcher is present, set `INPUT_LIST` to your CSV (default `input_list.csv`). Use one row per slide with the columns `patient_id,scan_location`. From the repository root, run `bash scripts/run_pipeline_local.sh`. Rows with the same patient ID run together, and each patient has the layout above under `<OUTPUT_ROOT>/<patient_id>/`.

In the launcher, `GPUS=(0)` runs one patient at a time. Set `GPUS=(0 1)` to run up to two patients at once, using only host GPU indices allocated to you. The next patient starts on the first free configured GPU. All slides for one patient stay on that GPU; this does not split one patient across devices. Start with two GPUs and check batch wall time, since jobs share CPU, RAM, and storage bandwidth.

The batch tags output in `<OUTPUT_ROOT>/pipeline.log` with the patient and GPU and keeps the patient-level logs. On failure it stops scheduling new patients and lets active jobs finish. Ctrl-C stops active jobs and attempts cleanup of only this batch's containers. The launcher publishes `<OUTPUT_ROOT>/prognosis.csv` with one row per patient in input-list order only after every patient succeeds and each report validates. Existing result directories, reports, and batch logs are not overwritten. Keep the local launcher, input list, and configured output root out of Git.

## Automatic tumour segmentation

Start with an H&E whole-slide image (WSI). Segmentation requires Linux, Git, `curl`, Python 3 with `venv`, and Docker with NVIDIA GPU access (NVIDIA Container Toolkit).

From the repository root, run setup once, then segment a slide:

```bash
bash scripts/setup_segmentation.sh

"$HOME/.venvs/domore-v1-pca/bin/python" scripts/run_segmentation.py \
	--input /path/to/slideA.svs \
	--output results/segmentation \
	--gpu 0
```

Setup initializes the segmentation submodule if needed, downloads and verifies the published checkpoint, and builds the Docker image from the pinned revision. See [the segmentation config](configs/segmentation.yaml) for the model, output, and cache defaults.

`--input` accepts one or more `.svs`, `.ndpi`, or `.tiff` files or directories containing those files. For the example above, the runner writes the tumour mask (`result_segmentation.png`), probability maps, and `run_metadata.json` to `results/segmentation/slideA/`. It refuses to overwrite an existing case directory. Pass that case directory to the tiling step below.

### Optional merge and SSD staging

The two options are independent and off by default. `--fast-merge` temporarily renames the class-255 tile directory instead of copying it, then restores the name. It runs the same merge in the pinned image and records the patched entry point's SHA-256 in `run_metadata.json`.

`--cache` alone stages only the WSI. Add `--stage-output` to also write the segmentation intermediates to that scratch location. The runner checks the PNG headers and mask geometry and copies the complete case, including the tiles, maps, geometry, and logs, before making it available at the final path.

```bash
"$HOME/.venvs/domore-v1-pca/bin/python" scripts/run_segmentation.py \
	--input /path/to/slideA.svs --gpu 0 \
	--output results/segmentation_ssd \
	--fast-merge --cache /path/to/local/ssd/scratch --stage-output
```

The equivalent end-to-end command is:

```bash
python3 scripts/run_pipeline.py \
	--input /path/to/slideA.svs --unit-key example_patient \
	--gpu 0 --batch-size 10 --output results/pipeline/example_run_ssd \
	--segmentation-fast-merge --segmentation-scratch /path/to/local/ssd/scratch
```

Use approved scratch storage with room for the WSI and the complete segmentation case. The destination also needs space for the entire case. Use a fresh destination and one writer per case; this is not a resume option. Copying the full case back can offset the I/O savings, so include copy time when measuring throughput. If the target can stay on the SSD, direct output there avoids copying it back.

The merge was checked for exact raw-map, smoothed-map, and mask pixels on synthetic tiles in the pinned image. Whole-slide parity and wall-time gains have not yet been measured.

### Profile segmentation tile extraction

To find out where the 1 MPP segmentation tiler spends its time, run only slide staging and tile creation in the already-built segmentation image. This does not need a GPU or checkpoint and produces the JPEGs and tile list, not a segmentation mask. Use a fresh output location:

```bash
"$HOME/.venvs/domore-v1-pca/bin/python" scripts/run_segmentation.py \
	--input /path/to/slideA.svs --tiling-only --profile-tiling \
	--cache /path/to/local/ssd/scratch --output results/segmentation_tiling_profile
```

Look for the `Tiling profile:` lines. `assembly_s` is wall time for assembling the 1 MPP image and reports the read level, block count, and buffer size. Each reader logs its cumulative `read_decode_s` (OpenSlide I/O and decode), `alpha_bgr_s` (array conversion and alpha compositing), `resize_s`, and `canvas_write_s`. The reader times can overlap, so do not sum them to estimate wall time. `output_s` covers the output grid and tile creation; its subset `encode_write_s` includes both JPEG encoding and writes. Slide staging and any SSD copy-back are outside these timers.

Omit `--tiling-only` to profile during normal segmentation. With the end-to-end launcher, add `--segmentation-profile-tiling` to record the same timings in `pipeline.log`. Profiling changes no tile settings or worker counts.

To isolate SSD caching, run the tiling-only command twice with fresh outputs under the same destination and the same explicit `--tiling-read-workers 2`. Change only `--cache`: first use the configured cache, then an approved local SSD on a different device. Omit `--stage-output` in both runs. Compare exact tile artifacts, `assembly_s`, per-reader times, peak tiler RSS, and total wall time including the scan copy. Repeat in reverse order before crediting a speedup to the cache.

### Compare assembly readers

`--tiling-read-workers {1,2}` is an experimental validation option that requires an explicit `--output`. Both counts use the same assembly code and tile settings, without the case worker queue or its retry at a different pyramid level. The flag enables profiling; omitting it keeps the existing path. Start with `--tiling-only` to avoid GPU work. From the repository root in Bash, set `WSI` and `SCRATCH` to the same slide and approved scratch path used for the first comparison. Run the reverse-order comparison with fresh private outputs:

```bash
(
	set -euo pipefail;
	umask 077;
	export LC_ALL=C;
	WSI=/path/to/slideA.svs;
	SCRATCH=/path/to/approved/scratch;
	mkdir -p results;
	RUN=$(mktemp -d results/tiling-ab.XXXXXX);
	printf 'Benchmark results: %s\n' "$RUN";
	TIMEFORMAT='wall_s=%R';
	tiling_args=(--input "$WSI" --tiling-only --cache "$SCRATCH" --stage-output);
	for readers in 2 1; do
		{ time "$HOME/.venvs/domore-v1-pca/bin/python" scripts/run_segmentation.py "${tiling_args[@]}" --tiling-read-workers "$readers" --output "$RUN/readers-$readers"; } 2>&1 | tee "$RUN/readers-$readers.log";
	done;
	grep -E 'assembly_s=|read_decode_s=|tiler_peak_rss_kib=|^wall_s=' "$RUN"/readers-*.log;
	diff -qr --exclude=run_metadata.json "$RUN/readers-1" "$RUN/readers-2";
	printf 'Tile artifacts match byte for byte.\n';
)
```

Require the JPEGs, expected grid, and ordered tile CSV to match. The two metadata files should record the same image, revision, and overlay hashes with different requested reader counts. Check `read_workers` in the profile: a one-row grid can only use one reader. Compare `assembly_s` and `wall_s`, which includes staging and copy-back. `tiler_peak_rss_kib` is peak resident memory of the Linux tiler process, including its reader threads and JPEG writing. It is not whole-container memory; `buffer_bytes` is only the shared canvas. Use `for readers in 1 2` for the forward order. Keep storage and machine load comparable across runs. The two completed pairs matched byte for byte, but both ran one reader first.

### Validate full segmentation with two readers

After the two-readers-first CPU comparison confirms exact tiles and a speed gain, compare standalone full segmentation on the same slide. This runs two GPU jobs and requires the pinned checkpoint. Keep the GPU, scratch storage, and merge settings the same. The baseline uses profiling without the experimental reader dispatch.

```bash
(
	set -euo pipefail;
	umask 077;
	export LC_ALL=C;
	WSI=/path/to/slideA.svs;
	SCRATCH=/path/to/approved/scratch;
	mkdir -p results;
	RUN=$(mktemp -d results/segmentation-ab.XXXXXX);
	printf 'Validation results: %s\n' "$RUN";
	TIMEFORMAT='wall_s=%R';
	seg_args=(--input "$WSI" --gpu 0 --cache "$SCRATCH" --stage-output --profile-tiling);
	for mode in readers-2 baseline; do
		reader_args=();
		if [[ "$mode" == readers-2 ]]; then reader_args=(--tiling-read-workers 2); fi;
		{ time "$HOME/.venvs/domore-v1-pca/bin/python" scripts/run_segmentation.py "${seg_args[@]}" "${reader_args[@]}" --output "$RUN/$mode"; } 2>&1 | tee "$RUN/$mode.log";
	done;
	grep -E 'assembly_s=|read_decode_s=|tiler_peak_rss_kib=|^wall_s=' "$RUN"/*.log;
	case_name=${WSI##*/}; case_name=${case_name%.*}; case_name=${case_name//./-};
	for artifact in scan_tiles tile_inference/probability_maps_class-{0,127,255} result_probability_{raw,smooth}.png result_segmentation.png downsampled_scan; do
		diff -qr --exclude='info_*.csv' "$RUN/baseline/$case_name/$artifact" "$RUN/readers-2/$case_name/$artifact";
	done;
	for mode in baseline readers-2; do
		"$HOME/.venvs/domore-tiling/bin/python" scripts/plan_tiles.py --resolution BOTH --input "$RUN/$mode/$case_name" --output "$RUN/plans-$mode";
	done;
	diff -qr "$RUN/plans-baseline" "$RUN/plans-readers-2";
	printf 'Segmentation artifacts and 10x/40x coordinate plans match byte for byte.\n';
)
```

Check that `run_metadata.json` records the same image, revision, checkpoint, and storage and merge modes for both runs. Confirm the experimental run reports `read_workers=2`. The comparison excludes logs, including the timestamped downsample preparation CSV. A PNG byte difference needs a decoded-pixel comparison before claiming parity. The saved artifacts from a first full-pipeline comparison matched exactly on one slide; parity and speed on other slides remain unverified.

For end-to-end validation, use two fresh pipeline output directories with the same settings and add `--segmentation-tiling-read-workers 2` only to the experimental run. The option enables tiling profiling automatically; use `--segmentation-profile-tiling` on the baseline for comparable timings. Explicitly requesting one reader also uses the experimental dispatch, so leave the reader option unset on the baseline. Compare prognosis scores and classes before using two readers for routine runs.

## Tiling

Tiling uses the tumour mask and coordinate metadata from a completed segmentation run. No separate `scan-tiling` checkout or GPU is needed. On Linux, use Python 3.8-3.11 with `venv` and the OpenSlide shared library (`libopenslide0` on Ubuntu/Debian).

```bash
python3 -m venv "$HOME/.venvs/domore-tiling"
source "$HOME/.venvs/domore-tiling/bin/activate"
python -m pip install -r requirements-tiling.txt

python scripts/plan_tiles.py --resolution BOTH \
	--input results/segmentation/slideA \
	--slides /path/to/slideA.svs \
	--output results/tiling
```

For a batch, list all segmentation case directories under `--input` and their matching WSIs under `--slides`. Match the WSI basenames recorded in `run_metadata.json`. Omit `--slides` to write only coordinate plans. Use `LOWRES` for 10x (the default) or `HIGHRES` for 40x. The command writes separate JSON plans and, when requested, 512 x 512 PNGs under `<output>/<case>/<resolution>/`. It refuses to overwrite an existing plan or tile directory.

The tile geometry and resize behavior are adapted from `scan-tiling` version 1 at the revision recorded in [the tiling config](configs/tiling.yaml). Confirm redistribution clearance before publishing this adaptation.

## Stain normalization

The two original Macenko scripts run from this repository without a separate StainTools checkout. They use the saved `LOWRES` target for 10x tiles and `HIGHRES` for 40x tiles. The original SPAMS wheel requires Python 3.8 on x86-64 Linux. On Ubuntu 20.04, install `python3.8-venv`, `libblas3`, `liblapack3`, `libgl1`, and `libglib2.0-0` before setting up the environment.

From the repository root:

```bash
mkdir -p "$HOME/.venvs"
python3.8 -m venv "$HOME/.venvs/domore-normalization"
source "$HOME/.venvs/domore-normalization/bin/activate"
python -m pip install -r requirements-normalization.txt

export PYTHONPATH="$PWD/external/staintools"
config=configs/normalization_lowres.json
python external/staintools/scripts/calc_case_tile_stains_edited.py --config "$config"
python external/staintools/scripts/normalize_tiles_by_case_edited.py --config "$config"
```

Repeat both steps with [the HIGHRES config](configs/normalization_highres.json) for 40x. Set `base_tile_dir` in the selected config to the tiling output root. Paths are relative to the repository root, and each case directory under `base_tile_dir` must contain the selected resolution's tile directory.

With the default configs, step 1 writes `results/normalization/stains/<case>/<resolution>/stain_data_macenko.json`. Step 2 writes PNGs to `results/normalization/tiles/macenko/<case>/<resolution>/` without changing the raw tiles. The scripts expect new output directories. Check warnings and confirm the output tile counts before continuing, since the original scripts can skip unreadable tiles or cases without usable stain estimates.

The files were copied from the local StainTools checkout at base revision `b2acbc39c7380e723b734756fc31c993becd8e31`. The edited scripts, edited directory mapper, and target JSONs were working-tree additions, not part of that commit. Confirm redistribution permissions for these files and the GPLv3 SPAMS wheel before publishing. No target preview images or study-specific configs are included.

| Original asset | SHA-256 |
| --- | --- |
| [LOWRES target](external/staintools/target_stains/LOWRES/stain_macenko_elementwise.json) | `2a7653dd00d2382256f2d8b996471a5664101361b879db48787ef44f520965e2` |
| [HIGHRES target](external/staintools/target_stains/HIGHRES/stain_macenko_elementwise.json) | `18b1310952ff73d6f7201e9af26e5459c94f5bd3225f1a8fe7febfa4ae10ee19` |
| SPAMS 2.6.2.5 wheel | `d7b67644626f83aaee93845df9172b50f6decdc95dcd73ddb4d115c00217729c` |

## DoMore-v1-PCa inference

Run one resolution at a time with the corresponding approved frozen ensemble. The runner identifies the ensemble by SHA-256 and rejects tile directories for the other resolution. No training code or original checkout is needed. Keep model weights, patient manifests, tiles, and results out of Git.

| Resolution | Local model path | Model config |
| --- | --- | --- |
| 10x (`LOWRES`) | `models/inference/LOWRES/ensemble.pb` | [LOWRES](configs/inference_lowres.json) |
| 40x (`HIGHRES`) | `models/inference/HIGHRES/ensemble.pb` | [HIGHRES](configs/inference_highres.json) |

For 40x, create a local manifest at `data/patients_40x.json`. Use one `UnitKey` for each patient and list that patient's normalized `HIGHRES` tile directories in `ScanPaths`. Paths can be relative to the manifest. The runner does not infer patient identity from slide names.

```json
[
	{
		"UnitKey": "example_patient",
		"ScanPaths": ["../results/normalization/tiles/macenko/example_slide/HIGHRES"]
	}
]
```

From the repository root, run with Docker and NVIDIA GPU access. The pinned NVIDIA 22.09 TensorFlow 1 image was verified on an A100 (TensorFlow 1.15.5, Python 3.8.10, NumPy 1.21.1, CUDA 11.8, cuDNN 8.6). The command reuses the exact local image if cached; otherwise Docker pulls it.

```bash
resolution=HIGHRES
manifest=data/patients_40x.json
image=nvcr.io/nvidia/tensorflow@sha256:7895614efa7e106e67027d89f3ebff8d605c2650283bc2ca23fce456cebbd129
cached_image=sha256:6dfd945c07a4ada5b5c90c888c8d15e0b7e13cb0659acd8c86771a43ec6b4a5b
if docker image inspect "$cached_image" >/dev/null 2>&1; then
	image="$cached_image"
fi
mkdir -p results/inference
docker run --rm --network none --gpus device=0 --user "$(id -u):$(id -g)" \
	-e HOME=/tmp -e TF_CUDNN_USE_AUTOTUNE=0 \
	-v "$PWD:/pipeline:ro" -v "$PWD/results/inference:/out" -w /pipeline \
	--entrypoint python3 "$image" -B scripts/run_inference.py \
	-i "$manifest" -t "models/inference/$resolution/ensemble.pb" \
	-g 0 -b 2 -o "/out/${resolution,,}_smoke"
```

For 10x, use `resolution=LOWRES` and `manifest=data/patients_10x.json` with normalized `LOWRES` tile directories. For a quick test at either resolution, point `ScanPaths` to a separate directory named `LOWRES` or `HIGHRES` containing only a few normalized 512 x 512 RGB PNGs. The batch size controls memory use, not the number of tiles scored. Use a new output directory for each run. To validate the manifest and model hash without running TensorFlow, append `--check-inputs` to the runner arguments.

The runner writes `inference_results.csv`, per-patient JSON, and per-tile CSVs under `file_lists/`. Each patient score pools all tile features before classification and averages the five class-1 probabilities. `run_metadata.json` records the model and runtime. On A100, the new and legacy runners matched exactly on three synthetic tiles per resolution with cuDNN autotuning disabled in both runs. A small 10x study-tile comparison was also accepted; 40x study-tile parity is still pending.

## DoMore-v1-PCa Prognosis Report

After running both resolutions, combine the existing patient-level `ensemble` scores with standard Python. Use manifests with the same patients and the same slides grouped under each `UnitKey` at both resolutions. The report checks that patient keys match and that each run used the expected resolution and pinned model; it does not check slide grouping.

```bash
python3 scripts/summarize_prognosis.py \
	--lowres results/inference/lowres_smoke \
	--highres results/inference/highres_smoke \
	--output results/inference/domore_v1_pca_prognosis.csv
```

The report keeps the two scores separate and unrounded as `DoMore-v1-PCa_10x_score` and `DoMore-v1-PCa_40x_score`. The corresponding `DoMore-v1-PCa_10x_class` and `DoMore-v1-PCa_40x_class` are `Poor` for scores strictly above `0.474` and `0.419`, respectively, and `Good` otherwise, including an exact tie. `DoMore-v1-PCa_combined_class` is `Good` or `Poor` when the two classes agree and `Uncertain` when they disagree. The command needs no GPU and will not overwrite an existing report. The cutoff and pairing behavior is tested; agreement with the original study's patient classifications is still pending verification.
