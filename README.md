# DoMore-v1-PCa
Inference and reproducibility pipeline for DL-based prediction of PCa outcome from histopathology images.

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
