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
