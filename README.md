# DoMore-v1-PCa
Inference and reproducibility pipeline for DL-based prediction of PCa outcome from histopathology images.

## Tiling

Tiling uses the tumour mask and coordinate metadata from a completed segmentation run. No separate `scan-tiling` checkout or GPU is needed. On Linux, use Python 3.8-3.11 with `venv` and the OpenSlide shared library (`libopenslide0` on Ubuntu/Debian).

```bash
python3 -m venv "$HOME/.venvs/domore-tiling"
source "$HOME/.venvs/domore-tiling/bin/activate"
python -m pip install -r requirements-tiling.txt

python scripts/plan_tiles.py --resolution BOTH \
	--input /path/to/segmentation/slideA \
	--slides /path/to/slideA.svs \
	--output results/tiling
```

For a batch, list all segmentation case directories under `--input` and their matching WSIs under `--slides`. Match the WSI basenames recorded in `run_metadata.json`. Omit `--slides` to write only coordinate plans. Use `LOWRES` for 10x (the default) or `HIGHRES` for 40x. The command writes separate JSON plans and, when requested, 512 x 512 PNGs under `<output>/<case>/<resolution>/`. It refuses to overwrite an existing plan or tile directory.

The tile geometry and resize behavior are adapted from `scan-tiling` version 1 at the revision recorded in [the tiling config](configs/tiling.yaml). Confirm redistribution clearance before publishing this adaptation.
