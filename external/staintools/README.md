# Macenko stain normalization

This folder contains the code used for Macenko stain normalization in the DoMore-v1-PCa pipeline.

## Origin

- The stain-extraction, tissue-masking, image-handling, and helper code in `source/` is adapted from [StainTools](https://github.com/Peter554/StainTools) by Peter Byfield, released under the MIT License. See [LICENSE-StainTools.txt](LICENSE-StainTools.txt).
- The scripts in `scripts/`, the `source/directory_io/` and `source/text_io/` modules, and the target stain files in `target_stains/` are not part of StainTools. They were added for this study.

## Third-party binary

`external_packages/spams-2.6.2.5-cp38-cp38-linux_x86_64.whl` is a prebuilt wheel of [SPAMS](https://github.com/getspams/spams-python) (SPArse Modeling Software), distributed under the GNU General Public License v3.
