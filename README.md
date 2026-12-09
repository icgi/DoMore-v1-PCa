# DoMore-v1-PCa

DoMore-v1-PCa uses H&E-stained whole-slide images to predict the risk of biochemical recurrence after prostate cancer surgery. This repository supports reproduction of the study *Deep learning-based prediction of prostate cancer outcome from histopathology images*.

![DoMore-v1-PCa training and inference workflow, from whole-slide images to patient-level prognosis](fig_pipeline.png)

*DoMore-v1-PCa study workflow: model training (A) and inference (B).*

## Main projects

- **Prognosis prediction:** The published [whole-slide tumour segmentation model](https://github.com/icgi/automatic-tumour-segmentation-in-WSIs) identifies tumour regions. The **DoMore-v1-PCa** MobileNetV2-based ensembles combine predictions at 10x and 40x magnification into a patient-level prognosis.
- **Statistical analysis:** Compare predicted prognosis groups against clinical follow-up and produce study figures, including Kaplan-Meier curves for recurrence-free survival.
- **Model interpretability:** Use **UNI v1**, a pathology foundation model, to represent tumour tiles so they can be clustered and compared with DoMore-v1-PCa predictions.

See the [detailed README](readme_detailed.md) for setup and usage.