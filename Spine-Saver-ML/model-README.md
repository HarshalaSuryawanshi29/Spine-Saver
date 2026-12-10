# Spine-Saver ML (Model Documentation)

This file mirrors the primary ML README and focuses on model-related notes, data, and diagnostics.

## Purpose

Contains information useful when experimenting with the posture classifier and evaluating model outputs.

## Model Artifacts & Plots

Look in `data/processed/plots/` for generated diagnostics and visualizations, for example:

- `class_distribution.png` — dataset class balance
- `model_comparison.png` — performance comparison between models
- `combined_roc_curves.png` — ROC curves across classifiers

## Reproducible Experiments

- Use the raw data in `data/raw/` as input to the preprocessing pipeline.
- Regenerate plots and reports into `data/processed/` so results are reproducible and tracked.

## See Also

- `README.md` in the `Spine-Saver-ML/` folder for runtime and hardware notes.