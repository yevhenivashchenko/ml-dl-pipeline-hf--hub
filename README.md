# ML & Deep Learning Data Pipeline Hub

This repository is an advanced continuation and architectural expansion of my original project on Coddy, which I built while learning. While the Coddy project served as my initial learning foundation, this GitHub repository together with Hugging Face is a standalone, extended engineering hub—built as a practical continuation and add-on rather than a collection of study or tutorial materials.

The pipeline is built around my core stack (`Python`, `NumPy`, `Pandas`, `Scikit-Learn`, `PyTorch`, `TensorFlow`) with a safe `pure NumPy/Pandas` fallback, data quality and drift checks, experiment reporting, visual media, and cross-platform synchronization across GitHub, Hugging Face, and Coddy.

## Project Media & Visuals

### 1. Multi-Layered Architecture
![Multi-Layered Architecture](<media/Code_Generated_Image (1).png>)

### 2. Model Performance Comparison
![Model Performance Comparison](media/Code_Generated_Image.png)

### 3. Hugging Face Profile & Collection
![Hugging Face Profile and Collection](media/huggingfaceYevhenIvashchenkoCollections.jpg)

### 4. Coddy Base Project Preview
![Coddy Base Project Preview](coddy.tech.png)

## Ecosystem & Links
* **Hugging Face Profile:** https://huggingface.co/Yevhenivashchenko
* **Hugging Face Collection:** https://huggingface.co/collections/Yevhenivashchenko/ml-and-dl-data-pipeline-hub
* **Dataset Repository:** https://huggingface.co/datasets/Yevhenivashchenko/tabular-ml-dl-benchmark
* **Model Repository:** https://huggingface.co/Yevhenivashchenko/multi-backend-tabular-classifier
* **Base Learning Project (Coddy):** https://coddy.tech/public/project/GPyEoE26duSzZIAAgOFu

## Architecture & Repository Structure
* `config/` (`config/settings.py`) — feature definitions, IQR outlier thresholds, drift thresholds, data schema, and ecosystem links
* `pipelines/` (`pipelines/quality_check.py`) — data preprocessing, missing-value checks, drift z-score calculation, and dataset quality reports
* `models/` (`models/registry.py`) — backend availability checks (`NumPy`, `Pandas`, `Scikit-Learn`, `PyTorch`, `TensorFlow`) and model registry
* `experiments/` (`experiments/run_benchmark.py`) — benchmark execution and experiment summary export
* `integrations/` (`integrations/hf_sync.py`) — artifact synchronization with Hugging Face Hub via `HF_TOKEN` with safe fallback when offline or without a token
* `media/` (`media/Code_Generated_Image (1).png`, `media/Code_Generated_Image.png`, `media/huggingfaceYevhenIvashchenkoCollections.jpg`) — architecture diagram, metric comparison charts, and Hugging Face ecosystem preview
* `reports/` (`reports/experiment_summary.json`, `reports/experiment_summary.md`) — structured evaluation reports
* Root pipeline modules (`main.py`, `config.py`, `data_pipeline.py`, `models.py`, `metrics.json`) — core execution entry points and baseline metrics (`LogReg (NumPy Fallback)`: ROC-AUC `0.7696`, F1 `0.7736`; `MLP (NumPy Fallback)`: ROC-AUC `0.7499`, F1 `0.7729`)
