# ML & Deep Learning Data Pipeline Hub

Extended multi-layered ML & DL pipeline built on top of my core stack (`Python`, `NumPy`, `Pandas`, `Scikit-Learn`, `PyTorch`, `TensorFlow`) with a pure `NumPy`/`Pandas` fallback and full Hugging Face Hub integration.

![Pipeline Preview](coddy.tech.png)

## Links & Ecosystem
* **Hugging Face Profile:** https://huggingface.co/Yevhenivashchenko
* **Hugging Face Collection:** https://huggingface.co/collections/Yevhenivashchenko/ml-and-dl-data-pipeline-hub
* **Dataset Repo:** https://huggingface.co/datasets/Yevhenivashchenko/tabular-ml-dl-benchmark
* **Model Repo:** https://huggingface.co/Yevhenivashchenko/multi-backend-tabular-classifier
* **Base Project (Coddy):** https://coddy.tech/public/project/GPyEoE26duSzZIAAgOFu

## Structure
* `main.py` — entry point & unified pipeline runner
* `config.py` — configuration & parameters
* `data_pipeline.py` — IQR clipping, imputation, scaling, one-hot encoding
* `models.py` — Scikit-Learn, PyTorch, TensorFlow + pure NumPy/Pandas fallback
* `metrics.json` — evaluation results
