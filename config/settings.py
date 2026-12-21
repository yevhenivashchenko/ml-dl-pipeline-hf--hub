from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class PipelineConfig:
    numeric_features: List[str] = field(
        default_factory=lambda: ["feature_a", "feature_b", "feature_c", "feature_d", "feature_e"]
    )
    categorical_features: List[str] = field(
        default_factory=lambda: ["segment", "region", "channel"]
    )
    target_column: str = "target"
    iqr_multiplier: float = 1.5
    missing_threshold: float = 0.30
    drift_z_threshold: float = 2.5
    primary_metric: str = "roc_auc"
    secondary_metric: str = "f1_score"
    hf_username: str = "Yevhenivashchenko"
    hf_dataset_repo: str = "Yevhenivashchenko/tabular-ml-dl-benchmark"
    hf_model_repo: str = "Yevhenivashchenko/multi-backend-tabular-classifier"
    hf_collection_url: str = "https://huggingface.co/collections/Yevhenivashchenko/ml-and-dl-data-pipeline-hub"
    github_repo_url: str = "https://github.com/yevhenivashchenko/ml-dl-pipline-hf--hub"
    coddy_project_url: str = "https://coddy.tech/public/project/GPyEoE26duSzZIAAgOFu"
    expected_dtypes: Dict[str, str] = field(
        default_factory=lambda: {
            "feature_a": "float",
            "feature_b": "float",
            "feature_c": "float",
            "feature_d": "float",
            "feature_e": "float",
            "segment": "str",
            "region": "str",
            "channel": "str",
        }
    )
