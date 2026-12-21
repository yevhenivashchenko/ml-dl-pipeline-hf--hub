import json
from pathlib import Path
from typing import Any, Dict


def save_experiment_report(report: Dict[str, Any], output_path: str = "reports/experiment_summary.json") -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return str(path)
