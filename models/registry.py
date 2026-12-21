from typing import Dict, List


def available_backends() -> Dict[str, bool]:
    backends = {"numpy": True, "pandas": True, "sklearn": False, "pytorch": False, "tensorflow": False}
    for name, mod in [("sklearn", "sklearn"), ("pytorch", "torch"), ("tensorflow", "tensorflow")]:
        try:
            __import__(mod)
            backends[name] = True
        except ImportError:
            backends[name] = False
    return backends


def candidate_models() -> List[str]:
    return [
        "logreg_numpy_fallback",
        "mlp_numpy_fallback",
        "sklearn_hist_gb",
        "pytorch_mlp",
        "tensorflow_dense",
    ]
