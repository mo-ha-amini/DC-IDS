import numpy as np
from scipy.stats import genpareto
import joblib
import logging

logger = logging.getLogger(__name__)

class EVTModel:
    def __init__(self, tail_size_percent: float):
        if not (0 < tail_size_percent < 1):
            raise ValueError("tail_size_percent must be between 0 and 1")
        self.tail_size_percent = tail_size_percent
        self.threshold_u = None
        self.gpd_params = None

    def fit(self, reconstruction_errors: np.ndarray):
        if reconstruction_errors.ndim != 1 or len(reconstruction_errors) == 0:
            raise ValueError("reconstruction_errors must be a non-empty 1D array")
        sorted_errors = np.sort(reconstruction_errors)
        idx = int(len(sorted_errors) * (1 - self.tail_size_percent))
        idx = min(max(idx, 0), len(sorted_errors) - 2)
        self.threshold_u = sorted_errors[idx]
        tail = reconstruction_errors[reconstruction_errors > self.threshold_u] - self.threshold_u
        if len(tail) == 0:
            logger.warning("No tail data above threshold; lowering threshold heuristically.")
            idx = int(len(sorted_errors) * (1 - self.tail_size_percent * 0.5))
            self.threshold_u = sorted_errors[max(0, min(idx, len(sorted_errors)-2))]
            tail = reconstruction_errors[reconstruction_errors > self.threshold_u] - self.threshold_u
            if len(tail) == 0:
                raise RuntimeError("Insufficient tail data for EVT fitting")
        zeta, loc, eta = genpareto.fit(tail, loc=0)
        self.gpd_params = (zeta, loc, eta)
        logger.info(f"EVT fitted: u={self.threshold_u:.6f}, params={self.gpd_params}")

    def predict_probability_unknown(self, r: float) -> float:
        if self.gpd_params is None:
            raise RuntimeError("EVT model must be fitted before predicting")
        if r <= self.threshold_u:
            return 0.0
        zeta, loc, eta = self.gpd_params
        # Use the EVT CDF so larger reconstruction errors yield larger probabilities
        p_evt = genpareto.cdf(r - self.threshold_u, zeta, loc=loc, scale=eta)
        return float(p_evt)

    def save(self, filepath: str):
        joblib.dump({'threshold_u': self.threshold_u, 'gpd_params': self.gpd_params, 'tail_size_percent': self.tail_size_percent}, filepath)

    @classmethod
    def load(cls, filepath: str):
        data = joblib.load(filepath)
        # Backward compatibility: single-model payload
        if isinstance(data, dict) and 'threshold_u' in data:
            model = cls(data['tail_size_percent'])
            model.threshold_u = data['threshold_u']
            model.gpd_params = data['gpd_params']
            return model
        raise ValueError("Legacy load only supports single-model payloads. Use load_evt_collection for multi-class data.")


def save_evt_collection(evt_map: dict[int, EVTModel], filepath: str):
    payload = {}
    for label, model in evt_map.items():
        if model.threshold_u is None or model.gpd_params is None:
            raise RuntimeError(f"EVT model for label {label} is not fitted.")
        payload[int(label)] = {
            'threshold_u': model.threshold_u,
            'gpd_params': model.gpd_params,
            'tail_size_percent': model.tail_size_percent,
        }
    joblib.dump(payload, filepath)


def load_evt_collection(filepath: str) -> dict[int, EVTModel]:
    data = joblib.load(filepath)
    if not isinstance(data, dict):
        raise ValueError("EVT collection file is corrupted or not a dict.")
    evt_map = {}
    for label, params in data.items():
        model = EVTModel(params['tail_size_percent'])
        model.threshold_u = params['threshold_u']
        model.gpd_params = params['gpd_params']
        evt_map[int(label)] = model
    return evt_map
