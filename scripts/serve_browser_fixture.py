"""Serve the production frontend against synthetic predictions for offline CI."""

import json
from pathlib import Path

import uvicorn

from molprop.app import create_app


class SyntheticPredictor:
    def __init__(self, _):
        self.benchmark = json.loads(Path("docs/public/benchmark-public.json").read_bytes())

    def predict(self, model, structures):
        adjustment = 0.25 if model == "mpnn" else 0.5
        return {key: -len(smiles) / 10 - adjustment for key, smiles in structures}


if __name__ == "__main__":
    app = create_app(Path("."), Path("frontend/dist"), predictor_factory=SyntheticPredictor)
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)
