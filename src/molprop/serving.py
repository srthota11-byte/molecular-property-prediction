"""Bounded structure validation, CPU inference, and PNG depiction."""

import base64
import csv
import io
import math
from threading import Lock

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from .serving_bundle import DEFAULT, MODELS, verify_bundle
from .structures import canonical, parse_smiles


MAX_SMILES = 2048
MAX_ATOMS = 256
MAX_CSV_BYTES = 256 * 1024
MAX_ROWS = 500
INFERENCE_BATCH = 32
TARGET = "log10(aqueous solubility / (mol/L))"


class InputError(ValueError):
    def __init__(self, code, message, status=422):
        super().__init__(message)
        self.code, self.status = code, status


def select_models(requested):
    if requested is None:
        return [DEFAULT]
    if not isinstance(requested, list) or not requested or len(requested) > len(MODELS):
        raise InputError("invalid_models", "Select between one and four known models.")
    for model in requested:
        if not isinstance(model, str) or model not in MODELS:
            raise InputError("unknown_model", "Use a model ID listed by /api/models.")
    if len(set(requested)) != len(requested):
        raise InputError("invalid_models", "Select each model at most once.")
    return requested


def parse_structure(smiles):
    if not isinstance(smiles, str):
        raise InputError("invalid_smiles", "SMILES must be text.")
    if len(smiles) > MAX_SMILES:
        raise InputError("oversize_input", f"SMILES may contain at most {MAX_SMILES:,} characters.")
    text = smiles.strip()
    if not text or any(not "!" <= char <= "~" for char in text):
        raise InputError("invalid_smiles", "Enter one valid SMILES string.")
    molecule = parse_smiles(text)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise InputError("invalid_smiles", "RDKit could not parse and sanitize this SMILES.")
    if molecule.GetNumAtoms() > MAX_ATOMS:
        raise InputError("oversize_input", f"Molecules may contain at most {MAX_ATOMS} RDKit atoms.")
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise InputError("disconnected_structure", "Use a single connected structure without separate salt fragments.")
    if not any(atom.GetAtomicNum() == 6 for atom in molecule.GetAtoms()):
        raise InputError("outside_supported_scope", "This predictor accepts carbon-containing molecules.")
    return canonical(molecule), molecule


def read_csv(data):
    try:
        stream = io.StringIO(data.decode("utf-8-sig"), newline="")
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or len(header) != len(set(header)) or "" in header or "smiles" not in header:
            raise InputError("invalid_csv", "CSV needs one named smiles column and may include an id column.", 400)
        source = header.index("smiles")
        identifier = header.index("id") if "id" in header else None
        rows = []
        for number, row in enumerate(reader, 1):
            if number > MAX_ROWS:
                raise InputError("too_many_rows", f"CSV may contain at most {MAX_ROWS} data rows.", 413)
            if len(row) != len(header):
                raise InputError("invalid_csv", f"Data row {number} has the wrong number of fields.", 400)
            rows.append((row[identifier] if identifier is not None else "", row[source]))
        if not rows:
            raise InputError("invalid_csv", "CSV must contain at least one data row.", 400)
        return rows
    except (csv.Error, UnicodeDecodeError) as error:
        raise InputError("invalid_csv", "Upload well-formed UTF-8 CSV with valid quoting.", 400) from error


def depict(molecule):
    drawer = rdMolDraw2D.MolDraw2DCairo(760, 480)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.bondLineWidth = 2.5
    options.padding = 0.16
    drawer.DrawMolecule(molecule)
    drawer.FinishDrawing()
    return base64.b64encode(drawer.GetDrawingText()).decode("ascii")


class CpuModels:
    def __init__(self, directory):
        import joblib
        import torch
        from .graphs import load_checkpoint

        blobs, self.benchmark = verify_bundle(directory)
        if torch.version.cuda is not None or torch.version.hip is not None:
            raise ValueError("Install the pinned CPU-only Torch build for this app")
        torch.set_num_threads(4)
        self.graph = load_checkpoint(blobs.pop(DEFAULT), "cpu")
        self.classical = {name: joblib.load(io.BytesIO(blob)) for name, blob in blobs.items()}

    def predict(self, model, structures):
        import numpy as np
        from threadpoolctl import threadpool_limits
        from .features import featurize

        if model == DEFAULT:
            from .graphs import graph, predict

            graphs = [graph(key, smiles) for key, smiles in structures]
            return predict(self.graph, graphs, device="cpu", batch_size=INFERENCE_BATCH)
        if model == "train_median":
            features = np.zeros((len(structures), 1))
        else:
            features = featurize(structures, include_morgan=model == "xgb_morgan_descriptors").combined
        with threadpool_limits(limits=1, user_api="blas"):
            values = self.classical[model].predict(features).tolist()
        return dict(zip((key for key, _ in structures), values, strict=True))


def aligned(predictor, model, structures):
    values = predictor.predict(model, structures)
    if values.keys() != {key for key, _ in structures} or not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Prediction ID alignment or finiteness check failed")
    return values


class Service:
    def __init__(self, predictor):
        self.predictor = predictor
        self.lock = Lock()

    def single(self, smiles, models):
        with self.lock:
            canonical_smiles, molecule = parse_structure(smiles)
            rows = [("single", canonical_smiles)]
            try:
                values = {model: aligned(self.predictor, model, rows)["single"] for model in models}
                image = depict(molecule)
            except (ValueError, RuntimeError, OverflowError, TypeError) as error:
                raise InputError("prediction_failure", "A selected model or depiction could not complete this structure.") from error
        return {"canonical_smiles": canonical_smiles, "predictions": values, "target": TARGET, "png_base64": image}

    def batch(self, raw, models):
        inputs = read_csv(raw)
        with self.lock:
            results, valid = {}, []
            for number, (identifier, smiles) in enumerate(inputs, 1):
                structure = {"row": number, "id": identifier, "smiles": smiles,
                             "canonical_smiles": None, "predictions": {}, "error": None}
                key = str(number)
                results[key] = structure
                try:
                    structure["canonical_smiles"], _ = parse_structure(smiles)
                    valid.append((key, structure["canonical_smiles"]))
                except InputError as error:
                    structure["error"] = {"code": error.code, "message": str(error)}
            for model in models:
                for start in range(0, len(valid), INFERENCE_BATCH):
                    chunk = valid[start:start + INFERENCE_BATCH]
                    try:
                        values = aligned(self.predictor, model, chunk)
                    except (ValueError, RuntimeError, OverflowError, TypeError):
                        values = {}
                        for pair in chunk:
                            try:
                                values.update(aligned(self.predictor, model, [pair]))
                            except (ValueError, RuntimeError, OverflowError, TypeError):
                                row = results[pair[0]]
                                if row["error"] is None:
                                    row["error"] = {"code": "prediction_failure", "message": "A selected model could not predict this row."}
                    for key, value in values.items():
                        results[key]["predictions"][model] = value
        return {"models": models, "rows": list(results.values()), "target": TARGET}
