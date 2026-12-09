"""Versioned RDKit graph tensors, edge-conditioned MPNN, and inference."""

import io
import math

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing, global_mean_pool

from .structures import canonical, parse_smiles


ATOM_CATEGORIES = {
    "atomic_number": list(range(1, 119)),
    "formal_charge": list(range(-4, 5)),
    "degree": list(range(9)),
    "total_hydrogens": list(range(9)),
    "chirality": ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW",
                  "CHI_TETRAHEDRAL", "CHI_ALLENE", "CHI_SQUAREPLANAR",
                  "CHI_TRIGONALBIPYRAMIDAL", "CHI_OCTAHEDRAL", "CHI_OTHER"],
    "cip": ["unset", "R", "S", "r", "s"],
}
BOND_CATEGORIES = {
    "bond_type": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "DATIVE", "DATIVEONE",
                  "DATIVEL", "DATIVER", "ZERO", "QUADRUPLE", "QUINTUPLE", "HEXTUPLE"],
    "stereochemistry": ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS",
                         "STEREOTRANS", "STEREOATROPCW", "STEREOATROPCCW"],
}
ATOM_NUMERICAL = ["aromatic_0_or_1", "in_ring_0_or_1", "isotope_mass_number_div_256"]
BOND_NUMERICAL = ["conjugated_0_or_1", "in_ring_0_or_1"]
ATOM_WIDTH = sum(len(values) + 1 for values in ATOM_CATEGORIES.values()) + len(ATOM_NUMERICAL)
BOND_WIDTH = sum(len(values) + 1 for values in BOND_CATEGORIES.values()) + len(BOND_NUMERICAL)
GRAPH_SCHEMA = {
    "version": "1",
    "encoding": "FP32 one-hot per categorical field with a trailing unknown slot, then numerical fields",
    "atom_categories": [[name, values] for name, values in ATOM_CATEGORIES.items()],
    "bond_categories": [[name, values] for name, values in BOND_CATEGORIES.items()],
    "atom_numerical": ATOM_NUMERICAL, "bond_numerical": BOND_NUMERICAL,
    "atom_width": ATOM_WIDTH, "bond_width": BOND_WIDTH,
    "isotope_default": "0 for unspecified isotopes, otherwise the RDKit mass number divided by 256",
    "hydrogens": "RDKit GetTotalNumHs(includeNeighbors=True)",
    "edge_order": "RDKit bond order, begin-to-end then end-to-begin with identical bond features",
}
ATOM_INDEX = tuple({value: index for index, value in enumerate(values)} for values in ATOM_CATEGORIES.values())
BOND_INDEX = tuple({value: index for index, value in enumerate(values)} for values in BOND_CATEGORIES.values())


def one_hot_fields(values, indices, numeric):
    encoded = []
    for value, index in zip(values, indices, strict=True):
        bits = [0] * (len(index) + 1)
        bits[index.get(value, len(index))] = 1
        encoded.extend(bits)
    return encoded + numeric


def graph(molecule_id, smiles):
    """Build a structure-only graph and retain its caller-supplied molecule ID."""
    try:
        mol = parse_smiles(smiles)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError("invalid or empty SMILES")
        structure = canonical(mol)
        if structure != smiles:
            mol = parse_smiles(structure)
        nodes = []
        for atom in mol.GetAtoms():
            values = [atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetDegree(),
                      atom.GetTotalNumHs(includeNeighbors=True), str(atom.GetChiralTag()),
                      atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else "unset"]
            nodes.append(one_hot_fields(values, ATOM_INDEX, [
                atom.GetIsAromatic(), atom.IsInRing(), atom.GetIsotope() / 256,
            ]))
        edges, attributes = [], []
        for bond in mol.GetBonds():
            begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edges.extend(((begin, end), (end, begin)))
            features = one_hot_fields([str(bond.GetBondType()), str(bond.GetStereo())], BOND_INDEX,
                                      [bond.GetIsConjugated(), bond.IsInRing()])
            attributes.extend((features, features))
        return Data(
            x=torch.tensor(nodes, dtype=torch.float32).reshape(-1, ATOM_WIDTH),
            edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous(),
            edge_attr=torch.tensor(attributes, dtype=torch.float32).reshape(-1, BOND_WIDTH),
            molecule_id=molecule_id,
        )
    except Exception as error:
        raise ValueError(f"{molecule_id}: graph construction failed ({error})") from error


class EdgeLayer(MessagePassing):
    def __init__(self, hidden, dropout):
        super().__init__(aggr="add")
        self.message_mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.update_mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, edge_index, bond_state):
        incoming = self.propagate(edge_index, x=x, bond_state=bond_state)
        return self.norm(x + self.dropout(self.update_mlp(torch.cat((x, incoming), dim=-1))))

    def message(self, x_j, bond_state):
        return self.message_mlp(torch.cat((x_j, bond_state), dim=-1))


class MPNN(nn.Module):
    def __init__(self, hidden, layers, dropout):
        super().__init__()
        self.atom_encoder = nn.Linear(ATOM_WIDTH, hidden)
        self.bond_encoder = nn.Linear(BOND_WIDTH, hidden)
        self.layers = nn.ModuleList(EdgeLayer(hidden, dropout) for _ in range(layers))
        self.head = nn.Sequential(
            nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, batch):
        atoms, bonds = self.atom_encoder(batch.x), self.bond_encoder(batch.edge_attr)
        for layer in self.layers:
            atoms = layer(atoms, batch.edge_index, bonds)
        pooled = global_mean_pool(atoms, batch.batch, size=batch.num_graphs)
        counts = batch.ptr.diff().to(dtype=atoms.dtype).log1p().unsqueeze(-1)
        return self.head(torch.cat((pooled, counts), dim=-1)).squeeze(-1)


def load_checkpoint(source, device="cpu"):
    """Load a trusted project state_dict and reconstruct its architecture."""
    stream = io.BytesIO(source) if isinstance(source, bytes) else source
    payload = torch.load(stream, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1 or payload["graph_schema"] != GRAPH_SCHEMA["version"]:
        raise ValueError("Unsupported checkpoint or graph schema version")
    model = MPNN(**payload["architecture"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()


def predict_batches(model, batches, device):
    model.eval()
    predictions = {}
    with torch.inference_mode():
        for batch in batches:
            values = model(batch.to(device))
            if values.shape != (len(batch.molecule_id),):
                raise ValueError(f"Invalid model output shape {tuple(values.shape)}")
            for molecule_id, value in zip(batch.molecule_id, values.cpu().tolist(), strict=True):
                if molecule_id in predictions or not math.isfinite(value):
                    raise ValueError(f"{molecule_id}: duplicate or nonfinite graph prediction")
                predictions[molecule_id] = value
    return predictions


def predict(model, graphs, device="cpu", batch_size=64):
    """Return one finite prediction per supplied graph, keyed by molecule ID."""
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    return predict_batches(model, loader, device)
