import hashlib
import io
import json
from dataclasses import replace

import pytest

from molprop.data import Pin, build, fetch, main, parse_tsv, provenance
from molprop.split import Molecule, assign, check_overlap
from molprop.structures import keys


def tsv(entries):
    return ("Drug_ID\tDrug\tY\n" + "".join(
        f"name-{i}\t{smiles}\t{label}\n" for i, (smiles, label) in enumerate(entries)
    )).encode()


def pin(payload, rows):
    return Pin("https://example.invalid/data", 123, hashlib.sha256(payload).hexdigest(),
               len(payload), rows, 1)


def test_fetch_validates_input_and_preserves_cache(tmp_path):
    payload = tsv([("CCO", -2)])
    cache = tmp_path / "raw.tsv"
    local = tmp_path / "download.tsv"
    local.write_bytes(payload)
    source = pin(payload, 1)
    assert fetch(source, cache, local)["acquisition"] == "local_file"
    assert fetch(source, cache)["sha256"] == source.sha256
    local.write_bytes(payload.replace(b"-2", b"-3"))
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(source, cache, local)
    assert cache.read_bytes() == payload
    cache.write_bytes(local.read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(source, cache)
    with pytest.raises(ValueError, match="size"):
        fetch(replace(source, size=3), cache)


def test_fetch_sends_project_user_agent_and_timeout(monkeypatch, tmp_path):
    payload = tsv([("CCO", -2)])

    def response(request, *, timeout):
        assert request.full_url == "https://example.invalid/data"
        assert request.get_header("User-agent") == "molprop/0.1.0"
        assert timeout == 1
        return io.BytesIO(payload)

    monkeypatch.setattr("molprop.data.urlopen", response)
    report = fetch(pin(payload, 1), tmp_path / "cache.tsv")
    assert report["acquisition"] == "download"
    assert report["retrieved_utc"]


@pytest.mark.parametrize(("payload", "rows", "message"), [
    (b"id\tDrug\tY\n", 0, "header"),
    (b"Drug_ID\tDrug\tY\nname\tCC\n", 1, "fields"),
    (tsv([("CCO", 1)]), 2, "row count"),
    (b"Drug_ID\tDrug\tY\nname\t\xff\t1\n", 1, "UTF-8"),
])
def test_schema_failures(payload, rows, message):
    with pytest.raises(ValueError, match=message):
        parse_tsv(payload, rows)


def test_tdc_tabular_quotes_preserve_literal_name_quotes():
    payload = b'Drug_ID\tDrug\tY\n"Some "quoted" name"\t"CCO"\t-1\n'
    assert parse_tsv(payload, 1) == [('Some "quoted" name', "CCO", "-1")]
    _, manifest = build(pin(payload, 1), payload)
    assert manifest["accounting"]["retained"] == 1


def test_row_accounting_and_duplicate_conflicts():
    entries = [("", 1), ("C(", 1), ("CCC", "inf"), ("CCC", "NaN"),
               ("CCC", ""), ("CC.C", 1), ("[Na+]", 1),
               ("CCO", -9), ("[CH3:2]CO", -3), ("OCC", -3),
               ("C[NH3+]", 90), ("CC(=O)O", -90)]
    payload = tsv(entries)
    outputs, manifest = build(pin(payload, len(entries)), payload)
    rows = [json.loads(line) for line in outputs["private/source_rows.jsonl"].splitlines()]
    groups = [json.loads(line) for line in outputs["private/retained_groups.jsonl"].splitlines()]
    assert [row["source_row"] for row in rows] == list(range(1, 13))
    assert manifest["accounting"] == {
        "raw": 12, "rejected": 7, "merged": 2, "retained": 3,
        "duplicate_groups": 1, "conflicting_duplicate_groups": 1,
        "exclusions": {"blank_smiles": 1, "invalid_smiles": 1, "invalid_label": 3,
                       "disconnected": 1, "no_carbon": 1},
    }
    duplicate = next(group for group in groups if group["multiplicity"] == 3)
    assert duplicate["source_rows"] == [8, 9, 10]
    assert duplicate["distinct_labels"] == 2
    assert duplicate["conflicting_member_count"] == 1
    assert duplicate["logS"] == -3
    assert {group["logS"] for group in groups} == {-3, -90, 90}
    assert manifest["blockers"]


def test_split_key_failure_accounts_for_every_member(monkeypatch):
    def fail(_):
        raise ValueError("fixture failure")

    monkeypatch.setattr("molprop.data.keys", fail)
    payload = tsv([("CC", 1), ("CC", 2)])
    _, manifest = build(pin(payload, 2), payload)
    assert manifest["accounting"]["exclusions"] == {"grouping_key_failure": 2}
    assert manifest["accounting"]["merged"] == 0
    assert manifest["accounting"]["retained"] == 0


@pytest.mark.parametrize(("left", "right"), [
    ("C[C@H](O)F", "C[C@@H](O)F"), ("CC(=O)O", "CC(=O)[O-]"),
    ("CCO", "[13CH3]CO"), ("CC=O", "C=CO"),
])
def test_split_only_family(left, right):
    assert keys(left)[0] == keys(right)[0]


def test_scaffold_and_acyclic_namespaces():
    assert keys("Cc1ccccc1")[1] == keys("Oc1ccccc1")[1] == "cyclic:c1ccccc1"
    assert keys("CCC")[1] == keys("CCO")[1] == "acyclic:CCC"
    assert keys("CC(C)C")[1] != keys("CCCC")[1]


def test_transitive_components_and_overlap():
    molecules = [Molecule("a", "A", "p", "s", 1), Molecule("b", "B", "q", "s", 2),
                 Molecule("c", "C", "q", "t", 3), Molecule("d", "D", "r", "u", 4)]
    folds = assign(molecules)
    assert any({m.id for m, _ in fold} == {"a", "b", "c"} for fold in folds.values())
    assert all(n == 0 for pair in check_overlap(folds).values() for n in pair.values())
    a, b, c, d = molecules
    broken = {"train": [(a, "same"), (c, "other")],
              "validation": [(b, "same"), (replace(d, smiles="A", identity="q"), "d")],
              "test": []}
    assert check_overlap(broken)["train/validation"] == {
        "canonical_identity": 1, "split_identity": 1, "scaffold_topology": 1, "component": 1,
    }


def test_membership_ignores_row_order_and_labels():
    entries = [("CC", 0), ("CCC", 1), ("CCCC", 2), ("CC(C)C", 3), ("CCCCC", 4),
               ("C1CC1", 5), ("C1CCC1", 6), ("Cc1ccccc1", 7), ("Oc1ccccc1", 8),
               ("c1ccncc1", 9), ("OCC", 10)]
    baseline = None
    for variant in [entries, list(reversed(entries)), [(s, y * -100) for s, y in entries]]:
        payload = tsv(variant)
        _, manifest = build(pin(payload, len(entries)), payload)
        membership = {fold: data["membership_sha256"] for fold, data in manifest["folds"].items()}
        if baseline is None:
            baseline = membership
        assert membership == baseline
        assert all(n == 0 for pair in manifest["overlap"].values() for n in pair.values())


def test_provenance_comparison(tmp_path):
    source = tsv([("CCO", -1), ("CC", 2), ("C(", 3), ("CCN", 4), ("CCO", 5)])
    original = tmp_path / "original.csv"
    original.write_text("SMILES,Solubility\nOCC,-1\nCCC,2\nC(,3\nNCC,4.0000000000001\nC(,5\n",
                        encoding="utf-8")
    output = tmp_path / "comparison"
    report = provenance(pin(source, 5), source, original, output)
    assert report["target_aligned"] == 5
    assert report["identical_smiles_text"] == 1
    assert report["canonical_agreements"] == 2
    assert report["canonical_mismatches"] == 1
    assert report["parse_failures"] == {"tdc_only": 0, "original_only": 1, "both": 1}
    assert len((output / "discrepancies.jsonl").read_text().splitlines()) == 3


def test_provenance_dataverse_tsv_literal_quotes(tmp_path):
    source = tsv([("CCO", -1)])
    original = tmp_path / "original.tab"
    original.write_text('Name\tSMILES\tSolubility\n"A "name" here"\t"CCO"\t-1\n', encoding="utf-8")
    report = provenance(pin(source, 1), source, original, tmp_path / "comparison")
    assert report["identical_smiles_text"] == report["canonical_agreements"] == 1
    assert report["discrepant_rows"] == 0


def test_cli_detects_and_records_changed_outputs(tmp_path):
    entries = [("C" * i, i) for i in range(1, 11)]
    payload = tsv(entries)
    source = pin(payload, len(entries))
    config = tmp_path / "fixture.toml"
    config.write_text(
        f'[source]\nurl = "{source.url}"\nfile_id = 123\nsha256 = "{source.sha256}"\n'
        f'size = {source.size}\nrows = {source.rows}\ntimeout_seconds = 1\n'
        '[paths]\ncache = "raw.tsv"\noutput = "prepared"\n', encoding="utf-8",
    )
    local = tmp_path / "supplied.tsv"
    local.write_bytes(payload)
    args = ["--config", str(config)]
    assert main(["fetch", *args, "--local-file", str(local)]) == 0
    assert main(["prepare", *args]) == main(["audit", *args]) == 0
    output = tmp_path / "prepared"
    train = output / "train.tsv"
    train.write_bytes(b"tampered")
    assert main(["audit", *args]) == 1
    failure = json.loads((output / "audit_failure.json").read_bytes())
    assert failure["status"] == "blocked"
    assert failure["files"] == ["train.tsv"]
    assert main(["prepare", *args]) == main(["audit", *args]) == 0
    assert not (output / "audit_failure.json").exists()
