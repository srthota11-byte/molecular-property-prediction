"""Exercise repeated maximum-row requests using demonstration structures only."""

import argparse
import json
import math
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    models = ["mpnn", "xgb_morgan_descriptors", "ridge_descriptors", "train_median"]
    sample = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "CC(=O)O", "c1ccccc1", "CC(C)O"]
    data = ("id,smiles\n" + "".join(f"demo-{i},{sample[i % len(sample)]}\n" for i in range(500))).encode()
    url = args.url + "/api/batch?" + urlencode([("model", model) for model in models])
    observations = []
    for _ in range(3):
        start = time.perf_counter()
        with urlopen(Request(url, data, {"Content-Type": "text/csv"}), timeout=120) as response:
            result = json.load(response)
        assert result["models"] == models and len(result["rows"]) == 500
        for index, row in enumerate(result["rows"]):
            assert row["row"] == index + 1 and row["id"] == f"demo-{index}" and row["error"] is None
            assert set(row["predictions"]) == set(models)
            assert all(math.isfinite(value) for value in row["predictions"].values())
        observations.append(time.perf_counter() - start)
    print(json.dumps({"requests": 3, "rows_per_request": 500, "models": models,
                      "request_wall_seconds": observations}, indent=2))


if __name__ == "__main__":
    main()
