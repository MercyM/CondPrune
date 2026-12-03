"""Freeze the native SMACv2 test draws before fitting any selector."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def native(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sms", type=Path)
    p.add_argument("smac", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    import sys
    sys.path.insert(0, str(args.sms.resolve() / "src"))
    from terran import make_env
    spec = args.smac / "smacv2/examples/configs/sc2_gen_terran.yaml"
    cfg = yaml.safe_load(spec.read_text())["env_args"]
    scenarios = []
    for index in range(256):
        seed = 100000 + index
        env = make_env(**cfg, seed=seed)
        try:
            reset = {}
            for distribution in env.env_key_to_distribution_map.values():
                reset.update(distribution.generate())
            assert len(reset["team_gen"]["ally_team"]) == len(reset["team_gen"]["enemy_team"]) == 5
            for name in ("ally_start_positions", "enemy_start_positions"):
                assert np.shape(reset[name]["item"]) == (5, 2)
            scenarios.append(dict(index=index, sc2_seed=env.env.seed(), reset_config=reset))
        finally:
            env.close()
    record = dict(scenario="terran_5_vs_5", spec_sha256=hashlib.sha256(spec.read_bytes()).hexdigest(),
                  scenarios=scenarios)
    encoded = json.dumps(record, default=native, separators=(",",":")).encode("utf8")
    if args.output.exists() and args.output.read_bytes() != encoded:
        raise ValueError("An existing test manifest differs from the regenerated draws.")
    args.output.write_bytes(encoded)
    print(len(scenarios), hashlib.sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
