"""Derive four tensor-only artifacts from exact known historical checkpoints, without overwriting originals."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]


def export(source_directory, output):
    import torch
    sys.path.insert(0, str(ROOT))
    import run_agent
    from sts2_env.gym_env.inference_checkpoint import archive_digest, make_card_payload, make_combat_payload

    if output.exists():
        raise ValueError("Use a new export directory; existing artifacts/evidence are never overwritten")
    config = run_agent.read("models.json")
    torch.set_num_threads(1)
    # Verify all originals before loading or creating any derivative output.
    for role, root in [("combat", None), *(("card", r) for r in ("1", "2", "3"))]:
        run_agent.choose_artifact(config, role, root, source_directory, "historical")
    output.mkdir(parents=True)
    result = {"schema_version": 1, "combat": None, "card": {}}
    combat = run_agent.load_combat(config, source_directory, "historical")
    cases = [("combat", None, make_combat_payload(combat, config))]
    for role, root in [("card", r) for r in ("1", "2", "3")]:
        model = run_agent.load_card(root, config, source_directory, "historical")
        cases.append((role, root, make_card_payload(model, config, root)))
    for role, root, payload in cases:
        name = "combat_v1.zip" if root is None else "card_root_" + root + ".pt"
        path = output / name
        with path.open("xb") as stream:
            torch.save(payload, stream)
        record = dict(path="checkpoints/" + name, format=payload["format"], sha256=archive_digest(path),
                      bytes=path.stat().st_size, tensor_sha256=payload["policy_sha256"],
                      parent_archive_sha256=payload["provenance"]["parent_archive_sha256"])
        if root is None:
            result["combat"] = record
        else:
            result["card"][root] = record
    (output / "INFERENCE_IDENTITIES.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    records = [result["combat"], *result["card"].values()]
    (output / "SHA256SUMS.txt").write_text("".join(r["sha256"] + "  " + Path(r["path"]).name + "\n" for r in records),
                                         encoding="ascii", newline="\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.source_directory.resolve(), args.output.resolve()), indent=2))
