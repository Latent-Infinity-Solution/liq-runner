import json


def frame_header(run_id: str, generation: int, size: int, sha256: str) -> bytes:
    return json.dumps(
        {"version": 1, "run_id": run_id, "generation": generation, "size": size, "sha256": sha256},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
