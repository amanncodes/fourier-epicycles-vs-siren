"""Save the preset results so they load instantly:  python -m web.precompute"""
import json

from web.server import HERE, PRESETS, Request, run

for name in PRESETS:
    path = HERE / "precomputed" / f"{name}.json"
    path.unlink(missing_ok=True)
    result = list(run(Request(preset=name)))[-1]["result"]
    path.write_text(json.dumps(result, separators=(",", ":")))
    print(f"{name}: error {result['snapshots'][-1]['error']:.4f}")
