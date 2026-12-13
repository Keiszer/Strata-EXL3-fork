"""Score the pruned checkpoint using its BF16 text weights and the original BF16 PLE."""
import os
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate

original, pruned, dest = map(lambda arg: Path(arg).resolve(), sys.argv[1:])
index = "model.safetensors.index.json"
files = {}
for folder in [pruned, original]:
    for k, f in json.loads((folder / index).read_text())["weight_map"].items():
        if (folder == original) == ("ngram_embedding.shard_" in k):
            files[k] = str(folder / f)

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / index).write_text(json.dumps({"weight_map": files}))
    (root / "config.json").symlink_to(pruned / "config.json")
    suite = Path(__file__).resolve().parent
    dest.mkdir(parents=True, exist_ok=True)
    for p in (suite / "logits").iterdir():
        if p.suffix in {".ids", ".target"}:
            (dest / p.name).symlink_to(os.path.relpath(p, dest))
    sys.argv = [sys.argv[0], str(root), str(dest), str(dest / "pruned-to-target.csv")]
    evaluate.main()
