"""CPU BF16 vs Strata --dump-logits. One batch shares a layer's memory-mapped weights."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextConfig, Qwen4ExpTextModel, Qwen4ExpTextRotaryEmbedding,
)


class PLE(torch.nn.Module):
    """Look up only the requested rows of the 128 original BF16 shards."""

    def __init__(self, load):
        super().__init__()
        self.weight = torch.empty(0)
        self.shards = [load(f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight")
                       for i in range(128)]
        assert all(tuple(t.shape) == (2500012, 160) and t.dtype == torch.bfloat16 for t in self.shards)

    def forward(self, ids):
        result = torch.empty(ids.numel(), 160, dtype=torch.bfloat16)
        offsets = ids.flatten()
        assert offsets.min() >= 0 and offsets.max() < 320001536
        for i, part in enumerate(self.shards):
            idx = (offsets // part.size(0) == i).nonzero().flatten()
            result[idx] = part[offsets[idx] % part.size(0)]
        return result.view(*ids.shape, 160)


def load_model(folder):
    config = json.loads((folder / 'config.json').read_text())['text_config']
    cfg = Qwen4ExpTextConfig(**config)
    assert cfg.num_experts in (256, 512) and cfg.num_hidden_layers == 48 and cfg.vocab_size == 248320
    cfg._attn_implementation = 'eager'
    cfg._experts_implementation = 'eager'
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Qwen4ExpTextModel(cfg)
    files = json.loads((folder / 'model.safetensors.index.json').read_text())['weight_map']

    def load(k):
        with safe_open(folder / files[k], framework='pt', device='cpu') as f:
            return f.get_tensor(k)

    missing = "layers.1.ple.ple_embedding.ngram_embedding.weight"
    weights = {k: load("model.language_model." + k) for k in model.state_dict() if k != missing}
    info = model.load_state_dict(weights, strict=False, assign=True)
    assert info.missing_keys == [missing] and not info.unexpected_keys
    model.layers[1].ple.ple_embedding.ngram_embedding = PLE(load)
    model.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=cfg)
    assert not any(t.is_meta for t in [*model.parameters(), *model.buffers()])
    return model.eval(), load("lm_head.weight")


def evaluate(name, ids, h, head, folder, writer):
    dump = folder / (name + '.target')
    vocab, rows = np.fromfile(dump, '<i4', count=2)
    assert vocab == head.size(0) == 248320 and rows == len(ids)
    assert dump.stat().st_size == 8 + 4 * rows * vocab
    target = np.memmap(dump, mode='c', offset=8, dtype='<f4', shape=(rows, vocab))
    output = folder / (name + '.bf16')
    tmp = output.with_suffix('.bf16.partial')
    np.asarray([vocab, rows], dtype='<i4').tofile(tmp)
    saved = np.memmap(tmp, mode='r+', offset=8, dtype='<f4', shape=(rows, vocab))
    for start in range(0, rows, 16):
        ref = torch.nn.functional.linear(h[start:start+16], head)
        saved[start:start+16] = ref.float().numpy()
        p = ref.double().log_softmax(-1)
        q = torch.from_numpy(target[start:start+16]).double().log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        tv = (p.exp() - q.exp()).abs().sum(-1) / 2
        assert torch.isfinite(kl).all() and kl.min() >= -1e-10
        for j, (k, t, a, b) in enumerate(zip(kl, tv, p.argmax(-1), q.argmax(-1))):
            writer.writerow([name, start+j+1, ids[start+j], a.item(), b.item(), k.item(), t.item()])

    saved.flush()
    del saved
    tmp.replace(output)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('dumps', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    samples = {f.stem: list(map(int, f.read_text().strip().split(','))) for f in sorted(args.dumps.glob('*.ids'))}
    assert len(set(map(len, samples.values()))) == 1
    model, head = load_model(args.checkpoint)
    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(lambda *a, i=i: print('layer', i, flush=True))
    states = model(input_ids=torch.tensor(list(samples.values())), use_cache=False).last_hidden_state
    with args.output.open('w') as fp:
        writer = csv.writer(fp, lineterminator='\n')
        writer.writerow(['sample', 'prefix_length', 'input_id', 'bf16_top_id', 'deployed_top_id', 'kl_nats', 'tv'])
        for i, (name, ids) in enumerate(samples.items()):
            evaluate(name, ids, states[i], head, args.dumps, writer)
            print(name, flush=True)


if __name__ == '__main__':
    main()
