"""Export the trained model to ONNX with a KV cache, for on-device inference (Android app in android/).

    python export_onnx.py     # writes android/app/src/main/assets/model.onnx (int8), vocab.txt, merges.txt

The ONNX graph takes new token ids plus the cached keys/values of all previous tokens and returns
the logits of the last new token and the updated cache, so each generated token costs one pass over
one token instead of re-running the whole context.

  inputs:  input_ids [1, T] int64, past_k / past_v [layers, heads, P, head_dim] float32 (P may be 0)
  outputs: logits [vocab] float32, present_k / present_v [layers, heads, P+T, head_dim]
Positions are P..P+T-1, so P+T must stay <= max_seq_len (the app restarts the cache when full).
"""
import argparse
import math
import shutil
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from llm import BASE, SimpleDecoderLM, load_tokenizer, max_seq_len, d_model, n_heads, num_layers

OUT = BASE / 'android' / 'app' / 'src' / 'main' / 'assets'
head_dim = d_model // n_heads


class KVCacheLM(nn.Module):
    """Same weights as SimpleDecoderLM, forward rewritten step by step with a KV cache."""

    def __init__(self, model: SimpleDecoderLM):
        super().__init__()
        self.m = model

    def forward(self, input_ids, past_k, past_v):
        m = self.m
        t = input_ids.shape[1]
        p = past_k.shape[2]
        pos = torch.arange(t, device=input_ids.device) + p
        x = m.token_emb(input_ids[0]) + m.pos_emb(pos)                      # [T, D]
        key_pos = torch.arange(p + t, device=input_ids.device)
        mask = key_pos[None, :] > pos[:, None]                               # [T, P+T]
        new_k, new_v = [], []
        for i, layer in enumerate(m.decoder.layers):
            att = layer.self_attn
            h = layer.norm1(x)
            q, k, v = F.linear(h, att.in_proj_weight, att.in_proj_bias).split(d_model, dim=-1)
            q = q.reshape(t, n_heads, head_dim).transpose(0, 1)              # [H, T, Dh]
            k = torch.cat([past_k[i], k.reshape(t, n_heads, head_dim).transpose(0, 1)], dim=1)
            v = torch.cat([past_v[i], v.reshape(t, n_heads, head_dim).transpose(0, 1)], dim=1)
            new_k.append(k)
            new_v.append(v)
            scores = (q @ k.transpose(1, 2)) * (1.0 / math.sqrt(head_dim))   # [H, T, P+T]
            scores = scores.masked_fill(mask, float('-inf'))
            a = (scores.softmax(-1) @ v).transpose(0, 1).reshape(t, d_model)
            x = x + att.out_proj(a)
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        x = m.decoder.norm(x[-1])
        logits = x @ m.token_emb.weight.t()
        return logits, torch.stack(new_k), torch.stack(new_v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fp32', action='store_true', help='ship the float32 model instead of int8')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    model = SimpleDecoderLM(tok.get_vocab_size())
    model.load_state_dict(torch.load(BASE / 'model_weights.pt', map_location='cpu', weights_only=True))
    model.eval()
    kv = KVCacheLM(model).eval()

    # Check the cached forward against the original model before exporting.
    ids = torch.tensor([[2] + tok.encode('Гарри увидел Гермиону и').ids])
    with torch.inference_mode():
        ref = model(ids)[0]
        empty = torch.zeros(num_layers, n_heads, 0, head_dim)
        logits, pk, pv = kv(ids[:, :-1], empty, empty)
        assert torch.allclose(logits, ref[-2], atol=1e-3), (logits - ref[-2]).abs().max()
        logits, _, _ = kv(ids[:, -1:], pk, pv)
        assert torch.allclose(logits, ref[-1], atol=1e-3), (logits - ref[-1]).abs().max()
    print('KV-cache forward matches the original model')

    fp32 = OUT / 'model_fp32.onnx'
    past = torch.zeros(num_layers, n_heads, 3, head_dim)
    torch.onnx.export(
        kv, (ids[:, :4], past, past), str(fp32),
        input_names=['input_ids', 'past_k', 'past_v'],
        output_names=['logits', 'present_k', 'present_v'],
        dynamic_axes={'input_ids': {1: 'new'}, 'past_k': {2: 'past'}, 'past_v': {2: 'past'},
                      'present_k': {2: 'total'}, 'present_v': {2: 'total'}},
        opset_version=17, dynamo=False)
    # Weights are tied: the exporter stores token_emb twice (Gather + transposed MatMul); fine.

    target = OUT / 'model.onnx'
    if a.fp32:
        shutil.move(fp32, target)
    else:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(str(fp32), str(target), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul'])
        fp32.unlink()
    write_tokenizer(tok)
    print(f'{target}  {target.stat().st_size / 2**20:.1f} MiB')
    verify(target, model, tok)


def write_tokenizer(tok):
    """vocab.txt: one token per line, line number = id. merges.txt: 'a b' per line, by rank.
    Byte-level tokens never contain real whitespace, so plain lines are safe."""
    import json
    spec = json.loads(tok.to_str())
    vocab = spec['model']['vocab']
    for t in spec['added_tokens']:
        vocab[t['content']] = t['id']
    by_id = sorted(vocab.items(), key=lambda kv: kv[1])
    assert [i for _, i in by_id] == list(range(len(by_id)))
    (OUT / 'vocab.txt').write_text('\n'.join(t for t, _ in by_id) + '\n', encoding='utf-8')
    merges = [m if isinstance(m, str) else ' '.join(m) for m in spec['model']['merges']]
    (OUT / 'merges.txt').write_text('\n'.join(merges) + '\n', encoding='utf-8')


def verify(path, model, tok):
    """Greedy-decode the same prompt with PyTorch and ONNX Runtime and compare."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    prompt = [2] + tok.encode('Гарри увидел Гермиону и').ids
    pk = pv = np.zeros((num_layers, n_heads, 0, head_dim), np.float32)
    ids, feed, onnx_out = list(prompt), prompt, []
    for _ in range(40):
        logits, pk, pv = sess.run(None, {'input_ids': np.array([feed], np.int64), 'past_k': pk, 'past_v': pv})
        nxt = int(logits.argmax())
        onnx_out.append(nxt)
        ids.append(nxt)
        feed = [nxt]
    ids = list(prompt)
    with torch.inference_mode():
        for _ in range(40):
            ids.append(int(model(torch.tensor([ids]), last_only=True)[0, -1].argmax()))
    torch_out = ids[len(prompt):]
    same = sum(a == b for a, b in zip(onnx_out, torch_out))
    print('torch:', tok.decode(torch_out))
    print('onnx :', tok.decode(onnx_out))
    print(f'greedy tokens identical: {same}/40')


if __name__ == '__main__':
    main()
