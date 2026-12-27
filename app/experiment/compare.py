import argparse
import json
import statistics
from pathlib import Path
import torch
from fullname_backend import FullnameBackend
from evaluate_new_names import load_cases, load_masks, verify_tokenization
from routes import edge_order, ROOT
from export_pruned_gpt2 import make_checkpoint, PrunedGPT2
from oasr_qkv_ab import enable_batched_qkv

def two_steps(fn, tokens):
    first = fn(tokens)
    prefix = first.argmax(-1, keepdim=True)
    second = fn(torch.cat([tokens, prefix], dim=1))
    return torch.cat([prefix, second.argmax(-1, keepdim=True)], dim=1)

def measure(functions, tokens):
    timings = {name: [] for name in functions}
    for i in range(35):
        names = list(functions)
        for name in names[i % 3:] + names[:i % 3]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            two_steps(functions[name], tokens)
            end.record()
            end.synchronize()
            if i >= 5:
                timings[name].append(start.elapsed_time(end))
    return {k: statistics.median(v) for k,v in timings.items()}

@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--variant', default='direct_25')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    backend = FullnameBackend(args.model,'cuda:0',ROOT/'tokenizer')
    if tuple(edge_order()) != backend.edge_keys:
        raise ValueError('实际边序与离线映射不同，停止导出')
    _, cases = load_cases()
    verify_tokenization(backend.tokenizer,cases)
    entry, mask = load_masks(backend)[args.variant]
    model = backend.model
    runtime = backend._pack_runtime_masks(mask)
    checkpoint = make_checkpoint(model,backend.edge_keys,mask,args.variant)
    compact = enable_batched_qkv(PrunedGPT2(checkpoint).eval())
    def logits(x, gates=None):
        residual = model(x,runtime_masks=gates,return_residual=True)
        return model.unembed(model.ln_final(residual[:, -1])).float()
    functions = dict(full=logits,masked=lambda x: logits(x,runtime),routed=compact)
    n = 8 if args.smoke else len(cases)
    tokens = torch.tensor([r['prompt_ids'] for r in cases[:n]],device='cuda')
    gold = [r['target_ids'] for r in cases[:n]]
    refs = json.loads((ROOT/'references.json').read_text())
    predictions = {k:[] for k in functions}
    errors = [0.,0.]
    for x in tokens.split(8):
        for k,fn in functions.items():
            predictions[k].extend(two_steps(fn,x).tolist())
        for step in range(2):
            ref = logits(x,runtime)
            out = compact(x)
            if not torch.isfinite(ref).all() or not torch.isfinite(out).all():
                raise ValueError('非有限 logits')
            errors[step] = max(errors[step], (ref-out).abs().max().item())
            x = torch.cat([x,ref.argmax(-1,keepdim=True)],dim=1)
    def matches(a,b):
        return sum(x==y for x,y in zip(a,b[:n],strict=True))
    report = dict(n=n,device=torch.cuda.get_device_name(),torch=str(torch.__version__),mask=entry,
                  correct={k:matches(v,gold) for k,v in predictions.items()},
                  aligned=matches(predictions['masked'],predictions['routed']),
                  full_reference=matches(predictions['full'],refs['baseline']),
                  mask_reference=matches(predictions['masked'],refs[args.variant]),
                  max_abs_logits=errors)
    print(report,flush=True)
    if report['aligned']==n and not args.smoke:
        report['two_token_p50_ms']={b:measure(functions,tokens[:b]) for b in [1,8,32]}
        print(report['two_token_p50_ms'])
    path=ROOT/f"comparison_{args.variant}_{n}.json"
    path.write_text(json.dumps(dict(report,predictions=predictions),indent=2))
    print(path)
    if report['aligned']!=n:
        raise RuntimeError('输出不一致，已保存逐题记录，暂停计时')

if __name__=='__main__':
    main()
