"""Benchmark full, masked, routed and HF inference. --recheck reproduces run B."""
import argparse
import ctypes as c
import gc
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent



def meter(uuid):
    """Read cumulative GPU board energy, falling back to sampled board power."""
    lib = c.CDLL("libnvidia-ml.so.1")
    handle = c.c_void_p()
    if lib.nvmlInit_v2():
        raise RuntimeError("NVML initialization failed")
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    if lib.nvmlDeviceGetHandleByUUID(uuid.encode(), c.byref(handle)):
        total = c.c_uint()
        if (lib.nvmlDeviceGetCount_v2(c.byref(total)) or total.value != 1
                or lib.nvmlDeviceGetHandleByIndex_v2(0,c.byref(handle))):
            raise RuntimeError("NVML GPU UUID mismatch")
    for name, field, dtype in [
        ("counter", "nvmlDeviceGetTotalEnergyConsumption", c.c_ulonglong),
        ("power", "nvmlDeviceGetPowerUsage", c.c_uint),
    ]:
        func = getattr(lib, field, None)
        if func is None:
            continue
        def read(fn=func, kind=dtype):
            value = kind()
            if fn(handle, c.byref(value)):
                return None
            return value.value / 1000
        if read() is not None:
            return name, read
    raise RuntimeError("Energy and power unavailable")


def joules(mode, samples):
    if any(v is None for t,v in samples):
        return None
    if mode == "counter":
        energy = samples[-1][1] - samples[0][1]
    elif mode == "power" and len(samples) >= 3:
        energy = sum((b-a)*(u+v)/2 for (a,u),(b,v) in zip(samples,samples[1:]))
    else:
        return None
    return energy if energy > 0 else None


def build(name, path):
    from routes import edge_order
    from fullname_backend import FullnameBackend
    from evaluate_new_names import load_masks, verify_tokenization, load_cases
    from export_pruned_gpt2 import PrunedGPT2, make_checkpoint
    from oasr_qkv_ab import enable_batched_qkv
    if name == "hf":
        from transformers import GPT2LMHeadModel
        model = GPT2LMHeadModel.from_pretrained(str(path),local_files_only=True).float().cuda().eval()
        return lambda x: model(x,use_cache=False,logits_to_keep=1).logits[:, -1]
    backend = FullnameBackend(path, "cuda:0", ROOT/"tokenizer")
    verify_tokenization(backend.tokenizer,load_cases()[1])
    if backend.edge_keys != tuple(edge_order()):
        raise ValueError("Edge order mismatch")
    entry, mask = load_masks(backend)["direct_25"]
    model = backend.model
    if name == "routed":
        ckpt = make_checkpoint(model,backend.edge_keys,mask,entry["id"])
        return enable_batched_qkv(PrunedGPT2(ckpt).eval())
    runtime = backend._pack_runtime_masks(mask if name == "masked" else None)
    def forward(x):
        h = model(x,runtime_masks=runtime,return_residual=True)
        return model.unembed(model.ln_final(h[:,-1])).float()
    return forward


def measure(fn, tokens, batch, mode, read):
    import torch
    from compare import two_steps
    batches = tokens.split(batch)
    for i in range(12):
        two_steps(fn, batches[i % len(batches)])
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    count = 0
    begin_energy = read()
    start = time.perf_counter()
    samples.append((start,begin_energy))
    while True:
        for _ in range(4):
            two_steps(fn,batches[count % len(batches)])
            count += 1
        torch.cuda.synchronize()
        stop = time.perf_counter()
        if stop-start >= 5 and count >= len(batches):
            break
        if mode == "power":
            samples.append((stop,read()))
    samples.append((stop,read()))
    peak = torch.cuda.max_memory_allocated()
    energy = joules(mode,samples)
    n = batch*count
    elapsed = stop-start
    # Time batch latency separately, away from power sampling.
    times = []
    for i in range(30):
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        two_steps(fn,batches[i%len(batches)])
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return dict(batch=batch, samples=n, seconds=elapsed, p50_ms=statistics.median(times),
                samples_per_s=n/elapsed, generated_tokens_per_s=2*n/elapsed,
                peak_allocated_MiB=peak/2**20, extra_allocated_MiB=(peak-base)/2**20,
                board_J_per_sample=None if energy is None else energy/n,
                board_W=None if energy is None else energy/elapsed)


def save(data, output):
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False), encoding="utf-8")
    temp.replace(output)


def main(path, recheck=False):
    output = ROOT / ("recheck_results.json" if recheck else "green_results.json")
    import torch
    from compare import two_steps
    from evaluate_new_names import load_cases
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    try:
        mode,read = meter(str(getattr(props,"uuid","")))
    except (AttributeError, RuntimeError, OSError) as exc:
        print("能耗不可用",exc)
        mode,read = "unavailable",lambda: None
    print("能耗来源",mode,flush=True)
    _,cases = load_cases()
    refs = json.loads((ROOT/"references.json").read_text())
    tokens = torch.tensor([x["prompt_ids"] for x in cases],device="cuda")
    report = dict(device=props.name,torch=str(torch.__version__),energy_source=mode,
                  precision="FP32",cache=False,results={})
    variants = ("full", "routed", "hf") if recheck else ("full", "masked", "routed", "hf")
    for name in variants:
        gc.collect()
        torch.cuda.empty_cache()
        fn = build(name,path)
        gc.collect()
        torch.cuda.empty_cache()
        ref = refs[{"masked":"direct_25","routed":"direct_25"}.get(name,"baseline")]
        results = []
        report["results"][name] = results
        with torch.no_grad():
            for batch in (1,8,32):
                preds = torch.cat([two_steps(fn,x) for x in tokens.split(batch)]).tolist()
                row = dict(correct=sum(p==r["target_ids"] for p,r in zip(preds,cases,strict=True)),
                           reference_matches=sum(p==q for p,q in zip(preds,ref,strict=True)))
                row["accuracy"] = row["correct"]/len(cases)
                if row["reference_matches"] != len(cases):
                    print("警告：预测未完全对齐，需复核",name,batch)
                row.update(measure(fn,tokens,batch,mode,read))
                print(name,row,flush=True)
                results.append(dict(row,predictions=preds))
                save(report, output)
        del fn
    import csv,zipfile
    table = output.with_suffix(".csv")
    with table.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["model",*row.keys()],extrasaction="ignore")
        writer.writeheader()
        for key,rows in report["results"].items():
            for record in rows:
                writer.writerow(dict(record,model=key))
    with zipfile.ZipFile(output.with_suffix(".zip"),"w",zipfile.ZIP_DEFLATED) as z:
        for p in (output,table):
            z.write(p,p.name)
    print(output.with_suffix(".zip"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--recheck", action="store_true", help="repeat full, routed and hf on the same two-token task")
    args = parser.parse_args()
    main(args.model.resolve(), args.recheck)
