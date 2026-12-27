"""Single IOI case. Uses the GPU, no saved predictions or precomputed answers."""
import argparse
from pathlib import Path

from evaluate_new_names import read_json, SCENES

ROOT = Path(__file__).resolve().parent


def make_case(a, b, giver, place):
    meta = read_json(ROOT / "heldout_manifest.json")
    names = [a, b]
    parts = [person.split() for person in names]
    if any(len(x) != 2 or x[0] not in meta["first_names"] or x[1] not in meta["surnames"]
           for x in parts):
        raise ValueError("请使用 heldout_manifest.json 中的名和姓。")
    if any(x == y for x, y in zip(*parts)):
        raise ValueError("请给两人选择不同的名和不同的姓。")
    item = dict(SCENES)[place]
    names = [" ".join(p) for p in parts]
    prompt = f"When {names[0]} and {names[1]} went to the {place}, {names[giver]} gave a {item} to"
    return prompt, " " + names[1-giver]


def infer(model_dir, prompt, answer):
    import torch
    from compare import two_steps
    from evaluate_new_names import load_masks
    from fullname_backend import FullnameBackend
    from export_pruned_gpt2 import make_checkpoint, PrunedGPT2
    from oasr_qkv_ab import enable_batched_qkv
    from routes import edge_order

    torch.backends.cuda.matmul.allow_tf32 = False
    backend = FullnameBackend(model_dir, "cuda:0", ROOT / "tokenizer")
    tok = backend.tokenizer
    ids = tok.encode(prompt, add_special_tokens=False)
    target = tok.encode(answer, add_special_tokens=False)
    if len(ids) != 17 or len(target) != 2:
        raise ValueError("题目未满足 17 + 2 token 的约定。")
    if backend.edge_keys != tuple(edge_order()):
        raise ValueError("Edge order mismatch")
    entry, mask = load_masks(backend)["direct_25"]
    model = backend.model
    runtime = backend._pack_runtime_masks(mask)
    routed = enable_batched_qkv(PrunedGPT2(
        make_checkpoint(model, backend.edge_keys, mask, entry["id"])).eval())

    def forward(x, gates=None):
        h = model(x, runtime_masks=gates, return_residual=True)
        return model.unembed(model.ln_final(h[:, -1])).float()

    print("实时 GPU 推理  | ", torch.cuda.get_device_name(0))
    print(prompt, "_____")
    print("正确答案", answer, target)
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        outputs = {}
        for key, fn in [("完整模型", forward), ("直接掩码", lambda t: forward(t, runtime)), ("路由子图", routed)]:
            p = two_steps(fn, x)[0].tolist()
            outputs[key] = p
            print(key, " | ", " → ".join(repr(tok.decode([i])) for i in p), p,
                  "✓ 正确" if p == target else "× 错误")
    print("掩码与路由输出", "一致" if outputs["直接掩码"] == outputs["路由子图"] else "有差异，请复核")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--a", default="Brian Parker")
    parser.add_argument("--b", default="Laura Johnson")
    parser.add_argument("--giver", type=int, choices=(0, 1), default=0)
    parser.add_argument("--place", choices=sorted(dict(SCENES)), default="office")
    args = parser.parse_args()
    infer(args.model.resolve(), *make_case(args.a, args.b, args.giver, args.place))
