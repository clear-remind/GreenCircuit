"""Load the shared inputs for the GPT-2 small IOI cost benchmark."""

import json
from pathlib import Path
import sys


def resolve_project_paths(package_dir, oasr_root=None, dataset_dir=None):
    package_dir = Path(package_dir).resolve()
    if not (package_dir / "assets" / "ioi_v3_masks.json").is_file():
        raise FileNotFoundError(f"请在 Notebook 第一格把 PACKAGE_DIR 指向 01-ioi-cost 目录：{package_dir}")

    if oasr_root is None:
        candidates = [
            package_dir / "OASR",
            package_dir.parent / "OASR",
            package_dir.parent.parent / "OASR",
        ]
    else:
        root = Path(oasr_root).expanduser()
        candidates = [package_dir / root]
    root = next(
        (path.resolve() for path in candidates if (path / "circuit_discovery" / "run.py").is_file()),
        None,
    )
    if root is None:
        raise FileNotFoundError("请在 Notebook 第一格填写包含 circuit_discovery 的 OASR 源码目录。")

    if dataset_dir is None:
        datasets_dir = root / "circuit_discovery" / "datasets"
        candidates = [
            datasets_dir / "ioi_dataset",
            datasets_dir / "datasets" / "ioi_dataset",
        ]
    else:
        candidates = [package_dir / Path(dataset_dir).expanduser()]
    dataset_path = next(
        (path.resolve() for path in candidates if (path / "dataset_info.json").is_file()),
        None,
    )
    if dataset_path is None:
        raise FileNotFoundError("请解压 OASR 的 datasets.zip，或填写指向 ioi_dataset 的 IOI_DATASET_DIR。")
    sys.path.insert(0, str(root))
    return root, dataset_path


def load_base_model(device, local_weights=None):
    import torch

    if local_weights is None:
        from circuit_discovery.run import load_model

        return load_model("gpt2-small", device=str(device)).eval()

    from circuit_discovery.models.modeling_gpt import CircuitGPT
    from transformer_lens import HookedTransformerConfig

    local_weights = Path(local_weights)
    if not local_weights.is_file():
        raise FileNotFoundError(local_weights)
    cfg = HookedTransformerConfig(
        n_layers=12, n_heads=12, d_model=768, d_head=64, d_mlp=3072,
        d_vocab=50257, n_ctx=1024, act_fn="gelu_new", normalization_type="LNPre",
        eps=1e-5, device="cpu", dtype=torch.float32, init_weights=False,
    )
    model = CircuitGPT(cfg, device="cpu")
    state = torch.load(local_weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_ioi_test(dataset_path):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader

    dataset = load_from_disk(str(dataset_path), keep_in_memory=True)
    split = dataset.train_test_split(
        train_size=5000, test_size=1000, seed=42, keep_in_memory=True,
    )
    test = split["test"].with_format("torch", output_all_columns=True)
    return DataLoader(test, batch_size=32, shuffle=False)


def load_v3_circuits(model, mask_path):
    import torch

    def gate(value):
        if value is None:
            return None
        if type(value) is not bool:
            raise ValueError(f"Unexpected gate value {value!r}")
        return torch.tensor(value, dtype=torch.bool)

    with Path(mask_path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload["format"] != 1:
        raise ValueError("Unsupported IOI mask format.")

    circuits = {}
    for label, spec in payload["circuits"].items():
        circuit = model.full_circuit.clone()
        node_overrides = {tuple(node): value for node, value in spec["node_overrides"]}
        edge_overrides = {
            (tuple(dst), tuple(src)): value for dst, src, value in spec["edge_overrides"]
        }
        if node_overrides.keys() - circuit.nodes.keys() or edge_overrides.keys() - circuit.all_edge_keys():
            raise ValueError(f"{label} 掩码与当前 OASR 图的节点或边不匹配。")
        if len(circuit.nodes) != payload["full_nodes"] or len(circuit.all_edge_keys()) != payload["full_edges"]:
            raise ValueError(f"{label} 掩码与当前 OASR 图的规模不匹配。")
        for key, node in circuit.nodes.items():
            node.node_mask = gate(node_overrides.get(key, spec["node_default"]))
        for edge in circuit.all_edges():
            edge.edge_mask = gate(edge_overrides.get(edge.key, spec["edge_default"]))
        circuit.validate()
        if (circuit.num_kept_edges(), circuit.num_kept_nodes()) != tuple(spec["kept_edges_nodes"]):
            raise ValueError(f"{label} 的保留边数或节点数不符。")
        circuits[label] = circuit
    return circuits
