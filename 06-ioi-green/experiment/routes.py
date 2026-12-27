import json
from pathlib import Path
import numpy as np
from ioi_topology import ConnectedTopology
from evaluate_new_names import load_cases, sha256

ROOT = Path(__file__).parent

def edge_order():
    sources = [(-1, 0, 'emb')]
    for layer in range(12):
        for kind in ('attn_q', 'attn_k', 'attn_v'):
            for src in sources:
                for head in range(12):
                    yield (layer, head, kind), src
        sources.extend((layer, head, 'attn_o') for head in range(12))
        for src in sources:
            yield (layer, 0, 'mlp'), src
        sources.append((layer, 0, 'mlp'))
    for src in sources:
        yield (12, 0, 'output'), src

def compile_routes(keys, mask):
    routes = {}
    for (dst, src), active in zip(keys, mask, strict=True):
        if active:
            routes.setdefault(dst, []).append(src)
    used = {src for group in routes.values() for src in group}
    heads = [[h for h in range(12) if (l,h,'attn_o') in used] for l in range(12)]
    mlps = [(l,0,'mlp') in used for l in range(12)]
    return heads, mlps, routes, int(mask.sum())

def inspect_masks():
    keys = tuple(edge_order())
    topology = ConnectedTopology(keys, min_edges=1, max_edges=len(keys))
    _, cases = load_cases()
    print(len(keys), len(cases), set(len(r['prompt_ids']) for r in cases))
    for entry in json.loads((ROOT/'masks.json').read_text())['masks']:
        path = ROOT/entry['file']
        mask = np.load(path, allow_pickle=False)
        heads, mlps, routes, count = compile_routes(keys,mask)
        connected = topology.connected_count(np.flatnonzero(mask))
        print(entry['id'],count,connected,sum(map(len,heads)),sum(mlps),list(map(len,heads)))
        if sha256(path)!=entry['sha256'] or count!=connected or count!=entry['edge_count']:
            raise ValueError(entry['id'])

if __name__ == '__main__':
    inspect_masks()
