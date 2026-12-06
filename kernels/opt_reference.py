"""CPU-only FP64 oracle for real sparse DSV4 native decoder fixtures."""
import argparse
import json
from pathlib import Path

import torch


def gather(fixture, row, cache_name, ids_name, lengths_name):
    data = fixture[cache_name+"_raw"]
    if data is None:
        return torch.empty((0, 512), dtype=torch.float64)
    bs = fixture[cache_name+"_shape"][1]
    n = int(fixture[lengths_name].reshape(-1)[row])
    ids = fixture[ids_name].reshape(fixture["batch"], -1)[row, :n]
    original = fixture[ids_name+"_original"].reshape(fixture["batch"], -1)[row, :n]
    valid = ids >= 0
    assert torch.equal(valid, original >= 0)
    page, slot = ids[valid].long() // bs, ids[valid].long() % bs
    assert torch.equal(fixture[cache_name+"_pages"][page] * bs + slot, original[valid].long())
    raw = data[page[:,None],slot[:,None]*576+torch.arange(576)[None,:]]
    fp8 = raw[:,:448].contiguous().view(torch.float8_e4m3fn).float().double()
    rope = raw[:,448:576].contiguous().view(torch.bfloat16).double()
    scale = data[page[:,None],bs*576+slot[:,None]*8+torch.arange(7)[None,:]]
    fp8 = fp8.reshape(len(page),7,64) * torch.exp2(scale.double()-127)[:,:,None]
    return torch.cat((fp8.reshape(len(page),448),rope),dim=-1)


def reference(fixture):
    """Return [B,1,local_heads,512]. Include real SWA and compressed keys once each."""
    heads = fixture["local_heads"]
    queries = fixture["q"][:,0,:heads,:].double()
    sinks = fixture["attn_sink"][:heads].double().view(-1,1)
    values = []
    for row,q in enumerate(queries):
        swa = gather(fixture,row,"k_cache","indices","topk_length")
        extra = gather(fixture,row,"extra_k_cache","extra_indices_in_kvcache","extra_topk_length")
        kv = torch.cat((swa,extra),0)
        logits = (q @ kv.T) * fixture["softmax_scale"]
        # Attention sink contributes to softmax normalization with a zero value.
        weights = torch.cat((logits,sinks),dim=-1).softmax(dim=-1)[:,:len(kv)]
        values.append(weights @ kv)
    return torch.stack(values)[:,None]


def errors(observed, expected):
    x, y = observed.double(), expected.double()
    assert x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    delta = (x-y).reshape(-1)
    diff = delta.abs()
    return {"elements":diff.numel(), "max_abs":diff.max().item(), "p99_abs":torch.quantile(diff,.99).item(),
        "rms":delta.square().mean().sqrt().item(),
        "relative_l2":(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(y).clamp_min(1e-30)).item(),
        "reference_absmax":y.abs().max().item()}


def verify_mapping(fixture):
    m = fixture["mapper"]
    if m is None:
        return None
    local = m["local"].long()
    reqs = m["token_to_req_indices"].reshape(-1)[:len(local)].long()
    valid = m["is_valid"].reshape(-1)[:len(local)]
    idx_valid = local >= 0
    safe = local.clamp_min(0)
    target = m["block_table"][reqs[:,None],safe//m["block_size"]].long()*m["block_size"]+safe%m["block_size"]
    target = torch.where(idx_valid,target,-1)
    counts = idx_valid.sum(1)*valid
    return {"valid_rows_match":bool(torch.equal(target[valid],m["global_indices"].long()[valid])),
        "lengths_match":bool(torch.equal(counts,m["topk_lens"].long())), "rows":len(local)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    report = []
    for file in sorted(args.trace.glob("fixture-*.pt")):
        fixture = torch.load(file,map_location="cpu",weights_only=True)
        native = fixture["out"][:,:,:fixture["local_heads"]]
        result=errors(native,reference(fixture))
        report.append(dict(file=file.name, tag=fixture["tag"], ratio=fixture["ratio"], batch=fixture["batch"],
            layer=fixture["layer"], heads=fixture["local_heads"], padded=fixture["padded_heads"],
            swa_lens=fixture["topk_length"].tolist(),
            compressed_lens=None if fixture["extra_topk_length"] is None else fixture["extra_topk_length"].tolist(),
            mapping=verify_mapping(fixture), native_vs_fp64=result))
    if not report:
        raise ValueError("no completed fixtures")
    temp=args.output.with_suffix(".part")
    temp.write_text(json.dumps(report,indent=2,allow_nan=False))
    temp.replace(args.output)
    print("fixtures",len(report),"max native relative L2",max(r["native_vs_fp64"]["relative_l2"] for r in report))

if __name__=="__main__":
    main()
