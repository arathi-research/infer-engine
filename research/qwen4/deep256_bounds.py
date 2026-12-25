"""Byte/compute bounds for the pinned 40-layer native pack. Not performance claims."""
from pathlib import Path
import sys


def geometry(terminal, cfg):
    sys.path.insert(0,str(terminal/'tools'))
    try:
        from gguf_reader import GGUFFile
    finally:
        sys.path.pop(0)
    def path(name):
        return Path(cfg['args'][cfg['args'].index('--'+name)+1])
    gg = GGUFFile(path('native'))
    tensors = {t.name:t for t in gg.tensors}
    pack = path('pack')
    meta = gg.metadata
    layers = meta['qwen4exp.block_count']
    active = meta['qwen4exp.expert_used_count']
    n = meta['qwen4exp.expert_count']
    if (layers,active,n)!=(40,8,256):
        raise ValueError('geometry changed')
    experts = sum(t.expected_bytes() for t in tensors.values() if '_exps.' in t.name)
    size = 0
    for line in (pack/'index.txt').read_text().splitlines():
        if line.startswith('#'):
            continue
        row = line.split()
        if row[0] not in ('output.weight','token_embd.weight'):
            size += int(row[4]) or tensors[row[0]].expected_bytes()
    params = sum(t.elements*(active/n if '_exps.' in t.name else 1) for t in tensors.values()
                 if t.name not in ('output.weight','token_embd.weight'))
    ple, = GGUFFile(path('ple-gguf')).tensors
    rows = (meta['qwen4exp.ple.ngram_size']-1)*meta['qwen4exp.ple.heads_per_ngram']
    draft = path('mtp')
    return dict(dense=size,lm_head=tensors['output.weight'].expected_bytes(),active_experts=experts*active//n,
                embedding=tensors['token_embd.weight'].expected_bytes()//tensors['token_embd.weight'].shape[1],
                draft_dense=(draft/'dense.bin').stat().st_size,draft_experts=(draft/'experts.bin').stat().st_size*active//n,
                draft_vocab=(draft/'draft_vocab.bin').stat().st_size//4*2048*210//256,
                gdn_read_write=2*30*meta['qwen4exp.ssm.time_step_rank']*meta['qwen4exp.ssm.state_size']**2*4,
                ple_gather=rows*ple.expected_bytes()//ple.shape[1],active_params=params,kv_capacity=262144*816*10)


def bounds(g, probe, hit_fraction, *, measured_tps=None, step_tokens=None, step_ms=None):
    if not 0<=hit_fraction<=1:
        raise ValueError('routing evidence unavailable')
    gpu,host,pcie,bf = [probe[k]['median'] for k in ('d2d_read_write','host_read_write','h2d','bf16')]
    result = {}
    for ctx in (512,32768,128000,240000):
        kv = min(ctx,2051)*816*10
        index = (ctx//4+1)*128*4*10
        gpu_bytes = g['dense']+g['lm_head']+g['active_experts']*hit_fraction+g['gdn_read_write']+kv+index
        host_bytes = g['active_experts']*(1-hit_fraction)+g['ple_gather']+g['embedding']
        # CPU computes misses, returns activations; no PCIe full-blob charge with device hit planning.
        transfer = g['embedding']+2048*4+40*2*2048*4*min(1,8*(1-hit_fraction))
        ms = [gpu_bytes/gpu/1e6,host_bytes/host/1e6,transfer/pcie/1e6]
        sparse_flops = 10*(4*16*256*min(ctx,2051)+2*4*128*(ctx//4+1))
        throughput = bf*1e12*.5/(2*g['active_params']+sparse_flops)
        result[str(ctx)] = dict(gpu_host_link_ms=ms,serial_tps=1000/sum(ms),overlap_tps=1000/max(ms),
                           kv_read=kv,index_read=index,prefill_estimate_tps=throughput,compute_ttft_s=ctx/throughput,
                           draft_read_ms=(g['draft_dense']+g['draft_experts']+g['draft_vocab'])/gpu/1e6)
        if measured_tps and ctx in measured_tps:
            result[str(ctx)]['fraction_of_single_token_overlap'] = measured_tps[ctx]*max(ms)/1000
    if step_tokens and step_ms:
        result['verified_step_tps'] = step_tokens*1000/step_ms
    return result
