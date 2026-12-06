"""C4 SM90 sparse decode. Fold logical page mapping and valid-prefix semantics into KV reads."""
import triton
import triton.language as tl

@triton.jit
def _read_slots(cache, slot, valid, dims, PAGE: tl.constexpr, PAGE_STRIDE: tl.constexpr):
    safe = tl.maximum(slot, 0)
    page = (safe // PAGE).to(tl.int64) * PAGE_STRIDE
    pos = safe % PAGE
    base = page + pos * 576
    raw = tl.load(cache + base[:, None] + dims[None, :],
                  valid[:, None] & (dims[None, :] < 448), other=0)
    fp8 = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    exp = tl.load(cache + (page + PAGE * 576 + pos * 8)[:, None] + dims[None, :] // 64,
                  valid[:, None] & (dims[None, :] < 448), other=127)
    scale = (exp.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    rope = tl.load((cache + base[:, None] + 448).to(tl.pointer_type(tl.bfloat16)) +
                   (dims[None, :] - 448), valid[:, None] & (dims[None, :] >= 448), other=0)
    kv = tl.where(dims[None, :] < 448, fp8 * scale, rope.to(tl.float32)).to(tl.bfloat16)
    return kv, valid



@triton.jit
def _c4(q,k,ids,lens,ek,local,req,table,valid_token,partial,stats,
        SQ:tl.constexpr,ROW:tl.constexpr,PAGE:tl.constexpr,PS:tl.constexpr,
        LROW:tl.constexpr,TROW:tl.constexpr,EPS:tl.constexpr, SCALE:tl.constexpr,
        N:tl.constexpr):
    b,hgroup,part=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    h=hgroup*16+tl.arange(0,16)
    d=tl.arange(0,512)
    idx=tl.arange(0,N)
    if part<128//N:
        t=part*N+idx
        slot=tl.load(ids+b*ROW+t)
        active=(t<tl.load(lens+b)) & (slot>=0)
    else:
        # Native mapper counts all nonnegative local IDs, then FlashMLA
        # consumes only the first count entries; interior sentinels stay masked.
        all_ids=tl.load(local+b*LROW+tl.arange(0,512))
        count=tl.sum((all_ids>=0).to(tl.int32),0)
        t=(part-128//N)*N+idx
        val=tl.load(local+b*LROW+t)
        active=(t<count) & (val>=0) & tl.load(valid_token+b)
        page=tl.load(table+tl.load(req+b)*TROW+val//64,active,other=0)
        slot=page*64+val%64
    row=(b*(640//N)+part)*32+h
    if tl.sum(active.to(tl.int32),0)>0:
        if part<128//N:
            kv,_=_read_slots(k,slot,active,d,PAGE,PS)
        else:
            kv,_=_read_slots(ek,slot,active,d,64,EPS)
        qv=tl.load(q+b*SQ+h[:,None]*512+d[None,:])
        logits=tl.dot(qv,tl.trans(kv))*(SCALE*1.4426950408889634)
        logits=tl.where(active[None,:],logits,-float('inf'))
        mx=tl.max(logits,1)
        w=tl.exp2(logits-mx[:,None])
        den=tl.sum(w,1)
        numer=tl.dot(w.to(tl.bfloat16),kv)
        tl.store(partial+row[:,None]*512+d[None,:],numer)
        tl.store(stats+row*2,mx)
        tl.store(stats+row*2+1,den)
    else:
        # Merge masks these rows before it reads the partial numerators.
        tl.store(stats+row*2, -float('inf'))
        tl.store(stats+row*2+1, 0.)


@triton.jit
def _merge_active(partial, stats, sink, out, SPLITS: tl.constexpr,
           POW2: tl.constexpr, SO: tl.constexpr):
    b, h, segment = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    re = tl.arange(0, POW2)
    d = segment * 128 + tl.arange(0, 128)
    row = (b * SPLITS + re) * 32 + h
    maxima = tl.load(stats + row * 2, re < SPLITS, other=-float('inf'))
    den = tl.load(stats + row * 2 + 1, re < SPLITS, other=0.)
    sk = tl.load(sink + h) * 1.4426950408889634
    mx = tl.maximum(tl.max(maxima, 0), sk)
    # For all-masked inputs the attention contribution is exactly zero.
    safe_mx = tl.where(mx == -float('inf'), 0., mx)
    fac = tl.exp2(maxima - safe_mx)
    m = tl.load(partial + row[:, None] * 512 + d[None, :], (re[:, None] < SPLITS) & (den[:,None] > 0), other=0.)
    total = tl.sum(den * fac, 0) + tl.where(sk == float('inf'), 0., tl.exp2(sk - safe_mx))
    val = tl.sum(m * fac[:, None], 0) / tl.where(total > 0., total, 1.)
    tl.store(out + b * SO + h * 512 + d, tl.where(sk == float('inf'), 0., val))


