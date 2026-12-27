# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
"""GF(256) alternating-rank probe with Python's packed integer row XORs.

The field is AES GF(2^8), matching parity_recover. This is search acceleration,
not the final certificate; inherited exact matching and proofs remain required.
"""
import random
from functools import lru_cache

def mul(a,b):
    out=0
    while b:
        if b&1:out^=a
        a<<=1
        if a&256:a^=0x11b
        b>>=1
    return out

INV=[0]+[next(b for b in range(1,256) if mul(a,b)==1) for a in range(1,256)]
MUL=[[mul(a,b) for b in range(256)] for a in range(256)]

@lru_cache(maxsize=8192)
def expand(x):
    out=0
    while x:
        b=x&-x;x^=b
        out|=1 << (8*(b.bit_length()-1))
    return out

def alternating_packed(pairs,rng,dimension=525):
    rows=[0]*dimension
    for a,b,*_ in pairs:
        v=rng.randrange(1,256)
        vb=expand(b)*v;va=expand(a)*v
        while a:
            z=a&-a;a^=z;rows[z.bit_length()-1]^=vb
        while b:
            z=b&-b;b^=z;rows[z.bit_length()-1]^=va
    return rows

def packed_rank(rows,dimension=525):
    rows=list(rows)
    hi=int.from_bytes(b'\x80'*dimension,'little')
    r=0
    for c in range(dimension):
        shift=8*c; mask=255<<shift
        pi=next((i for i in range(r,len(rows)) if rows[i]&mask),None)
        if pi is None:continue
        rows[r],rows[pi]=rows[pi],rows[r]
        p=rows[r]; inv=INV[(p>>shift)&255]
        powers=[p]
        for k in range(7):
            a=powers[-1];h=a&hi
            powers.append(((a^h)<<1)^((h>>7)*0x1b))
        products={0:0}
        for i in range(r+1,len(rows)):
            f=MUL[inv][(rows[i]>>shift)&255]
            if not f:continue
            q=products.get(f)
            if q is None:
                q=0;ff=f
                while ff:
                    b=ff&-ff;ff^=b;q^=powers[b.bit_length()-1]
                products[f]=q
            rows[i]^=q
        r+=1
        if r==len(rows):break
    return r

def rank_pairs(pairs,rng,dimension=525):
    return packed_rank(alternating_packed(pairs,rng,dimension),dimension)
