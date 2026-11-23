import numpy as np
from .k15_context_credit import OutcomeRows, evidence, mass


def trace(raw):
    rows=OutcomeRows(); p=np.full(256,1/256); h,f=evidence(p,{97:1}); out=[]
    for t in range(2,len(raw)):
        key=raw[t-2:t]; c,hit=rows.read(key); out.append((c,hit,mass(f,c,'writable',[-1,0,0,0,0,0,2])))
        rows.observe(key,p,h,raw[t]);
    return out


def test_shift_revisit_and_future():
    a=trace(b'aaaabaa'); b=trace(b'aaaaXYZ'); assert a[:3]==b[:3]
    assert a[0][:2]==(0,False); assert a[1][0]==(255/257)/3; assert a[2][0]==(1.9*(255/257))/3.9
    assert a[3][1] is False


def test_absent_hist_never_writes():
    r=OutcomeRows(); p=np.full(256,1/256); h,f=evidence(p,{}); r.observe(b'ab',p,h,42); assert not r.rows
    assert mass(f,0.,'global',[3])==0
