from collections import Counter
import torch
from .k15_phrase_query_run import fixture, opened, scan_sources, second_law


def test_native_query_pair():
    for r in (False,True):
        records=[]
        for cue in (250,251):
            raw=fixture(cue,r); assert len(raw)==128
            with opened(Counter()) as ix:
                for y in raw:
                    ix.observe(y); assert ix.sources()==scan_sources(ix.parse)
                d,ids=ix.sources(); spans=[ix.parse.rows[i] for i in ids]
                assert sorted(raw[s.start:s.end] for s in spans)==[b'Ux12',b'Uy34']; records.append((d,ids,spans))
                ix.observe(85); assert ix.sources()==(0,[])
        assert records[0]==records[1]


def test_delayed_credit_enumeration():
    scores=torch.tensor([.3,-.4],dtype=torch.double,requires_grad=True)
    k=scores.new_tensor([.7,.9]); lit=scores.new_tensor([.2,.8]); which=torch.tensor([1,0]); a=.92
    law=lambda s: second_law(s,a,k,lit,which)
    assert torch.autograd.gradcheck(law,(scores,))
    for y in range(2):
        expect=(1-a)*lit[y]+sum(a*w*((1-p)*lit[y]+p*int(i==y)) for w,p,i in zip(scores.softmax(0),k,which))
        assert torch.allclose(law(scores)[y],expect)
    assert torch.isclose(law(scores).sum(),scores.new_tensor(1.))
