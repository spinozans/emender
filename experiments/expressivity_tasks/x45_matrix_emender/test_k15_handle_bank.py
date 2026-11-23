from .k15_handle_bank import Seed,continuations,enumerate_bank
from .k15_relation import reads
import random

class Exact:
    def __init__(self): self.raw=b''
    def rpc(self,line):
        op,h,*_=line.split(); pat=bytes.fromhex(h)
        if op=='append': self.raw+=pat; return dict(visible=len(self.raw))
        return dict(positions=[i for i in range(len(self.raw)-len(pat)) if self.raw[i:i+len(pat)]==pat],tail_starts=0,sealed_rows=0)

def test_current_identical_and_suffix_causal():
    raw=random.Random(42).choices(b'abcd',k=1024); raw=bytes(raw); opts,*_=enumerate_bank(raw,Exact(),audit=True)
    sites,_=reads(raw,Exact()); assert {31+i:v for i,v in enumerate(opts[:,0].flatten()) if v>=0}=={t:bs[-1] for t,bs,_,_ in sites}
    changed=enumerate_bank(raw[:733]+b'x'*291,Exact())[0]; assert (opts[:21]==changed[:21]).all() and (opts[21,:,:30]==changed[21,:,:30]).all()

def test_restart_preserves_original_payload():
    raw=b'abQabRab'+b'x'*25+b'abR'; seed=Seed(8,b'ab',(2,5)); vals,origin=continuations(raw+b'x'*40,32,seed,True,False); assert vals[3]==ord('R') and origin[3]==35 and vals[4]==ord('a')
