from pathlib import Path
from .k15_horizon import serve,POLICIES


def test_resident_chosen_prefix_parity():
    raw=(b'apple apricot paper apple paper.'*70)[:1056]
    exe=Path.home()/'sxgc/xsa/target/debug/xsa'
    for mode in POLICIES:
        rows,stats=serve(exe,mode,raw,1024,True)
        assert stats['work']['seal']==1 and stats['work']['append']==64
        for lag in (0,5,31):
            assert rows[lag]==serve(exe,mode,raw[:1024+lag],1024,True)[0][-1]
