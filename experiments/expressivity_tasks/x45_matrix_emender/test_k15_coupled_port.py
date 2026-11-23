from .k15_bookmarks import BookmarkSession
from pathlib import Path
EXE = Path.home() / "sxgc/xsa/target/debug/xsa"
from .k15_coupled_port import candidates


def test_native_suffix_extension_and_multiple_historical_continuations():
    raw=b'abcdefghijX_abcdefghijY_abcdefghij'; s=BookmarkSession(EXE)
    try:
        s.rpc('append '+raw.hex()); rows=candidates(raw,s,True)
        assert {b for n,_,b in rows if n>=10} >= {88,89}
        assert all(pos<len(raw) for _,pos,_ in rows)
    finally: s.close()
