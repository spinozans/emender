"""R2 runner parsing and arm-isolation tests (no model calls)."""
from __future__ import annotations

from pathlib import Path

from integrated.r2_runner import docker_command, parse_action, write_memory_tool


def test_parse_action_forms():
    assert parse_action("```bash\necho hi\n```") == "echo hi"
    assert parse_action("text\n```sh\nls -la\n```") == "ls -la"
    assert parse_action("memory_search alias-foo") == "memory_search alias-foo"
    assert parse_action("echo one\ncat <<'EOF' > /tmp/x\nhi\nEOF\nDONE") == \
        "echo one\ncat <<'EOF' > /tmp/x\nhi\nEOF"
    assert parse_action("DONE") == ""
    assert parse_action("no code here") is None


def test_docker_arm_isolation(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    bindir = tmp_path / "bin"
    write_memory_tool(bindir)
    base = ["docker", "run"]
    no = docker_command(ws, bindir, tmp_path / "r2", tmp_path / "oracle",
                        "no_memory", "true")
    assert "MEMORY_MODE=disabled" in no
    assert not any("/opt/r2:ro" in x for x in no)
    ret = docker_command(ws, bindir, tmp_path / "r2", tmp_path / "oracle",
                         "retrieved", "true")
    assert "MEMORY_MODE=retrieved" in ret
    assert any("/opt/r2/r2.sxi2:ro" in x for x in ret)
    assert not any("/opt/oracle:ro" in x for x in ret)
    oracle = docker_command(ws, bindir, tmp_path / "r2", tmp_path / "oracle",
                            "oracle", "true")
    assert "MEMORY_MODE=oracle" in oracle
    assert any("/opt/oracle:ro" in x for x in oracle)
    assert not any("/opt/r2:ro" in x for x in oracle)
