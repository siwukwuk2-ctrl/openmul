"""End-to-end CLI tests using the default mock provider."""

from __future__ import annotations

import io

from openmul import cli


def test_cli_runs_with_mock_provider(monkeypatch, capsys):
    monkeypatch.setenv("OPENMUL_PROVIDER", "mock")
    rc = cli.main(["hi"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out.strip()  # synthesizer produced something


def test_cli_reads_stdin(monkeypatch, capsys):
    monkeypatch.setenv("OPENMUL_PROVIDER", "mock")
    monkeypatch.setattr("sys.stdin", io.StringIO("explain quicksort briefly"))
    rc = cli.main(["-"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out.strip()


def test_cli_verbose_emits_agent_messages(monkeypatch, capsys):
    monkeypatch.setenv("OPENMUL_PROVIDER", "mock")
    rc = cli.main(["-v", "explain how a hash map handles collisions in detail"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "PLANNER" in captured.err
    assert "SYNTHESIZER" in captured.err
