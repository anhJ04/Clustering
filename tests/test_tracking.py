"""Kiểm thử bước ghi W&B ở chế độ tắt (không cần mạng hay tài khoản)."""

import pandas as pd
import pytest

from src.tracking import log_results

pytest.importorskip("wandb")


def test_log_results_runs_when_wandb_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    results = pd.DataFrame(
        {"kernel": ["cutoff", "gaussian"], "dc": [0.1, 0.1], "ARI": [0.8, 0.5]}
    )
    urls = log_results(
        results,
        group="test",
        run_name=lambda row: f"test-{row['kernel']}",
        config_columns=["kernel", "dc"],
        metric_columns=["ARI"],
        run_figures=lambda row: {"missing": tmp_path / "khong_ton_tai.png"},
        summary_figures={"missing": tmp_path / "khong_ton_tai.png"},
    )
    assert urls == []
