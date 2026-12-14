"""Ghi kết quả thí nghiệm lên Weights & Biases (W&B).

Mỗi dòng của bảng kết quả (một cấu hình, ví dụ một hàm mật độ) thành một run
riêng, nên có thể so sánh các cấu hình trên giao diện W&B. Thêm một run
``<group>-summary`` chứa toàn bộ bảng kết quả và các hình dùng chung.

Tên project lấy từ biến môi trường ``WANDB_PROJECT`` (mặc định
``dpc-reproduction``), entity lấy từ ``WANDB_ENTITY`` (mặc định là tài khoản đang
đăng nhập). Đặt ``WANDB_MODE=disabled`` để chạy notebook mà không ghi lên W&B,
hoặc ``WANDB_MODE=offline`` để ghi tạm ra máy rồi ``wandb sync`` sau.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional

DEFAULT_PROJECT = "dpc-reproduction"


def _to_python(value):
    """Đổi số kiểu numpy về kiểu Python để W&B lưu đúng."""
    return value.item() if hasattr(value, "item") else value


def _images(wandb, figures: Mapping[str, Path]) -> Dict[str, object]:
    """Tạo wandb.Image cho các hình đã tồn tại; bỏ qua hình chưa được lưu."""
    return {key: wandb.Image(str(path)) for key, path in figures.items() if Path(path).exists()}


def log_results(
    results,
    *,
    group: str,
    run_name: Callable[[Mapping], str],
    config_columns: Iterable[str],
    metric_columns: Iterable[str],
    run_figures: Optional[Callable[[Mapping], Mapping[str, Path]]] = None,
    summary_figures: Optional[Mapping[str, Path]] = None,
    extra_config: Optional[Mapping[str, object]] = None,
    tags: Iterable[str] = (),
    project: Optional[str] = None,
) -> List[str]:
    """Ghi một bảng kết quả lên W&B.

    Parameters
    ----------
    results : pandas.DataFrame
        Mỗi dòng là một cấu hình đã chạy.
    group : str
        Tên nhóm run, nên đặt theo notebook (ví dụ ``"04-wine"``).
    run_name : callable
        Nhận một dòng, trả về tên run.
    config_columns : list of str
        Các cột là tham số (ghi vào ``config``).
    metric_columns : list of str
        Các cột là kết quả (ghi vào ``summary``).
    run_figures : callable, optional
        Nhận một dòng, trả về ``{tên: đường dẫn hình}`` của riêng cấu hình đó.
    summary_figures : dict, optional
        Hình dùng chung cho cả nhóm, gắn vào run summary.
    extra_config : dict, optional
        Tham số chung cho mọi run trong nhóm.
    tags : list of str
        Nhãn gắn cho mọi run.
    project : str, optional
        Tên project; mặc định lấy từ ``WANDB_PROJECT`` hoặc ``dpc-reproduction``.

    Returns
    -------
    list of str
        Link các run đã tạo (rỗng nếu không ghi được).
    """
    try:
        import wandb
    except ImportError:
        print("Chưa cài wandb: bỏ qua bước ghi W&B.")
        return []

    project = project or os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT)
    base_config = dict(extra_config or {})
    tags = list(tags)
    urls: List[str] = []
    run = None
    try:
        for _, row in results.iterrows():
            config = {**base_config, **{c: _to_python(row[c]) for c in config_columns}}
            run = wandb.init(
                project=project, group=group, job_type="experiment",
                name=run_name(row), config=config, tags=tags,
            )
            run.summary.update({m: _to_python(row[m]) for m in metric_columns})
            if run_figures is not None:
                images = _images(wandb, run_figures(row))
                if images:
                    run.log(images)
            urls.append(run.url)
            run.finish()
            run = None

        run = wandb.init(
            project=project, group=group, job_type="summary",
            name=f"{group}-summary", config=base_config, tags=tags,
        )
        payload = {"results": wandb.Table(dataframe=results.reset_index(drop=True))}
        payload.update(_images(wandb, summary_figures or {}))
        run.log(payload)
        urls.append(run.url)
        run.finish()
        run = None
    except Exception as error:  # không để lỗi mạng/đăng nhập làm hỏng notebook
        print(f"Không ghi được lên W&B ({type(error).__name__}: {error}).")
        print("Kiểm tra `wandb login`, hoặc đặt WANDB_MODE=disabled để bỏ qua.")
        if run is not None:
            run.finish(exit_code=1)

    urls = [u for u in urls if u]
    for url in urls:
        print("W&B:", url)
    return urls
