"""Chạy K-Means cho các ảnh và các giá trị K, lưu mô hình (tâm cụm) và ảnh phân vùng, ghi log.

Toàn bộ quá trình được ghi vào reports/eval-result/training_log.md.

Chạy:  python -m model.script.training
Ví dụ: python -m model.script.training --image astronaut --k 3 5 8 --color-space lab --init kmeans++
Xem đủ tham số:  python -m model.script.training --help
"""

import argparse
import contextlib
import io
import shutil
import sys
import time
import traceback
from datetime import datetime

from data.scripts.data_processing import list_images, load_image, save_image
from model.algorithm.segmentation import segment_image
from model.config import (
    BACKUP_MODEL_DIR, COLOR_SPACES, DEFAULT_K_LIST, EVAL_RESULT_DIR, INIT_METHODS, MODEL_DIR, PARAMETER_HELP,
    RAW_DIR, SegmentationParams,
)
from model.script.data_preparation import resolve_image

LOG_PATH = EVAL_RESULT_DIR / "training_log.md"
SEGMENTED_DIR = EVAL_RESULT_DIR / "segmented"


class _Tee(io.TextIOBase):
    """Ghi đồng thời ra màn hình và vào bộ nhớ đệm để lưu log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def build_parser() -> argparse.ArgumentParser:
    d = SegmentationParams()
    p = argparse.ArgumentParser(description="Phân vùng ảnh bằng K-Means tự cài đặt")
    p.add_argument("--image", nargs="*", help="tên ảnh trong data/raw_data hoặc đường dẫn (mặc định: tất cả ảnh)")
    p.add_argument("--k", nargs="+", type=int, default=list(DEFAULT_K_LIST), help=PARAMETER_HELP["k"])
    p.add_argument("--color-space", choices=COLOR_SPACES, default=d.color_space, help=PARAMETER_HELP["color_space"])
    p.add_argument("--init", choices=INIT_METHODS, default=d.init, help=PARAMETER_HELP["init"])
    p.add_argument("--max-iter", type=int, default=d.max_iter, help=PARAMETER_HELP["max_iter"])
    p.add_argument("--tol", type=float, default=d.tol, help=PARAMETER_HELP["tol"])
    p.add_argument("--n-init", type=int, default=d.n_init, help=PARAMETER_HELP["n_init"])
    p.add_argument("--resize", type=int, default=d.resize_max_side, help=PARAMETER_HELP["resize_max_side"])
    p.add_argument("--seed", type=int, default=d.random_state, help=PARAMETER_HELP["random_state"])
    p.add_argument("--chunk-size", type=int, default=d.chunk_size, help=PARAMETER_HELP["chunk_size"])
    p.add_argument("--no-full-res", action="store_true", help="không tô lại ảnh gốc độ phân giải đầy đủ")
    return p


def params_from_args(args, k: int) -> SegmentationParams:
    return SegmentationParams(k=k, color_space=args.color_space, init=args.init, max_iter=args.max_iter,
                              tol=args.tol, n_init=args.n_init, resize_max_side=args.resize,
                              random_state=args.seed, apply_full_res=not args.no_full_res,
                              chunk_size=args.chunk_size)


def model_stem(image_stem: str, params: SegmentationParams) -> str:
    return f"{image_stem}_{params.color_space}_{params.init.replace('+', 'p')}_k{params.k}"


def run_training(args) -> None:
    paths = [resolve_image(n) for n in args.image] if args.image else list_images(RAW_DIR)
    if not paths:
        raise SystemExit(f"Không có ảnh nào trong {RAW_DIR}. Chạy `python -m data.scripts.data_collection` hoặc tự thêm ảnh.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    SEGMENTED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Ảnh: {[p.name for p in paths]} | K: {args.k}")
    base = params_from_args(args, args.k[0])
    print("Tham số:", {k: v for k, v in base.to_dict().items() if k != "k"})

    for path in paths:
        rgb = load_image(path)
        print(f"\n[{path.name}] kích thước {rgb.shape[1]}x{rgb.shape[0]}")
        for k in args.k:
            params = params_from_args(args, k)
            result = segment_image(rgb, params)
            m = result.metrics
            stem = model_stem(path.stem, params)
            result.model.save(MODEL_DIR / f"{stem}.npz", extra={
                "image_file": path.name, "image_shape": list(rgb.shape), "params": params.to_dict(),
                "fit_seconds": result.fit_seconds})
            shutil.copy(MODEL_DIR / f"{stem}.npz", BACKUP_MODEL_DIR / f"{stem}.npz")
            save_image(result.output, SEGMENTED_DIR / f"{stem}.png")
            print(f"  K={k:<3d} {m['n_iter']:>3d} vòng, {'hội tụ' if m['converged'] else 'CHƯA hội tụ'}, "
                  f"inertia={m['inertia']:.2f}, silhouette={m['silhouette']:.3f}, PSNR={m['psnr_db']:.2f} dB, "
                  f"{result.fit_seconds:.2f}s -> {stem}.npz")

    print(f"\nĐã lưu mô hình vào {MODEL_DIR} (bản sao: {BACKUP_MODEL_DIR}) và ảnh phân vùng vào {SEGMENTED_DIR}")

    from model.script.eval import evaluate_all

    evaluate_all()


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    buffer = io.StringIO()
    started = datetime.now()
    status = "Thành công"
    try:
        with contextlib.redirect_stdout(_Tee(sys.stdout, buffer)):
            run_training(args)
    except BaseException:
        status = "Lỗi"
        buffer.write(traceback.format_exc())
        raise
    finally:
        EVAL_RESULT_DIR.mkdir(parents=True, exist_ok=True)
        params = params_from_args(args, args.k[0]).to_dict()
        rows = "\n".join(
            f"| `{name}` | {', '.join(map(str, args.k)) if name == 'k' else params[name]} | {PARAMETER_HELP[name]} |"
            for name in PARAMETER_HELP)
        LOG_PATH.write_text(
            "# Log huấn luyện K-Means\n\n"
            f"- Bắt đầu: {started:%Y-%m-%d %H:%M:%S}\n"
            f"- Thời gian chạy: {(datetime.now() - started).total_seconds():.0f} giây\n"
            f"- Trạng thái: {status}\n\n"
            "## Tham số của lần chạy\n\n| Tham số | Giá trị | Ý nghĩa |\n|---|---|---|\n"
            f"{rows}\n\n## Nội dung\n\n```\n{buffer.getvalue().strip()}\n```\n",
            encoding="utf-8")
        print(f"Đã ghi log: {LOG_PATH}")


if __name__ == "__main__":
    main()
