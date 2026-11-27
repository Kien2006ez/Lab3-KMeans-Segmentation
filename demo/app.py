"""Ứng dụng demo Streamlit: phân vùng ảnh bằng K-Means tự cài đặt, chỉnh được mọi tham số.

Chạy:  streamlit run demo/app.py
"""

import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.scripts.data_processing import list_images, load_image_bytes  # noqa: E402
from model.algorithm.segmentation import segment_image  # noqa: E402
from model.config import (  # noqa: E402
    COLOR_SPACES, INIT_METHODS, K_SEARCH_RANGE, PARAMETER_HELP, RAW_DIR, SAMPLE_IMAGES, SegmentationParams,
)
from model.script import plotting  # noqa: E402
from model.script.tuning import elbow_k  # noqa: E402

DEFAULTS = SegmentationParams()


def show_image(img, caption: str) -> None:
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:  # phiên bản Streamlit cũ chưa có tham số width="stretch"
        st.image(img, caption=caption, use_container_width=True)


@st.cache_data(show_spinner=False)
def run_segmentation(image_bytes: bytes, params: dict, with_silhouette: bool) -> dict:
    rgb = load_image_bytes(image_bytes)
    r = segment_image(rgb, SegmentationParams(**params), compute_silhouette=with_silhouette)
    return {"original": r.original, "output": r.output, "palette": r.palette, "share": r.cluster_share,
            "metrics": r.metrics, "history": r.model.inertia_history_, "seconds": r.fit_seconds,
            "run_inertias": r.model.run_inertias_, "size": r.original.shape}


@st.cache_data(show_spinner=False)
def run_k_search(image_bytes: bytes, params: dict) -> dict:
    rgb = load_image_bytes(image_bytes)
    base = SegmentationParams(**params)
    results = [segment_image(rgb, base.replace(k=k, apply_full_res=False)) for k in K_SEARCH_RANGE]
    return {"inertia": [r.metrics["inertia"] for r in results], "silhouette": [r.metrics["silhouette"] for r in results]}


def to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def sidebar_image_source():
    st.sidebar.header("Ảnh đầu vào")
    source = st.sidebar.radio("Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên"], horizontal=True)
    if source == "Tải ảnh lên":
        up = st.sidebar.file_uploader("Chọn ảnh (png, jpg, jpeg, bmp, webp)", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if up is None:
            return None, None
        return up.getvalue(), up.name
    samples = list_images(RAW_DIR)
    if not samples:
        return None, None
    names = [p.stem for p in samples]
    choice = st.sidebar.selectbox("Ảnh mẫu", names, format_func=lambda n: f"{n} - {SAMPLE_IMAGES.get(n, 'ảnh của bạn')}")
    return samples[names.index(choice)].read_bytes(), choice


def sidebar_params() -> tuple:
    st.sidebar.header("Tham số K-Means")
    with st.sidebar.form("params"):
        k = st.slider("K (số cụm / số màu)", 2, 20, DEFAULTS.k, help=PARAMETER_HELP["k"])
        space = st.selectbox("Không gian màu", COLOR_SPACES, index=COLOR_SPACES.index(DEFAULTS.color_space),
                             format_func=str.upper, help=PARAMETER_HELP["color_space"])
        init = st.selectbox("Khởi tạo tâm", INIT_METHODS, index=INIT_METHODS.index(DEFAULTS.init), help=PARAMETER_HELP["init"])
        max_iter = st.slider("Số vòng lặp tối đa (max_iter)", 5, 300, DEFAULTS.max_iter, help=PARAMETER_HELP["max_iter"])
        tol = st.select_slider("Ngưỡng hội tụ (tol)", options=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2], value=DEFAULTS.tol,
                               format_func=lambda v: f"{v:.0e}", help=PARAMETER_HELP["tol"])
        n_init = st.slider("Số lần chạy lại (n_init)", 1, 10, DEFAULTS.n_init, help=PARAMETER_HELP["n_init"])
        resize = st.slider("Thu nhỏ: cạnh dài nhất (0 = giữ nguyên)", 0, 800, DEFAULTS.resize_max_side, 50,
                           help=PARAMETER_HELP["resize_max_side"])
        seed = st.number_input("Hạt giống ngẫu nhiên", 0, 10_000, DEFAULTS.random_state, help=PARAMETER_HELP["random_state"])
        full_res = st.checkbox("Tô lại ảnh gốc độ phân giải đầy đủ", DEFAULTS.apply_full_res, help=PARAMETER_HELP["apply_full_res"])
        silhouette = st.checkbox("Tính silhouette (chậm hơn một chút)", True)
        st.form_submit_button("Phân vùng", type="primary")
    params = SegmentationParams(k=k, color_space=space, init=init, max_iter=max_iter, tol=tol, n_init=n_init,
                                resize_max_side=resize, random_state=int(seed), apply_full_res=full_res)
    return params, silhouette


def render_segmentation_tab(image_bytes: bytes, name: str, params: SegmentationParams, silhouette: bool) -> None:
    with st.spinner("Đang chạy K-Means..."):
        res = run_segmentation(image_bytes, params.to_dict(), silhouette)
    m = res["metrics"]

    c1, c2 = st.columns(2)
    with c1:
        show_image(res["original"], f"Ảnh gốc ({res['size'][1]} x {res['size'][0]})")
    with c2:
        show_image(res["output"], f"Phân vùng K = {params.k} ({params.color_space.upper()}, khởi tạo {params.init})")
        st.download_button("Tải ảnh phân vùng (PNG)", to_png_bytes(res["output"]), f"{name}_k{params.k}.png", "image/png")

    st.subheader("Bảng màu")
    order = np.argsort(-res["share"])
    cells = "".join(
        f"<div style='display:inline-block;margin:0 10px 8px 0;text-align:center;font-size:13px'>"
        f"<div style='width:70px;height:46px;border-radius:6px;border:1px solid #888;background:rgb{tuple(int(v) for v in res['palette'][j])}'></div>"
        f"{res['share'][j] * 100:.1f}%</div>" for j in order)
    st.markdown(cells, unsafe_allow_html=True)

    st.subheader("Chỉ số")
    cols = st.columns(6)
    cols[0].metric("Số vòng lặp", m["n_iter"], "hội tụ" if m["converged"] else "chưa hội tụ", delta_color="off")
    cols[1].metric("Inertia", f"{m['inertia']:,.2f}")
    cols[2].metric("Silhouette", f"{m['silhouette']:.3f}" if "silhouette" in m else "-")
    cols[3].metric("PSNR (dB)", f"{m.get('psnr_full_db', m['psnr_db']):.2f}")
    cols[4].metric("Tỉ lệ nén", f"{m['compression_ratio']:.1f} lần")
    cols[5].metric("Thời gian học", f"{res['seconds']:.2f} s")
    if not m["converged"]:
        st.warning("K-Means chưa hội tụ trong số vòng lặp tối đa. Hãy tăng max_iter hoặc nới ngưỡng tol.")
    st.caption("Inertia chỉ so sánh được khi cùng không gian màu và cùng kích thước thu nhỏ. "
               "PSNR đo trong RGB so với ảnh gốc.")

    with st.expander("Inertia qua các vòng lặp và các lần chạy lại"):
        fig = plotting.convergence_curve(res["history"])
        st.pyplot(fig)
        st.write("Inertia của từng lần chạy lại (n_init):", [round(v, 2) for v in res["run_inertias"]])


def render_k_tab(image_bytes: bytes, params: SegmentationParams) -> None:
    st.write("Vẽ đường cong khuỷu tay và silhouette cho K = 2 đến 12 với các tham số hiện tại.")
    if st.button("Tính đường cong chọn K"):
        with st.spinner("Đang chạy K-Means cho 11 giá trị K..."):
            res = run_k_search(image_bytes, params.to_dict())
        ks = list(K_SEARCH_RANGE)
        fig = plotting.k_curves(ks, res["inertia"], res["silhouette"], "Chọn K")
        st.pyplot(fig)
        best_sil = ks[int(np.argmax(res["silhouette"]))]
        st.write(f"Điểm khuỷu tay gợi ý K = **{elbow_k(ks, res['inertia'])}**, silhouette cao nhất tại K = **{best_sil}**.")
        st.caption("Hai tiêu chí thường cho kết quả khác nhau; silhouette hay nghiêng về K nhỏ. "
                   "Hãy chọn K theo mục đích (số màu mong muốn) và xem ảnh kết quả.")


def render_help_tab() -> None:
    rows = "\n".join(f"| `{name}` | {text} |" for name, text in PARAMETER_HELP.items())
    st.markdown(f"| Tham số | Ý nghĩa |\n|---|---|\n{rows}")
    st.markdown("Thuật toán: khởi tạo K tâm, gán mỗi điểm ảnh vào tâm gần nhất (khoảng cách Euclid), cập nhật tâm "
                "bằng trung bình, lặp lại tới khi hội tụ, rồi thay mỗi điểm ảnh bằng màu của tâm cụm. Chi tiết: `docs/algorithm.md`.")


def main() -> None:
    st.set_page_config(page_title="Phân vùng ảnh K-Means", page_icon="🎨", layout="wide")
    st.title("🎨 Phân vùng ảnh bằng K-Means")
    st.write("K-Means tự cài đặt bằng NumPy. Chỉnh tham số ở thanh bên rồi bấm **Phân vùng**.")

    image_bytes, name = sidebar_image_source()
    params, silhouette = sidebar_params()
    if image_bytes is None:
        st.info("Hãy chọn ảnh mẫu hoặc tải một ảnh lên ở thanh bên.")
        st.stop()
    try:
        params.validate()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    t1, t2, t3 = st.tabs(["Phân vùng", "Chọn K", "Tham số"])
    with t1:
        render_segmentation_tab(image_bytes, name, params, silhouette)
    with t2:
        render_k_tab(image_bytes, params)
    with t3:
        render_help_tab()


if __name__ == "__main__":
    main()
