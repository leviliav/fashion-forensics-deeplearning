"""D5 Streamlit demo for the Deep Learning product forecast."""

from __future__ import annotations

import logging
from datetime import date

import streamlit as st

from src.d5_serving.contracts import PredictionContractError, parse_prediction
from src.d5_serving.d4_predictor import FeatureSchemaMismatchError
from src.d5_serving.images import ImageInputError, decode_product_image
from src.d5_serving.plugin import PredictorLoadError, load_predictor

LOGGER = logging.getLogger("d5.application")


@st.cache_resource(show_spinner="Loading the D3/D4 model...")
def _load_predictor():
    return load_predictor()


def _show_prediction(result) -> None:
    st.success("Prediksi selesai.")

    sales_col, lifecycle_col, redundancy_col = st.columns(3)
    sales_col.metric("Total unit, 6 minggu", f"{result.sales.total_units:,.2f}")
    if result.lifecycle.median_weeks is not None:
        lifecycle_label = f"~{result.lifecycle.median_weeks:g} minggu"
    else:
        lifecycle_label = f"≥ {result.lifecycle.beyond_week} minggu"
    lifecycle_col.metric("Estimasi lifecycle", lifecycle_label)
    if result.similarity.visual_redundancy_score is None:
        redundancy_label = "Tidak tersedia"
    else:
        redundancy_label = f"{result.similarity.visual_redundancy_score:.3f}"
    redundancy_col.metric("Skor redundancy visual", redundancy_label)

    st.subheader("Ramalan penjualan")
    chart_data = {
        "Minggu": [f"Minggu {week}" for week in range(1, 7)],
        "Unit": list(result.sales.weekly_units),
    }
    st.bar_chart(chart_data, x="Minggu", y="Unit")
    st.dataframe(
        [
            {"Minggu": f"Minggu {week}", "Prediksi unit": units}
            for week, units in enumerate(result.sales.weekly_units, start=1)
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Lifecycle")
    if result.lifecycle.survival_curve:
        st.line_chart(
            {
                "Minggu": [point.week for point in result.lifecycle.survival_curve],
                "Peluang masih aktif": [
                    point.survival_probability for point in result.lifecycle.survival_curve
                ],
            },
            x="Minggu",
            y="Peluang masih aktif",
        )
    else:
        st.caption("Kurva survival tidak disediakan oleh artifact model.")

    st.subheader("Produk terdahulu yang mirip")
    if result.similarity.matches:
        st.dataframe(
            [
                {
                    "Article ID": item.article_id,
                    "Tanggal penjualan pertama": item.first_sale_date.isoformat(),
                    "Cosine similarity": item.cosine_similarity,
                }
                for item in result.similarity.matches
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Model tidak mengembalikan produk terdahulu yang mirip.")

    if result.image_attributes.product_type or result.image_attributes.colour:
        st.subheader("Atribut gambar")
        attr_col1, attr_col2 = st.columns(2)
        attr_col1.metric("Tipe produk", result.image_attributes.product_type or "—")
        attr_col2.metric("Warna", result.image_attributes.colour or "—")

    st.caption(
        f"Model: {result.model_ref} · Tanggal acuan: {result.first_sale_date.isoformat()}"
    )


def main() -> None:
    st.set_page_config(page_title="Fashion Forensics · DL Demo", page_icon="🧵", layout="wide")
    st.title("Fashion Forensics: prediksi lifecycle dan tren")
    st.write(
        "Unggah foto produk dan isi tanggal penjualan pertamanya. Model D3/D4 akan "
        "menghasilkan lifecycle, ramalan enam minggu, dan produk serupa."
    )
    st.caption(
        "Mode A · tanggal penjualan pertama menjadi proxy tanggal awal produk. "
        "Semua prediksi berasal dari model DL yang dikonfigurasi."
    )

    try:
        predictor, configured_model_ref = _load_predictor()
    except PredictorLoadError as exc:
        predictor = None
        configured_model_ref = None
        st.sidebar.warning(f"Model belum siap: {exc}")
    else:
        label = configured_model_ref or getattr(predictor, "model_ref", None) or "D3/D4"
        if getattr(predictor, "is_synthetic_dev", False):
            st.sidebar.warning(f"Checkpoint synthetic dev: {label}")
        else:
            st.sidebar.success(f"Model siap: {label}")
    st.sidebar.caption("Status model diperiksa saat aplikasi dibuka.")

    image_file = st.file_uploader(
        "Foto produk (JPEG, PNG, atau WebP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Maksimum 8 MiB. Gambar diteruskan sebagai RGB; transform D3 tetap dilakukan model.",
    )
    first_sale_date = st.date_input(
        "Tanggal penjualan pertama",
        value=date.today(),
        help="Masukkan tanggal kalender first logged sale (`birth_date`), bukan `birth_week`.",
    )

    image_rgb = None
    if image_file is not None:
        try:
            image_rgb = decode_product_image(image_file.getvalue())
        except ImageInputError as exc:
            st.error(str(exc))
        else:
            st.image(image_rgb, caption="Foto yang akan dianalisis", width=280)

    submitted = st.button(
        "Prediksi produk",
        type="primary",
        disabled=predictor is None,
    )
    if predictor is None:
        st.info(
            "Inference belum aktif. Untuk adapter D4 bawaan, siapkan checkpoint D4 dan "
            "atur `D5_D4_CHECKPOINT`, `D5_D4_SOURCE_ROOT`, dan `D5_D3_SOURCE_ROOT` "
            "ke folder artifact masing-masing, lalu mulai ulang aplikasi."
        )
    elif getattr(predictor, "is_synthetic_dev", False):
        st.warning(
            "Checkpoint D4 ini dilatih pada data sintetis untuk memeriksa wiring saja. "
            "Hasilnya bukan prediksi H&M dan tidak boleh dipakai untuk evaluasi atau laporan."
        )

    if not submitted:
        return
    if image_file is None:
        st.error("Unggah foto produk terlebih dahulu.")
        return
    if image_rgb is None:
        st.error("Perbaiki gambar yang diunggah sebelum meminta prediksi.")
        return

    try:
        with st.spinner("Menjalankan encoder D3 dan fusion model D4..."):
            raw_result = predictor.predict_product(image_rgb, first_sale_date)
            result = parse_prediction(raw_result, expected_date=first_sale_date)
    except PredictionContractError as exc:
        LOGGER.exception("D3/D4 returned an invalid prediction contract")
        st.error(f"Keluaran model belum sesuai kontrak D5: {exc}")
        return
    except FeatureSchemaMismatchError as exc:
        LOGGER.exception("D3 feature schema does not match the D4 checkpoint")
        st.error(str(exc))
        return
    except Exception:
        LOGGER.exception("D5 inference failed")
        st.error("Inference gagal. Periksa log model dan status artifact D3/D4.")
        return

    _show_prediction(result)


if __name__ == "__main__":
    main()
