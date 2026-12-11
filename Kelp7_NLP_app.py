"""
Aplikasi Streamlit UAS NLP Kelp7
"""

from pathlib import Path
import html
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ----------------------------- Konfigurasi -----------------------------
st.set_page_config(
    page_title="Kelp7 | NLP Analysis",
    page_icon="💬",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
MODEL_DIR = APP_DIR


def resolve_model_path(filename: str) -> Path:
    """Cari file model di folder sejajar skrip dulu, lalu fallback ke ../models/."""
    candidates = [
        MODEL_DIR / filename,
        APP_DIR / filename,
        PROJECT_DIR / "models" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


MULTILABEL_PATH = resolve_model_path("Kelp7_best_multilabel_model.joblib")
NER_PATH = resolve_model_path("Kelp7_best_NER_model.joblib")


# ------------------------ Kompatibilitas Model ------------------------
def _patch_estimator_compatibility(estimator, visited=None):
    """
    Memperbaiki ketidaksesuaian atribut antar versi scikit-learn pada objek
    estimator yang dimuat dari file .joblib/.pkl (misalnya atribut `multi_class`
    pada LogisticRegression).
    """
    if estimator is None:
        return estimator

    if visited is None:
        visited = set()

    obj_id = id(estimator)
    if obj_id in visited:
        return estimator
    visited.add(obj_id)

    est_type_name = type(estimator).__name__
    if est_type_name == "LogisticRegression" and not hasattr(estimator, "multi_class"):
        estimator.multi_class = "auto"

    for attr in ("estimator", "base_estimator"):
        sub_est = getattr(estimator, attr, None)
        if sub_est is not None:
            _patch_estimator_compatibility(sub_est, visited)

    estimators_list = getattr(estimator, "estimators_", None)
    if isinstance(estimators_list, (list, tuple)):
        for sub_est in estimators_list:
            _patch_estimator_compatibility(sub_est, visited)

    named_steps = getattr(estimator, "named_steps", None)
    if isinstance(named_steps, dict):
        for step in named_steps.values():
            _patch_estimator_compatibility(step, visited)

    return estimator


# ----------------------------- Load model ------------------------------
@st.cache_resource
def load_models():
    """Memuat model sekali selama sesi aplikasi."""
    multilabel_path = resolve_model_path("Kelp7_best_multilabel_model.joblib")
    ner_path = resolve_model_path("Kelp7_best_NER_model.joblib")

    if not multilabel_path.exists():
        raise FileNotFoundError(f"Model Multilabel tidak ditemukan: {multilabel_path}")
    if not ner_path.exists():
        raise FileNotFoundError(f"Model NER tidak ditemukan: {ner_path}")

    # Joblib/pickle hanya boleh memuat file model yang berasal dari sumber tepercaya.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        multilabel_bundle = joblib.load(multilabel_path)
        ner_bundle = joblib.load(ner_path)

    if isinstance(multilabel_bundle, dict) and "pipeline" in multilabel_bundle:
        _patch_estimator_compatibility(multilabel_bundle["pipeline"])
    else:
        _patch_estimator_compatibility(multilabel_bundle)

    if isinstance(ner_bundle, dict):
        _patch_estimator_compatibility(ner_bundle.get("crf"))
        _patch_estimator_compatibility(ner_bundle.get("clf"))
    else:
        _patch_estimator_compatibility(ner_bundle)

    return multilabel_bundle, ner_bundle


# ------------------------- Multilabel inference ------------------------
def predict_multilabel(text, bundle):
    pipeline = bundle["pipeline"]
    _patch_estimator_compatibility(pipeline)

    vectorizer = pipeline.named_steps["vec"]
    classifier = pipeline.named_steps["br"]
    _patch_estimator_compatibility(classifier)

    X = vectorizer.transform([text])
    if hasattr(classifier, "predict_proba"):
        scores = classifier.predict_proba(X)[0]
    else:
        scores = classifier.decision_function(X)[0]

    thresholds = np.asarray(bundle["thresholds"], dtype=float)
    labels = bundle["labels"]

    if len(scores) != len(labels) or len(thresholds) != len(labels):
        raise ValueError(
            f"Jumlah skor ({len(scores)}), label ({len(labels)}), dan "
            f"threshold ({len(thresholds)}) tidak selaras."
        )

    results = []
    for label, score, threshold in zip(labels, scores, thresholds):
        results.append({
            "Label": label,
            "Skor": float(score),
            "Threshold": float(threshold),
            "Terdeteksi": bool(score >= threshold),
        })
    return pd.DataFrame(results)


# ------------------------------ NER logic -------------------------------
def is_emoji(char):
    return ord(char) > 0x2000 and not char.isalnum()


def token_feats(words, i):
    """
    Ekstraksi fitur token yang disalin mengikuti fungsi token_feats
    pada notebook Kelp7_NER_modeling.
    """
    word = words[i]
    lower = word.lower()
    features = {
        "bias": 1.0,
        "w": lower,
        "suf2": lower[-2:],
        "suf3": lower[-3:],
        "pre2": lower[:2],
        "pre3": lower[:3],
        "is_title": word.istitle(),
        "is_upper": word.isupper() and len(word) > 1,
        "is_digit": word.isdigit(),
        "is_punct": not any(char.isalnum() for char in word),
        "is_emoji": any(is_emoji(char) for char in word),
        "len": min(len(word), 12),
    }
    features["first"] = i == 0
    features["last"] = i == len(words) - 1
    features["pos_bucket"] = min(i // 5, 6)

    is_punct_token = lambda token: not any(char.isalnum() for char in token)
    left = i
    while left > 0 and not is_punct_token(words[left - 1]):
        left -= 1
    right = i
    while right < len(words) - 1 and not is_punct_token(words[right + 1]):
        right += 1

    features["since_p"] = min(i - left, 8)
    features["until_p"] = min(right - i, 8)
    features["clause_len"] = min(right - left + 1, 15)
    features["n_doc"] = min(len(words) // 8, 6)

    for token in set(item.lower() for item in words[left:right + 1]):
        features["cl_" + token] = 1.0

    for offset in (-3, -2, -1, 1, 2, 3):
        j = i + offset
        features[f"w{offset:+d}"] = words[j].lower() if 0 <= j < len(words) else "<PAD>"

    features["bi-1"] = (
        words[i - 1].lower() + "|" + lower if i > 0 else "<S>|" + lower
    )
    features["bi+1"] = (
        lower + "|" + words[i + 1].lower()
        if i < len(words) - 1 else lower + "|</S>"
    )
    return features


def decode_bio(probabilities, lengths, id2label):
    """Greedy decoding dengan batasan transisi BIO seperti di notebook."""
    output = []
    offset = 0
    for length in lengths:
        token_probs = probabilities[offset:offset + length]
        offset += length
        sequence = []

        for row in token_probs:
            chosen = "O"
            for class_id in np.argsort(-row):
                tag = id2label[int(class_id)]
                if tag.startswith("I-"):
                    valid_previous = (
                        bool(sequence)
                        and sequence[-1].startswith(("B-", "I-"))
                        and sequence[-1][2:] == tag[2:]
                    )
                    if not valid_previous:
                        continue
                chosen = tag
                break
            sequence.append(chosen)
        output.append(sequence)
    return output


def bio_to_spans(tags):
    """Mengubah urutan tag BIO menjadi (label, token_awal, token_akhir)."""
    spans = []
    current = None

    for index, tag in enumerate(tags + ["O"]):
        if current and not (
            tag.startswith("I-") and tag[2:] == current[0]
        ):
            spans.append((current[0], current[1], index - 1))
            current = None

        if tag.startswith("B-") or (tag.startswith("I-") and current is None):
            current = (tag[2:], index)

    return spans


def predict_ner(text, bundle):
    token_matches = [
        (match.group(), match.start(), match.end())
        for match in re.finditer(bundle["tok_regex"], text)
    ]
    if not token_matches:
        return []

    words = [token[0] for token in token_matches]
    features = [token_feats(words, i) for i in range(len(words))]

    if bundle.get("crf") is not None:
        _patch_estimator_compatibility(bundle["crf"])
        tags = bundle["crf"].predict([features])[0]
        token_confidences = [None] * len(words)
    else:
        _patch_estimator_compatibility(bundle["dv"])
        _patch_estimator_compatibility(bundle["clf"])
        X = bundle["dv"].transform(features)
        classifier = bundle["clf"]
        probabilities = np.zeros((X.shape[0], len(bundle["id2label"])))
        probabilities[:, classifier.classes_] = classifier.predict_proba(X)
        tags = decode_bio(probabilities, [len(words)], bundle["id2label"])[0]
        token_confidences = [
            float(probabilities[i, bundle["label2id"][tag]])
            for i, tag in enumerate(tags)
        ]

    results = []
    for label, start_token, end_token in bio_to_spans(list(tags)):
        char_start = token_matches[start_token][1]
        char_end = token_matches[end_token][2]
        conf_values = token_confidences[start_token:end_token + 1]
        confidence = (
            float(np.mean(conf_values))
            if conf_values and conf_values[0] is not None else None
        )
        results.append({
            "Entitas": text[char_start:char_end],
            "Label": label,
            "Mulai": char_start,
            "Akhir": char_end,
            "Skor token rata-rata": confidence,
        })
    return results


# ------------------------------- Tampilan --------------------------------
def render_highlighted_text(text, entities):
    """Menampilkan teks asli dengan rentang entitas diberi highlight."""
    ordered = sorted(entities, key=lambda item: (item["Mulai"], item["Akhir"]))
    pieces = []
    cursor = 0

    for entity in ordered:
        start, end = entity["Mulai"], entity["Akhir"]
        if start < cursor:
            continue
        pieces.append(html.escape(text[cursor:start]))
        label = html.escape(entity["Label"])
        surface = html.escape(text[start:end])
        pieces.append(
            f'<mark class="entity">{surface}'
            f'<span class="entity-label"> {label}</span></mark>'
        )
        cursor = end

    pieces.append(html.escape(text[cursor:]))
    st.markdown(
        """
        <style>
        .ner-text {
            background: var(--secondary-background-color);
            color: var(--text-color);
            padding: 18px;
            border-radius: 10px;
            line-height: 2.2;
            font-size: 1.05rem;
            overflow-wrap: anywhere;
        }
        .entity {
            background: #ffe08a;
            color: #332400;
            border-radius: 5px;
            padding: 3px 5px;
            margin: 0 2px;
        }
        .entity-label {
            font-size: .72rem;
            font-weight: 700;
            color: #553d00;
        }
        </style>
        <div class="ner-text">"""
        + "".join(pieces)
        + "</div>",
        unsafe_allow_html=True,
    )


def show_multilabel_results(text, multilabel_bundle):
    result = predict_multilabel(text, multilabel_bundle)
    detected = result[result["Terdeteksi"]].copy()

    col1, col2 = st.columns(2)
    col1.metric("Label terdeteksi", len(detected))
    col2.metric("Total label", len(result))

    if detected.empty:
        st.info("Tidak ada label yang melewati threshold model.")
    else:
        st.success("Label yang terdeteksi:")
        st.dataframe(
            detected[["Label", "Skor", "Threshold"]],
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Lihat seluruh skor label"):
        st.dataframe(result, use_container_width=True, hide_index=True)

    if multilabel_bundle.get("score_type") == "proba":
        st.caption("Skor ditampilkan sebagai probabilitas keluaran model.")
    else:
        st.caption(
            "Model menghasilkan decision score (bukan probabilitas). "
            "Label ditentukan dengan membandingkan skor terhadap threshold."
        )
    return detected["Label"].tolist()


def show_ner_results(text, ner_bundle):
    entities = predict_ner(text, ner_bundle)

    if not entities:
        st.info("Tidak ada entitas yang terdeteksi oleh model NER.")
        st.markdown("**Teks:**")
        st.write(text)
        return []

    st.markdown("**Teks dengan entitas yang ditandai:**")
    render_highlighted_text(text, entities)

    st.markdown("**Hasil ekstraksi entitas:**")
    table = pd.DataFrame(entities)
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.caption(
        "Rentang Mulai dan Akhir menggunakan indeks karakter; "
        "indeks Akhir tidak termasuk karakter terakhir (format Python)."
    )
    return entities


def main():
    st.title("💬 Kelp7 — NLP Review Analysis")
    st.write(
        "Aplikasi analisis teks ulasan menggunakan model **Multilabel "
        "Classification** dan **Named Entity Recognition (NER)**."
    )

    try:
        multilabel_bundle, ner_bundle = load_models()
    except Exception as error:
        st.error("Model belum berhasil dimuat.")
        st.code(str(error))
        st.info(
            "Pastikan file model `Kelp7_best_multilabel_model.joblib` dan "
            "`Kelp7_best_NER_model.joblib` tersedia di folder repository "
            "atau di folder `models/`."
        )
        st.stop()

    with st.sidebar:
        st.header("Navigasi")
        page = st.radio(
            "Pilih fitur",
            [
                "Beranda",
                "Prediksi Multilabel",
                "Prediksi NER",
                "Analisis Terintegrasi",
            ],
        )
        st.divider()
        st.caption("Kelp7 | Proyek UAS NLP")
        st.caption(
            f"Multilabel: {multilabel_bundle.get('representation', '-')}"
            f" + {multilabel_bundle.get('algorithm', '-')}"
        )
        st.caption(f"NER: {ner_bundle.get('model_name', '-')}")

    if page == "Beranda":
        st.subheader("Selamat datang!")
        st.write(
            "Masukkan teks ulasan untuk mengetahui aspek dan sentimen "
            "yang terdeteksi, serta bagian teks yang dikenali sebagai entitas."
        )
        st.markdown(
            """
            **Fitur aplikasi**
- Prediksi Multilabel: mendeteksi beberapa label aspek-sentimen.
- Prediksi NER: mengekstrak span teks dan label entitas.
- Analisis Terintegrasi: membandingkan keluaran kedua model.
            """
        )
        st.info(
            "Contoh teks: Aplikasinya mudah dipakai tapi pengiriman lama banget."
        )

    elif page == "Prediksi Multilabel":
        st.subheader("Prediksi Multilabel")
        text_input = st.text_area(
            "Masukkan teks ulasan",
            placeholder="Contoh: Aplikasinya mudah dipakai tapi pengiriman lama banget.",
            height=130,
            key="multilabel_text",
        )
        if st.button("Analisis Multilabel", type="primary"):
            if not text_input.strip():
                st.warning("Masukkan teks terlebih dahulu.")
            else:
                try:
                    show_multilabel_results(text_input.strip(), multilabel_bundle)
                except Exception as err:
                    st.error("Terjadi kesalahan saat prediksi multilabel.")
                    st.code(str(err))

    elif page == "Prediksi NER":
        st.subheader("Prediksi Named Entity Recognition")
        text_input = st.text_area(
            "Masukkan teks ulasan",
            placeholder="Contoh: Aplikasinya mudah dipakai tapi pengiriman lama banget.",
            height=130,
            key="ner_text",
        )
        if st.button("Analisis NER", type="primary"):
            if not text_input.strip():
                st.warning("Masukkan teks terlebih dahulu.")
            else:
                try:
                    show_ner_results(text_input.strip(), ner_bundle)
                except Exception as err:
                    st.error("Terjadi kesalahan saat prediksi NER.")
                    st.code(str(err))

    elif page == "Analisis Terintegrasi":
        st.subheader("Analisis Terintegrasi")
        text_input = st.text_area(
            "Masukkan satu teks ulasan",
            placeholder="Contoh: Aplikasinya mudah dipakai tapi pengiriman lama banget.",
            height=130,
            key="integrated_text",
        )
        if st.button("Jalankan Kedua Model", type="primary"):
            if not text_input.strip():
                st.warning("Masukkan teks terlebih dahulu.")
            else:
                try:
                    clean_text = text_input.strip()
                    st.markdown("### 1. Hasil Multilabel")
                    detected_labels = show_multilabel_results(
                        clean_text, multilabel_bundle
                    )

                    st.divider()
                    st.markdown("### 2. Hasil NER")
                    entities = show_ner_results(clean_text, ner_bundle)
                    ner_labels = sorted(set(item["Label"] for item in entities))

                    st.divider()
                    st.markdown("### 3. Ringkasan Konsistensi")
                    common = sorted(set(detected_labels) & set(ner_labels))
                    multilabel_only = sorted(set(detected_labels) - set(ner_labels))
                    ner_only = sorted(set(ner_labels) - set(detected_labels))

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Label sama-sama terdeteksi", len(common))
                    c2.metric("Hanya di Multilabel", len(multilabel_only))
                    c3.metric("Hanya di NER", len(ner_only))

                    if common:
                        st.write("**Label yang muncul pada kedua keluaran:**")
                        st.write(", ".join(common))
                    else:
                        st.info(
                            "Belum ada label yang sama-sama terdeteksi oleh "
                            "kedua model pada teks ini."
                        )

                    with st.expander("Detail perbandingan label"):
                        st.write("**Multilabel:**", detected_labels or "Tidak ada")
                        st.write("**NER:**", ner_labels or "Tidak ada")
                    st.caption(
                        "Ringkasan ini membandingkan nama label yang terdeteksi. "
                        "Kedua model memiliki mekanisme prediksi berbeda, sehingga "
                        "hasil yang tidak sama bukan otomatis berarti salah."
                    )
                except Exception as err:
                    st.error("Terjadi kesalahan saat menjalankan analisis terintegrasi.")
                    st.code(str(err))


if __name__ == "__main__":
    main()
