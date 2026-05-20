import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Olist Late Delivery Prediction",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PATH CONFIG - FIXED
# =========================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = PROJECT_ROOT / "reports"
MODEL_PATH = PROJECT_ROOT / "reports" / "models"

# Nếu mày đặt streamlit_app.py ở root project thay vì app/
# thì tự fallback về root hiện tại
if not DATA_PATH.exists():
    PROJECT_ROOT = APP_DIR
    DATA_PATH = PROJECT_ROOT / "data" / "processed"
    REPORT_PATH = PROJECT_ROOT / "reports"
    MODEL_PATH = PROJECT_ROOT / "reports" / "models"

# =========================================================
# STYLE
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 38px;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .sub-title {
        color: #6b7280;
        font-size: 16px;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# LOADERS
# =========================================================

@st.cache_data
def load_dataset(data_path_str):
    data_path = Path(data_path_str)

    candidates = [
        data_path / "olist_model_ready.csv",
        data_path / "olist_cleaned.csv",
        data_path / "olist_merged.csv"
    ]

    for path in candidates:
        if path.exists():
            return pd.read_csv(path), str(path)

    return None, None


@st.cache_data
def load_model_results(report_path_str):
    report_path = Path(report_path_str)

    candidates = [
        report_path / "model_comparison_5_models.csv",
        report_path / "model_comparison_tuned.csv",
        report_path / "model_comparison_default.csv"
    ]

    for path in candidates:
        if path.exists():
            return pd.read_csv(path), str(path)

    return None, None


@st.cache_data
def load_final_summary(report_path_str):
    report_path = Path(report_path_str)
    path = report_path / "final_project_summary.csv"

    if path.exists():
        return pd.read_csv(path), str(path)

    return None, None


def load_metadata():
    path = MODEL_PATH / "model_metadata.pkl"
    if path.exists():
        return joblib.load(path), str(path)
    return None, None


# =========================================================
# PREDICTION HELPERS
# =========================================================

def demo_risk_score(input_df):
    row = input_df.iloc[0]
    score = 0.08

    if row.get("customer_state", "") != row.get("seller_state", ""):
        score += 0.13

    if row.get("customer_state", "") in ["AM", "RR", "AP", "CE", "PE"]:
        score += 0.10

    estimated_days = float(row.get("estimated_delivery_days", 0))
    freight = float(row.get("total_freight", 0))
    weight = float(row.get("product_weight_g", 0))
    volume = float(row.get("product_volume_cm3", 0))
    approval_hours = float(row.get("approval_hours", 0))
    month = int(row.get("purchase_month", 0))
    payment_value = float(row.get("payment_value", 0))
    total_price = float(row.get("total_price", 0))

    if estimated_days > 20:
        score += 0.12
    if estimated_days > 30:
        score += 0.08
    if freight > 30:
        score += 0.08
    if freight > 60:
        score += 0.08
    if weight > 3000:
        score += 0.06
    if volume > 15000:
        score += 0.05
    if approval_hours > 24:
        score += 0.10
    if month in [11, 12, 1]:
        score += 0.08
    if payment_value > 300:
        score += 0.05
    if total_price > 250:
        score += 0.03

    return float(np.clip(score, 0.02, 0.92))


def predict_with_saved_model(input_df, metadata):
    model_name = metadata.get("best_model_name", "Unknown")
    threshold = float(metadata.get("best_threshold", 0.5))

    if model_name == "Logistic Regression Scratch":
        preprocessor = joblib.load(MODEL_PATH / "scratch_preprocessor.pkl")
        model = joblib.load(MODEL_PATH / "best_scratch_model.pkl")

        X_processed = preprocessor.transform(input_df)
        if hasattr(X_processed, "toarray"):
            X_processed = X_processed.toarray()

        probability = float(model.predict_proba(X_processed)[0])
    else:
        model = joblib.load(MODEL_PATH / "best_model.pkl")
        probability = float(model.predict_proba(input_df)[0][1])

    prediction = int(probability >= threshold)

    return prediction, probability, threshold, model_name


def show_prediction_result(probability, threshold):
    st.progress(min(float(probability), 1.0))

    if probability >= threshold:
        st.error(f"🔴 Nguy cơ giao trễ — Probability: {probability:.2%}")
        st.write("Nên ưu tiên kiểm tra đơn hàng này hoặc cảnh báo sớm cho đội vận hành.")
    elif probability >= threshold * 0.6:
        st.warning(f"🟡 Rủi ro trung bình — Probability: {probability:.2%}")
        st.write("Nên theo dõi thêm thông tin vận chuyển, seller và thời gian dự kiến.")
    else:
        st.success(f"🟢 Có khả năng đúng hạn — Probability: {probability:.2%}")
        st.write("Đơn hàng hiện có mức rủi ro thấp.")


# =========================================================
# LOAD DATA
# =========================================================

df, dataset_path = load_dataset(str(DATA_PATH))
results_df, results_path = load_model_results(str(REPORT_PATH))
summary_df, summary_path = load_final_summary(str(REPORT_PATH))
metadata, metadata_path = load_metadata()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("📦 Olist ML App")

page = st.sidebar.radio(
    "Chọn page",
    [
        "1. Tổng quan",
        "2. Data & EDA",
        "3. Model Comparison",
        "4. Prediction Demo"
    ]
)

st.sidebar.divider()
st.sidebar.write("**Detected paths**")
st.sidebar.caption(f"APP_DIR: {APP_DIR}")
st.sidebar.caption(f"PROJECT_ROOT: {PROJECT_ROOT}")
st.sidebar.caption(f"DATA_PATH: {DATA_PATH}")
st.sidebar.caption(f"REPORT_PATH: {REPORT_PATH}")
st.sidebar.caption(f"MODEL_PATH: {MODEL_PATH}")

st.sidebar.divider()
st.sidebar.write("**File status**")

if dataset_path:
    st.sidebar.success("Dataset loaded")
    st.sidebar.caption(dataset_path)
else:
    st.sidebar.error("Dataset missing")

if results_path:
    st.sidebar.success("Model results loaded")
    st.sidebar.caption(results_path)
else:
    st.sidebar.warning("Model results missing")

if metadata_path:
    st.sidebar.success("Model metadata loaded")
    st.sidebar.caption(metadata_path)
else:
    st.sidebar.warning("Model metadata missing")


# =========================================================
# PAGE 1
# =========================================================

if page == "1. Tổng quan":
    st.markdown('<div class="main-title">Dự đoán giao hàng trễ trong thương mại điện tử</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Brazilian E-Commerce Public Dataset by Olist · Binary Classification</div>', unsafe_allow_html=True)

    st.write("")

    col1, col2, col3, col4 = st.columns(4)

    rows = df.shape[0] if df is not None else 0
    cols = df.shape[1] if df is not None else 0

    if df is not None and "late_delivery" in df.columns:
        late_rate = df["late_delivery"].mean()
    else:
        late_rate = np.nan

    if results_df is not None and "model" in results_df.columns:
        sort_cols = [c for c in ["f1_score", "recall", "pr_auc"] if c in results_df.columns]
        best_model = results_df.sort_values(by=sort_cols, ascending=False).iloc[0]["model"] if sort_cols else "Available"
    else:
        best_model = "Not available"

    col1.metric("Rows", f"{rows:,}")
    col2.metric("Columns", f"{cols:,}")
    col3.metric("Late Rate", f"{late_rate:.2%}" if not np.isnan(late_rate) else "N/A")
    col4.metric("Best Model", best_model)

    st.divider()

    st.subheader("Pipeline project")
    pipeline_df = pd.DataFrame({
        "Step": [
            "01 Data Preparation",
            "02 EDA / BI Analysis",
            "03 Preprocessing",
            "04 Model Training",
            "05 Final Result / Demo"
        ],
        "Output": [
            "Merge data, create target late_delivery",
            "Statistics, univariate, bivariate, multivariate insights",
            "Feature selection, encoding, scaling, train/test split",
            "Train 5 models, threshold tuning, compare metrics",
            "Final model, prediction demo, business recommendation"
        ]
    })
    st.dataframe(pipeline_df, use_container_width=True)

    st.subheader("Final summary")
    if summary_df is not None:
        st.dataframe(summary_df, use_container_width=True)
    else:
        st.info("Chưa có final_project_summary.csv. Nếu muốn hiện, chạy notebook 05 trước.")


# =========================================================
# PAGE 2
# =========================================================

elif page == "2. Data & EDA":
    st.title("Data & EDA")

    if df is None:
        st.error("Không tìm thấy dataset trong data/processed/.")
        st.write("App đang tìm ở:")
        st.code(str(DATA_PATH))
        st.write("Cần có một trong các file:")
        st.code("olist_model_ready.csv\nolist_cleaned.csv\nolist_merged.csv")
        st.stop()

    st.subheader("Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Dataset shape")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

    st.subheader("Target distribution")
    if "late_delivery" in df.columns:
        target_count = df["late_delivery"].value_counts().reset_index()
        target_count.columns = ["late_delivery", "count"]
        st.dataframe(target_count, use_container_width=True)
        st.bar_chart(target_count.set_index("late_delivery")["count"])
        st.dataframe((df["late_delivery"].value_counts(normalize=True) * 100).to_frame("percent"), use_container_width=True)
    else:
        st.warning("Không thấy cột late_delivery.")

    st.subheader("Numeric statistics")
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if numeric_cols:
        st.dataframe(df[numeric_cols].describe().T, use_container_width=True)

    st.subheader("Missing values")
    missing_df = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": df.isna().mean() * 100
    })
    missing_df = missing_df[missing_df["missing_count"] > 0].sort_values("missing_percent", ascending=False)

    if len(missing_df) > 0:
        st.dataframe(missing_df, use_container_width=True)
    else:
        st.success("Không có missing values đáng kể.")

    st.subheader("Late rate by category")
    cat_options = [
        c for c in [
            "customer_state",
            "seller_state",
            "payment_type",
            "product_category_name_english",
            "purchase_month"
        ]
        if c in df.columns
    ]

    if "late_delivery" in df.columns and cat_options:
        selected_cat = st.selectbox("Chọn categorical feature", cat_options)
        late_by_cat = (
            df.groupby(selected_cat)["late_delivery"]
            .mean()
            .sort_values(ascending=False)
            .head(15)
            .reset_index()
        )
        st.dataframe(late_by_cat, use_container_width=True)
        st.bar_chart(late_by_cat.set_index(selected_cat)["late_delivery"])


# =========================================================
# PAGE 3
# =========================================================

elif page == "3. Model Comparison":
    st.title("Model Comparison")

    if results_df is None:
        st.error("Không tìm thấy file kết quả model.")
        st.write("App đang tìm ở:")
        st.code(str(REPORT_PATH))
        st.write("Cần có một trong các file:")
        st.code("model_comparison_5_models.csv\nmodel_comparison_tuned.csv\nmodel_comparison_default.csv")
        st.stop()

    st.subheader("Model results")
    st.dataframe(results_df, use_container_width=True)

    metric_cols = [
        c for c in [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc"
        ]
        if c in results_df.columns
    ]

    if metric_cols:
        selected_metric = st.selectbox(
            "Chọn metric",
            metric_cols,
            index=metric_cols.index("f1_score") if "f1_score" in metric_cols else 0
        )
        chart_df = results_df.sort_values(selected_metric, ascending=False)
        st.bar_chart(chart_df.set_index("model")[selected_metric])

    st.subheader("Best model")
    sort_cols = [c for c in ["f1_score", "recall", "pr_auc"] if c in results_df.columns]
    if sort_cols:
        best_row = results_df.sort_values(by=sort_cols, ascending=False).iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Model", best_row["model"])
        c2.metric("F1-score", f"{best_row.get('f1_score', 0):.3f}")
        c3.metric("Recall", f"{best_row.get('recall', 0):.3f}")
        c4.metric("PR-AUC", f"{best_row.get('pr_auc', 0):.3f}")

    st.info("Dữ liệu mất cân bằng nên ưu tiên F1-score, Recall và PR-AUC thay vì Accuracy.")


# =========================================================
# PAGE 4
# =========================================================

elif page == "4. Prediction Demo":
    st.title("Prediction Demo")

    if metadata and "features" in metadata:
        features = metadata["features"]
    else:
        features = [
            "customer_state",
            "seller_state",
            "payment_type",
            "product_category_name_english",
            "total_items",
            "total_price",
            "total_freight",
            "seller_count",
            "product_count",
            "payment_value",
            "payment_installments",
            "payment_methods_count",
            "product_weight_g",
            "product_volume_cm3",
            "purchase_month",
            "purchase_dayofweek",
            "purchase_hour",
            "approval_hours",
            "estimated_delivery_days",
            "days_to_shipping_limit"
        ]

    with st.form("prediction_form"):
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            customer_state = st.selectbox("Customer State", ["SP", "RJ", "MG", "BA", "PR", "RS", "SC", "PE", "CE", "AM", "RR", "AP"])
            seller_state = st.selectbox("Seller State", ["SP", "RJ", "MG", "BA", "PR", "RS", "SC", "PE", "CE", "AM"])
            payment_type = st.selectbox("Payment Type", ["credit_card", "boleto", "voucher", "debit_card"])

        with col2:
            product_category = st.selectbox("Product Category", ["health_beauty", "bed_bath_table", "sports_leisure", "computers_accessories", "furniture_decor", "housewares", "auto", "unknown"])
            total_items = st.number_input("Total Items", min_value=1, value=1)
            product_count = st.number_input("Product Count", min_value=1, value=1)

        with col3:
            total_price = st.number_input("Total Price", min_value=0.0, value=120.0)
            total_freight = st.number_input("Freight Value", min_value=0.0, value=20.0)
            payment_value = st.number_input("Payment Value", min_value=0.0, value=140.0)

        with col4:
            product_weight_g = st.number_input("Product Weight (g)", min_value=0.0, value=800.0)
            product_volume_cm3 = st.number_input("Product Volume (cm³)", min_value=0.0, value=5000.0)
            estimated_delivery_days = st.number_input("Estimated Delivery Days", min_value=1.0, value=15.0)

        col5, col6, col7, col8 = st.columns(4)

        with col5:
            seller_count = st.number_input("Seller Count", min_value=1, value=1)

        with col6:
            payment_installments = st.number_input("Payment Installments", min_value=1, value=3)

        with col7:
            payment_methods_count = st.number_input("Payment Methods Count", min_value=1, value=1)

        with col8:
            approval_hours = st.number_input("Approval Hours", min_value=0.0, value=2.0)

        col9, col10, col11, col12 = st.columns(4)

        with col9:
            purchase_month = st.slider("Purchase Month", 1, 12, 8)
        with col10:
            purchase_dayofweek = st.slider("Purchase Day of Week", 0, 6, 2)
        with col11:
            purchase_hour = st.slider("Purchase Hour", 0, 23, 14)
        with col12:
            days_to_shipping_limit = st.number_input("Days to Shipping Limit", min_value=0.0, value=4.0)

        submitted = st.form_submit_button("Predict", type="primary")

    input_dict = {
        "customer_state": customer_state,
        "seller_state": seller_state,
        "payment_type": payment_type,
        "product_category_name_english": product_category,
        "total_items": total_items,
        "total_price": total_price,
        "total_freight": total_freight,
        "seller_count": seller_count,
        "product_count": product_count,
        "payment_value": payment_value,
        "payment_installments": payment_installments,
        "payment_methods_count": payment_methods_count,
        "product_weight_g": product_weight_g,
        "product_volume_cm3": product_volume_cm3,
        "purchase_month": purchase_month,
        "purchase_dayofweek": purchase_dayofweek,
        "purchase_hour": purchase_hour,
        "approval_hours": approval_hours,
        "estimated_delivery_days": estimated_delivery_days,
        "days_to_shipping_limit": days_to_shipping_limit
    }

    input_df = pd.DataFrame([input_dict])
    input_df = input_df[[c for c in features if c in input_df.columns]]

    st.subheader("Input data")
    st.dataframe(input_df, use_container_width=True)

    if submitted:
        if metadata:
            try:
                prediction, probability, threshold, model_name = predict_with_saved_model(input_df, metadata)
                st.write(f"Model: **{model_name}**")
                st.write(f"Threshold: **{threshold:.4f}**")
                show_prediction_result(probability, threshold)
            except Exception as e:
                st.warning("Không load được model thật. App dùng demo scoring.")
                st.code(str(e))
                probability = demo_risk_score(input_df)
                show_prediction_result(probability, 0.5)
        else:
            probability = demo_risk_score(input_df)
            show_prediction_result(probability, 0.5)

    st.subheader("Business action")
    action_df = pd.DataFrame({
        "Risk level": ["Low", "Medium", "High"],
        "Suggested action": [
            "Theo dõi bình thường",
            "Kiểm tra thêm thông tin seller / vận chuyển",
            "Gắn cờ rủi ro, ưu tiên xử lý và thông báo khách hàng"
        ]
    })
    st.dataframe(action_df, use_container_width=True)
