import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Interactive Linear Regression App",
    page_icon="",
    layout="wide"
)

# =====================================================
# CUSTOM CSS
# =====================================================
st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: 700;
    color: #1f4e79;
}
.metric-card {
    background-color: #f2f6fc;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #d9e2ef;
}
.small-text {
    font-size: 14px;
    color: #666;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.image(
    "https://brand.umpsa.edu.my/images/logo-umpsa-full-color2.png",
    use_container_width=True
)

st.sidebar.image(
    "https://tse4.mm.bing.net/th/id/OIP.NMZUL85zcvJ4NkV1pQJ7uwHaEK?cb=thfvnextfalcon2&rs=1&pid=ImgDetMain&o=7&rm=3",
    use_container_width=True
)

st.sidebar.markdown("Developers")
st.sidebar.write("• Ku Muhammad Naim Ku Khalif")
st.sidebar.write("• Ashraff Ruslan")

st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

# =====================================================
# HELPER FUNCTIONS
# =====================================================
def is_numeric(series):
    return pd.api.types.is_numeric_dtype(series)

def regression_equation(params, predictors):
    eq = f"ŷ = {params.iloc[0]:.4f}"
    for i, var in enumerate(predictors, start=1):
        sign = "+" if params.iloc[i] >= 0 else "-"
        eq += f" {sign} {abs(params.iloc[i]):.4f}({var})"
    return eq

def clean_column_names(df):
    df.columns = df.columns.str.strip()
    return df

# =====================================================
# HEADER
# =====================================================
st.markdown('<div class="main-title">Interactive Linear Regression Framework</div>', unsafe_allow_html=True)
st.markdown(
    "This web app allows users to upload data, explore variables, build a linear regression model, "
    "evaluate model performance, visualize results, and make predictions."
)

st.divider()

# =====================================================
# MAIN APP
# =====================================================
if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)
    df = clean_column_names(df)

    st.success("Dataset uploaded successfully.")

    # Dataset overview
    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))
    col4.metric("Numeric Columns", len(df.select_dtypes(include=np.number).columns))

    with st.expander("Preview Dataset", expanded=True):
        st.dataframe(df.head(20), use_container_width=True)

    with st.expander("Dataset Information"):
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str),
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })
        st.dataframe(info_df, use_container_width=True)

    st.divider()

    # Sidebar controls
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    st.sidebar.markdown("Model Settings")

    target = st.sidebar.selectbox(
        "Select Dependent Variable, y",
        numeric_columns
    )

    features = st.sidebar.multiselect(
        "Select Independent Variable(s), X",
        [col for col in numeric_columns if col != target]
    )

    test_size = st.sidebar.slider(
        "Test Size (%)",
        min_value=10,
        max_value=50,
        value=20,
        step=5
    ) / 100

    random_state = st.sidebar.number_input(
        "Random State",
        min_value=0,
        value=42,
        step=1
    )

    point_size = st.sidebar.slider(
        "Scatter Point Size",
        min_value=20,
        max_value=200,
        value=70
    )

    show_raw_summary = st.sidebar.checkbox("Show Full OLS Summary", value=False)

    # Validation
    if not features:
        st.warning("Please select at least one independent variable from the sidebar.")
        st.stop()

    # Data preparation
    work_df = df[features + [target]].dropna()

    if work_df.empty:
        st.error("No valid data available after removing missing values.")
        st.stop()

    X = work_df[features]
    y = work_df[target]

    # =====================================================
    # CORRELATION ANALYSIS
    # =====================================================
    st.subheader("Correlation Analysis")

    corr_matrix = work_df.corr()
    corr_target = corr_matrix[target].drop(target).sort_values(ascending=False)

    c1, c2 = st.columns([1, 1.3])

    with c1:
        st.markdown("#### Correlation with Target")
        st.dataframe(
            corr_target.to_frame("Pearson Correlation").style.format("{:.4f}"),
            use_container_width=True
        )

    with c2:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            linewidths=0.5,
            ax=ax
        )
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig)

    st.divider()

    # =====================================================
    # MODEL TRAINING
    # =====================================================
    st.subheader("Model Training and Performance")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=int(random_state)
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("R² Score", f"{r2:.4f}")
    m2.metric("MSE", f"{mse:.4f}")
    m3.metric("RMSE", f"{rmse:.4f}")
    m4.metric("MAE", f"{mae:.4f}")

    st.info(
        "Higher R² indicates better model fit. Lower MSE, RMSE, and MAE indicate smaller prediction errors."
    )

    # =====================================================
    # COEFFICIENTS
    # =====================================================
    st.subheader("Model Coefficients")

    coef_df = pd.DataFrame({
        "Variable": features,
        "Coefficient": model.coef_
    })

    coef_df.loc[len(coef_df)] = ["Intercept", model.intercept_]

    st.dataframe(
        coef_df.style.format({"Coefficient": "{:.6f}"}),
        use_container_width=True
    )

    # =====================================================
    # VISUALIZATION
    # =====================================================
    st.subheader("Actual vs Predicted Visualization")

    y_test_arr = y_test.to_numpy()
    y_pred_arr = np.asarray(y_pred)

    fig_sc, ax_sc = plt.subplots(figsize=(8, 6))

    ax_sc.scatter(
        y_test_arr,
        y_pred_arr,
        s=point_size,
        alpha=0.7,
        label="Prediction Points"
    )

    min_val = min(y_test_arr.min(), y_pred_arr.min())
    max_val = max(y_test_arr.max(), y_pred_arr.max())

    ax_sc.plot(
        [min_val, max_val],
        [min_val, max_val],
        linewidth=2,
        linestyle="--",
        label="Perfect Prediction Line"
    )

    m, c = np.polyfit(y_test_arr, y_pred_arr, 1)
    x_line = np.linspace(min_val, max_val, 200)
    y_line = m * x_line + c

    ax_sc.plot(
        x_line,
        y_line,
        linewidth=2,
        label=f"Best Fit Line: ŷ = {m:.3f}y + {c:.3f}"
    )

    ax_sc.set_xlabel("Actual Values")
    ax_sc.set_ylabel("Predicted Values")
    ax_sc.set_title("Actual vs Predicted Values")
    ax_sc.legend()
    ax_sc.grid(True, alpha=0.3)

    st.pyplot(fig_sc)

    # =====================================================
    # RESIDUAL ANALYSIS
    # =====================================================
    st.subheader("Residual Analysis")

    residuals = y_test_arr - y_pred_arr

    r1, r2_col = st.columns(2)

    with r1:
        fig_res, ax_res = plt.subplots(figsize=(7, 5))
        ax_res.scatter(y_pred_arr, residuals, alpha=0.7)
        ax_res.axhline(y=0, linestyle="--")
        ax_res.set_xlabel("Predicted Values")
        ax_res.set_ylabel("Residuals")
        ax_res.set_title("Residual Plot")
        ax_res.grid(True, alpha=0.3)
        st.pyplot(fig_res)

    with r2_col:
        fig_hist, ax_hist = plt.subplots(figsize=(7, 5))
        ax_hist.hist(residuals, bins=20, edgecolor="black")
        ax_hist.set_xlabel("Residuals")
        ax_hist.set_ylabel("Frequency")
        ax_hist.set_title("Residual Distribution")
        st.pyplot(fig_hist)

    # =====================================================
    # SPSS STYLE SUMMARY
    # =====================================================
    st.subheader("📋 SPSS-Style Model Summary")

    X_sm = sm.add_constant(X)
    ols = sm.OLS(y, X_sm).fit()

    model_summary = pd.DataFrame({
        "R": [np.sqrt(ols.rsquared)],
        "R Square": [ols.rsquared],
        "Adjusted R Square": [ols.rsquared_adj],
        "Std. Error of the Estimate": [np.sqrt(ols.mse_resid)],
        "N": [int(ols.nobs)]
    })

    st.dataframe(
        model_summary.style.format({
            "R": "{:.4f}",
            "R Square": "{:.4f}",
            "Adjusted R Square": "{:.4f}",
            "Std. Error of the Estimate": "{:.4f}",
            "N": "{:.0f}"
        }),
        use_container_width=True
    )

    if show_raw_summary:
        st.text(ols.summary())

    # =====================================================
    # REGRESSION EQUATION
    # =====================================================
    st.subheader("Regression Equation")

    equation = regression_equation(ols.params, features)

    st.code(equation, language="text")

    # =====================================================
    # PREDICTION SECTION
    # =====================================================
    st.subheader("Make New Prediction")

    st.markdown("Enter values for each predictor below.")

    input_data = {}

    pred_cols = st.columns(2)

    for i, f in enumerate(features):
        with pred_cols[i % 2]:
            input_data[f] = st.number_input(
                f"Input value for {f}",
                value=float(X[f].mean()),
                format="%.4f"
            )

    input_df = pd.DataFrame([input_data])

    st.markdown("#### Input Preview")
    st.dataframe(input_df, use_container_width=True)

    if st.button("Predict", use_container_width=True):
        prediction = model.predict(input_df)[0]

        st.success(f"Predicted value for **{target}** is: **{prediction:.4f}**")

    # =====================================================
    # DOWNLOAD RESULTS
    # =====================================================
    st.subheader("Download Prediction Results")

    results_df = X_test.copy()
    results_df["Actual"] = y_test.values
    results_df["Predicted"] = y_pred
    results_df["Residual"] = residuals

    csv = results_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Actual vs Predicted Results as CSV",
        data=csv,
        file_name="linear_regression_results.csv",
        mime="text/csv",
        use_container_width=True
    )

else:
    st.info("Please upload a CSV file from the sidebar to begin.")