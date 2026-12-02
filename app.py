
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error
# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Polynomial Regression | ML App",
    page_icon="📈",
    layout="wide",
)
uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)
# --------------------------------
# CUSTOM CSS
# --------------------------------





st.markdown(
    """
    <style>
    .stApp {
        background-color: #f5f7fb;
    }
    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #17365D;
        text-align: center;
    }
    .subtitle {
        color: #64748b;
        text-align: center;
        font-size: 16px;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------
# LOAD MODEL
# --------------------------------

MODEL_PATH = "Polynomial_regression_model.pkl"


@st.cache_resource
def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


try:
    loaded_obj = load_model(MODEL_PATH)

    if isinstance(loaded_obj, dict):
        model = loaded_obj.get("model", loaded_obj)
        poly = loaded_obj.get("poly")
        r2 = loaded_obj.get("r2")
        rmse = loaded_obj.get("rmse")
        accuracy = loaded_obj.get("accuracy")
        feature_names = loaded_obj.get("feature_names")
    else:
        model = loaded_obj
        poly = None
        r2 = None
        rmse = None
        accuracy = None
        raw_names = getattr(model, "feature_names_in_", None)
        feature_names = list(raw_names) if raw_names is not None else None

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# --------------------------------
# HEADER
# --------------------------------

st.markdown(
    '<div class="main-title">📈 Polynomial Regression Dashboard</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">Machine Learning Prediction & Model Performance</div>',
    unsafe_allow_html=True,
)

st.write("")

st.markdown("---")

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("⚙️ About Project")

st.sidebar.write(
    """
**Polynomial Regression**

This machine learning model predicts
continuous numerical values by learning
non-linear relationships between features.
"""
)

st.sidebar.markdown("---")

st.sidebar.subheader("Model Information")
st.sidebar.write("Algorithm: Polynomial Regression")
st.sidebar.write("Polynomial Degree: 2")
st.sidebar.write("Base Estimator: Linear Regression")
st.sidebar.write(f"Loaded Estimator: `{type(model).__name__}`")

# --------------------------------
# MODEL PERFORMANCE
# --------------------------------

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("R² Score", f"{r2:.4f}" if r2 is not None else "N/A")

with col2:
    st.metric("RMSE", f"{rmse:.4f}" if rmse is not None else "N/A")

with col3:
    st.metric(
        "R² Percentage",
        f"{accuracy * 100:.2f}%" if accuracy is not None else "N/A",
    )

st.caption(
    "R² measures how much variation in the target is explained "
    "by the model. It is not classification accuracy."
)

st.markdown("---")

# ----------------------------------
# LINEAR VS POLYNOMIAL REGRESSION
# ----------------------------------

st.subheader("📈 Linear vs Polynomial Regression Comparison")

if uploaded_file is not None:

    try:
        # Read the uploaded CSV file
        df = pd.read_csv(uploaded_file)

        st.write("### Dataset Preview")
        st.dataframe(df.head())

        # Keep only numerical columns
        numeric_df = df.select_dtypes(include=np.number).dropna()

        if len(numeric_df.columns) < 2:
            st.warning(
                "Your dataset must have at least two numerical columns "
                "to create a regression graph."
            )

        else:
            st.write("### Select Columns for Comparison")

            col1, col2 = st.columns(2)

            with col1:
                x_column = st.selectbox(
                    "Select Input Feature (X)",
                    numeric_df.columns,
                    key="graph_x"
                )

            with col2:
                y_options = [
                    column for column in numeric_df.columns
                    if column != x_column
                ]

                y_column = st.selectbox(
                    "Select Target Feature (Y)",
                    y_options,
                    key="graph_y"
                )

            # X = input feature; y = target value
            X = numeric_df[[x_column]]
            y = numeric_df[y_column]

            # ----------------------------------
            # TRAIN LINEAR REGRESSION MODEL
            # ----------------------------------

            linear_model = LinearRegression()
            linear_model.fit(X, y)

            linear_predictions = linear_model.predict(X)

            # ----------------------------------
            # TRAIN POLYNOMIAL REGRESSION MODEL
            # ----------------------------------

            poly_model = make_pipeline(
                PolynomialFeatures(degree=2),
                LinearRegression()
            )

            poly_model.fit(X, y)

            poly_predictions = poly_model.predict(X)

            # ----------------------------------
            # MODEL PERFORMANCE COMPARISON
            # ----------------------------------

            linear_r2 = r2_score(y, linear_predictions)
            poly_r2 = r2_score(y, poly_predictions)

            linear_rmse = np.sqrt(
                mean_squared_error(y, linear_predictions)
            )

            poly_rmse = np.sqrt(
                mean_squared_error(y, poly_predictions)
            )

            st.markdown("### 📊 Performance Comparison")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Linear Regression**")
                st.metric("R² Score", f"{linear_r2:.4f}")
                st.metric("RMSE", f"{linear_rmse:.4f}")

            with col2:
                st.markdown("**Polynomial Regression**")
                st.metric("R² Score", f"{poly_r2:.4f}")
                st.metric("RMSE", f"{poly_rmse:.4f}")

            # ----------------------------------
            # CREATE SMOOTH REGRESSION CURVES
            # ----------------------------------

            X_range = pd.DataFrame({
                x_column: np.linspace(
                    X[x_column].min(),
                    X[x_column].max(),
                    300
                )
            })

            linear_curve = linear_model.predict(X_range)
            poly_curve = poly_model.predict(X_range)

            # ----------------------------------
            # DRAW COMPARISON GRAPH
            # ----------------------------------

            fig = go.Figure()

            # Actual dataset points
            fig.add_trace(
                go.Scatter(
                    x=X[x_column],
                    y=y,
                    mode="markers",
                    name="Actual Data",
                    marker=dict(size=8)
                )
            )

            # Linear regression line
            fig.add_trace(
                go.Scatter(
                    x=X_range[x_column],
                    y=linear_curve,
                    mode="lines",
                    name="Linear Regression"
                )
            )

            # Polynomial regression curve
            fig.add_trace(
                go.Scatter(
                    x=X_range[x_column],
                    y=poly_curve,
                    mode="lines",
                    name="Polynomial Regression (Degree 2)"
                )
            )

            fig.update_layout(
                title="Linear vs Polynomial Regression",
                xaxis_title=x_column,
                yaxis_title=y_column,
                template="plotly_white",
                height=550,
                legend=dict(
                    orientation="h",
                    y=-0.2
                )
            )

            st.plotly_chart(fig, use_container_width=True)

            # ----------------------------------
            # MODEL CONCLUSION
            # ----------------------------------

            st.markdown("### 🏆 Model Analysis")

            if poly_r2 > linear_r2:
                st.success(
                    "Polynomial Regression has a higher R² score "
                    "on this dataset."
                )
            elif linear_r2 > poly_r2:
                st.success(
                    "Linear Regression has a higher R² score "
                    "on this dataset."
                )
            else:
                st.info("Both models have the same R² score.")

            st.caption(
                "Note: These performance scores are calculated on the "
                "same data used to train the models. They are training "
                "scores, not test-set accuracy."
            )

    except Exception as e:
        st.error(f"Graph generation error: {e}")

else:
    st.info(
        "Upload a CSV dataset from the sidebar to see the "
        "Linear vs Polynomial Regression comparison graph."
    )

st.markdown("---")

# --------------------------------
# PREDICTION SECTION
# --------------------------------

st.subheader("🔮 Make a Prediction")

st.write(
    "Enter the values of your input features below "
    "to generate a prediction."
)

if poly is not None and hasattr(poly, "n_features_in_"):
    number_of_features = int(poly.n_features_in_)
elif hasattr(model, "n_features_in_"):
    number_of_features = int(model.n_features_in_)
else:
    number_of_features = int(
        st.number_input("Number of input features", min_value=1, value=1, step=1)
    )

if not feature_names or len(feature_names) != number_of_features:
    feature_names = [f"Feature {i + 1}" for i in range(number_of_features)]

with st.form("prediction_form"):
    st.markdown("### Input Features")

    input_values = []
    columns = st.columns(2)

    for i, feature in enumerate(feature_names):
        with columns[i % 2]:
            value = st.number_input(
                f"{feature}",
                value=0.0,
                format="%.4f",
                key=f"feature_{i}",
            )
            input_values.append(value)

    submit = st.form_submit_button("🚀 Predict", use_container_width=True)

# --------------------------------
# MAKE PREDICTION
# --------------------------------

if submit:
    try:
        input_data = np.array(input_values, dtype=float).reshape(1, -1)
        input_df = pd.DataFrame(input_data, columns=feature_names)

        if poly is not None:
            model_input = poly.transform(input_df)
        elif hasattr(model, "feature_names_in_"):
            model_input = input_df
        else:
            model_input = input_data

        prediction = model.predict(model_input)
        pred_value = float(np.asarray(prediction).reshape(-1)[0])

        st.success("Prediction generated successfully!")

        st.markdown("### 🎯 Prediction Result")

        st.metric("Predicted Value", f"{pred_value:,.4f}")

        st.info(
            "The predicted value is generated using "
            "your trained model."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# --------------------------------
# FOOTER
# --------------------------------

# ----------------------------------
# REGRESSION GRAPH COMPARISON
# ----------------------------------


# ----------------------------------
# REGRESSION GRAPH COMPARISON
# ----------------------------------


st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">
    Built with Python, Scikit-learn and Streamlit
    <br>
    Polynomial Regression Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True,
)
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error