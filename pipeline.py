import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.feature_selection import mutual_info_regression

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AQI Predictor ML Pipeline", layout="wide")

st.title("🌍 AQI Predictor: End-to-End ML Pipeline")
st.markdown("---")

# ---------------- SIDEBAR ----------------
st.sidebar.header("Step 1: Problem Definition")
problem_type = st.sidebar.selectbox("Select Problem Type", ["Regression"])

# ---------------- SESSION STATE ----------------
if "df" not in st.session_state:
    st.session_state.df = None
if "target_col" not in st.session_state:
    st.session_state.target_col = None

# ---------------- TABS ----------------
tabs = st.tabs([
    "📥 Data Input",
    "🔍 EDA",
    "🛠 Data Engineering",
    "🎯 Feature Selection",
    "📊 Model Training"
])

# ==================================================
# TAB 1 : DATA INPUT
# ==================================================
with tabs[0]:
    st.header("1. Upload AQI Dataset")

    uploaded_file = st.file_uploader("Upload CSV File", type="csv")

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df

            st.write("### Dataset Preview")
            st.dataframe(df.head())

            target_col = st.selectbox(
                "Select Target Column (AQI)",
                df.columns.tolist(),
                index=df.columns.get_loc("AQI") if "AQI" in df.columns else 0
            )

            st.session_state.target_col = target_col

            # PCA Visualization
            st.subheader("PCA Visualization")

            numeric_df = df.select_dtypes(include=np.number).dropna()

            if numeric_df.shape[1] >= 2:
                features = st.multiselect(
                    "Select Features",
                    numeric_df.columns.tolist(),
                    default=numeric_df.columns[:2]
                )

                if len(features) >= 2:
                    scaled = StandardScaler().fit_transform(numeric_df[features])

                    pca = PCA(n_components=2)
                    components = pca.fit_transform(scaled)

                    fig = px.scatter(
                        x=components[:, 0],
                        y=components[:, 1],
                        labels={"x": "PC1", "y": "PC2"},
                        title="PCA Plot"
                    )

                    st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(e)

# ==================================================
# TAB 2 : EDA
# ==================================================
with tabs[1]:
    st.header("2. Exploratory Data Analysis")

    if st.session_state.df is not None:

        df = st.session_state.df

        numeric_df = df.select_dtypes(include=np.number)

        if numeric_df.shape[1] >= 2:
            corr = numeric_df.corr()

            fig = px.imshow(
                corr,
                text_auto=True,
                title="Correlation Matrix"
            )

            st.plotly_chart(fig, use_container_width=True)

        if st.session_state.target_col:
            fig2 = px.histogram(
                df,
                x=st.session_state.target_col,
                title=f"{st.session_state.target_col} Distribution"
            )

            st.plotly_chart(fig2, use_container_width=True)

# ==================================================
# TAB 3 : DATA ENGINEERING
# ==================================================
with tabs[2]:
    st.header("3. Missing Values + Outlier Removal")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        st.write("Shape:", df.shape)

        method = st.selectbox("Imputation Method", ["Mean", "Median"])

        if st.button("Apply Imputation"):
            numeric_cols = df.select_dtypes(include=np.number).columns

            for col in numeric_cols:
                if method == "Mean":
                    df[col] = df[col].fillna(df[col].mean())
                else:
                    df[col] = df[col].fillna(df[col].median())

            st.session_state.df = df
            st.success("Missing Values Handled")

        if st.button("Remove Outliers"):
            numeric = df.select_dtypes(include=np.number).dropna()

            iso = IsolationForest(contamination=0.1, random_state=42)
            preds = iso.fit_predict(numeric)

            mask = preds == 1
            df = df.loc[numeric.index[mask]]

            st.session_state.df = df

            st.success(f"New Shape: {df.shape}")

# ==================================================
# TAB 4 : FEATURE SELECTION
# ==================================================
with tabs[3]:
    st.header("4. Feature Importance")

    if st.session_state.df is not None:

        df = st.session_state.df
        target = st.session_state.target_col

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

        if target in numeric_cols:

            feature_cols = [c for c in numeric_cols if c != target]

            clean = df[feature_cols + [target]].dropna()

            X = clean[feature_cols]
            y = clean[target]

            scores = mutual_info_regression(X, y)

            importance = pd.DataFrame({
                "Feature": feature_cols,
                "Score": scores
            }).sort_values("Score", ascending=False)

            fig = px.bar(
                importance,
                x="Feature",
                y="Score",
                title="Feature Importance"
            )

            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(importance)

# ==================================================
# TAB 5 : MODEL TRAINING
# ==================================================
with tabs[4]:
    st.header("5. Train AQI Prediction Model")

    if st.session_state.df is not None:

        df = st.session_state.df
        target = st.session_state.target_col

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

        feature_cols = [c for c in numeric_cols if c != target]

        clean = df[feature_cols + [target]].dropna()

        X = clean[feature_cols]
        y = clean[target]

        model_choice = st.selectbox(
            "Select Model",
            ["Linear Regression", "Random Forest", "SVM"]
        )

        if st.button("Train Model"):

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            if model_choice == "Linear Regression":
                model = LinearRegression()

            elif model_choice == "Random Forest":
                model = RandomForestRegressor(random_state=42)

            else:
                model = SVR()

            model.fit(X_train, y_train)

            score = model.score(X_test, y_test)

            cv = cross_val_score(model, X, y, cv=5)

            c1, c2, c3 = st.columns(3)

            c1.metric("R² Score", round(score, 4))
            c2.metric("CV Mean", round(cv.mean(), 4))
            c3.metric("CV Std", round(cv.std(), 4))

            fig = px.bar(
                x=[f"Fold {i+1}" for i in range(5)],
                y=cv,
                title="Cross Validation Scores"
            )

            st.plotly_chart(fig, use_container_width=True)

            if model_choice == "Random Forest":
                fi = pd.DataFrame({
                    "Feature": feature_cols,
                    "Importance": model.feature_importances_
                }).sort_values("Importance", ascending=False)

                fig2 = px.bar(
                    fi,
                    x="Feature",
                    y="Importance",
                    title="Feature Importance"
                )

                st.plotly_chart(fig2, use_container_width=True)