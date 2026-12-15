
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(r"C:\Users\ADMIN\Tourism_Experience_Analytics")
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"


# =====================================================
# 2. PREMIUM UI DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #081321 0%, #101F33 55%, #142B3B 100%);
    color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1 {
    color: #F8FAFC !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #5EEAD4 !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #CBD5E1;
}

section[data-testid="stSidebar"] {
    background: #0B1727;
    border-right: 1px solid #29445A;
}

section[data-testid="stSidebar"] h1 {
    color: #5EEAD4 !important;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172B40, #102236);
    border: 1px solid #29445A;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.18);
}

div[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

div[data-testid="stMetricValue"] {
    color: #5EEAD4 !important;
    font-weight: 800;
}

.stButton > button {
    background: linear-gradient(90deg, #0D9488, #14B8A6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.3rem;
    font-weight: 700;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0F766E, #0D9488);
    color: white;
    border: none;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #172B40;
    border-color: #29445A;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #29445A;
    border-radius: 12px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #29445A;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 12px;
}

.insight-card {
    background: linear-gradient(145deg, #172B40, #102236);
    border: 1px solid #29445A;
    padding: 20px;
    border-radius: 14px;
    min-height: 125px;
    margin-bottom: 12px;
}

.insight-card h4 {
    color: #5EEAD4;
    margin: 0 0 10px 0;
}

.insight-card p {
    color: #CBD5E1;
    margin: 0;
    font-size: 14px;
}

.summary-card {
    background: linear-gradient(110deg, #123044, #172B40);
    border-left: 4px solid #5EEAD4;
    padding: 22px;
    border-radius: 12px;
    margin-bottom: 18px;
}

.summary-card p {
    color: #CBD5E1;
    line-height: 1.7;
    margin-bottom: 0;
}

.recommendation-card {
    background: linear-gradient(145deg, #172B40, #102236);
    border: 1px solid #29445A;
    padding: 18px;
    border-radius: 14px;
    margin-bottom: 12px;
}

.recommendation-card h4 {
    color: #5EEAD4;
    margin-top: 0;
}

.recommendation-card p {
    color: #CBD5E1;
    font-size: 14px;
    margin-bottom: 0;
}

.small-caption {
    color: #94A3B8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD DATA AND MODELS
# =====================================================

@st.cache_data
def load_data():

    tourism = pd.read_csv(DATA_DIR / "Tourism_Master_Dataset.csv")
    attractions = pd.read_csv(DATA_DIR / "Attractions.csv")

    user_item = joblib.load(MODEL_DIR / "user_item_matrix.pkl")
    similarity = joblib.load(MODEL_DIR / "item_similarity.pkl")
    attraction_names = joblib.load(MODEL_DIR / "attraction_names.pkl")

    return tourism, attractions, user_item, similarity, attraction_names


@st.cache_resource
def load_models():

    rating_model = joblib.load(MODEL_DIR / "rating_model.pkl")
    visit_model = joblib.load(MODEL_DIR / "visit_mode_model.pkl")

    return rating_model, visit_model


try:

    tourism, attractions, user_item, similarity, attraction_names = load_data()
    rating_model, visit_model = load_models()

except Exception as e:

    st.error(f"Unable to load project files: {e}")
    st.info(
        "Check that the data and models folders are inside "
        "C:\\Users\\ADMIN\\Tourism_Experience_Analytics"
    )
    st.stop()


# =====================================================
# 4. PREPARE SHARED DATA
# =====================================================

attraction_options = (
    tourism[['AttractionId', 'Attraction']]
    .dropna()
    .drop_duplicates()
    .sort_values('Attraction')
    .reset_index(drop=True)
)

attraction_lookup = (
    attractions.drop_duplicates('AttractionId')
    .set_index('AttractionId')
)

visit_modes = sorted(tourism['VisitModeName'].dropna().unique())


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def insight_card(title, description):

    st.markdown(
        f"""
        <div class="insight-card">
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def recommendation_card(title, description):

    st.markdown(
        f"""
        <div class="recommendation-card">
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🌍 TOURISM")
st.sidebar.markdown("### EXPERIENCE ANALYTICS")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Tourism Dashboard",
        "Rating Prediction",
        "Visit Mode Prediction",
        "Attraction Recommendations"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### PROJECT OVERVIEW")
st.sidebar.caption("Tourism Analytics")
st.sidebar.caption("Data Analysis | Machine Learning")
st.sidebar.caption("2013 – 2022")

st.sidebar.markdown("---")

st.sidebar.markdown(
    "<p class='small-caption'>Explore tourism patterns. "
    "Understand visitor behaviour. Discover destinations.</p>",
    unsafe_allow_html=True
)


# =====================================================
# 7. TOURISM DASHBOARD
# =====================================================

if page == "Tourism Dashboard":

    st.title("Tourism Experience Analytics")

    st.markdown(
        "A data-driven view of visitor behaviour, attraction preferences "
        "and tourism experiences."
    )

    st.markdown("---")

    # -------------------------------------------------
    # EXECUTIVE SUMMARY
    # -------------------------------------------------

    st.markdown("## Executive Summary")

    total_transactions = len(tourism)
    total_users = tourism['UserId'].nunique()
    total_attractions = tourism['AttractionId'].nunique()
    average_rating = tourism['Rating'].mean()

    st.markdown(
        f"""
        <div class="summary-card">
            <p>
            This project analyses <b>{total_transactions:,} tourism transactions</b>
            from <b>{total_users:,} unique visitors</b> across the available
            2013–2022 period. The dataset records an overall average visitor
            rating of <b>{average_rating:.2f} out of 5</b>, with
            <b>{total_attractions} attractions</b> represented in transaction
            history. The analysis explores tourism trends, visitor preferences,
            rating patterns and personalized attraction recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------------------------
    # FILTERS
    # -------------------------------------------------

    st.markdown("### Explore the Data")

    col1, col2 = st.columns(2)

    with col1:

        selected_years = st.multiselect(
            "Select Visit Year",
            sorted(tourism['VisitYear'].dropna().unique()),
            default=sorted(tourism['VisitYear'].dropna().unique())
        )

    with col2:

        selected_modes = st.multiselect(
            "Select Visit Mode",
            visit_modes,
            default=visit_modes
        )

    filtered_data = tourism[
        tourism['VisitYear'].isin(selected_years) &
        tourism['VisitModeName'].isin(selected_modes)
    ]

    st.markdown("---")

    # -------------------------------------------------
    # KPI CARDS
    # -------------------------------------------------

    st.markdown("### Key Performance Indicators")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Transactions",
        f"{len(filtered_data):,}"
    )

    c2.metric(
        "Unique Visitors",
        f"{filtered_data['UserId'].nunique():,}"
    )

    c3.metric(
        "Average Rating",
        f"{filtered_data['Rating'].mean():.2f} / 5"
        if not filtered_data.empty else "N/A"
    )

    c4.metric(
        "Attractions Visited",
        f"{filtered_data['AttractionId'].nunique():,}"
    )

    # -------------------------------------------------
    # CHARTS
    # -------------------------------------------------

    st.markdown("---")
    st.markdown("## Tourism Trends")

    left, right = st.columns(2)

    with left:

        st.markdown("#### Year-wise Transactions")

        year_data = (
            filtered_data.groupby('VisitYear')
            .size()
            .sort_index()
        )

        st.line_chart(year_data)

    with right:

        st.markdown("#### Rating Distribution")

        rating_data = (
            filtered_data['Rating']
            .value_counts()
            .sort_index()
        )

        st.bar_chart(rating_data)

    st.markdown("---")
    st.markdown("## Visitor Behaviour")

    left, right = st.columns(2)

    with left:

        st.markdown("#### Visit Mode Distribution")

        mode_data = filtered_data['VisitModeName'].value_counts()

        st.bar_chart(mode_data)

    with right:

        st.markdown("#### Top 10 Attractions")

        top_attractions = (
            filtered_data['Attraction']
            .value_counts()
            .head(10)
            .sort_values()
        )

        st.bar_chart(top_attractions)

    st.markdown("---")
    st.markdown("## Geographic Analysis")

    country_data = (
        filtered_data['CountryName']
        .value_counts()
        .head(10)
        .sort_values()
    )

    st.markdown("#### Top 10 Countries")
    st.bar_chart(country_data)

    # -------------------------------------------------
    # DYNAMIC KEY INSIGHTS
    # -------------------------------------------------

    st.markdown("---")
    st.markdown("## Key Business Insights")

    if not filtered_data.empty:

        mode_counts = filtered_data['VisitModeName'].value_counts()
        attraction_counts = filtered_data['Attraction'].value_counts()
        year_counts = filtered_data.groupby('VisitYear').size()
        country_counts = filtered_data['CountryName'].value_counts()

        popular_mode = mode_counts.index[0]
        popular_mode_count = mode_counts.iloc[0]

        popular_attraction = attraction_counts.index[0]
        popular_attraction_count = attraction_counts.iloc[0]

        highest_year = year_counts.idxmax()
        highest_year_count = year_counts.max()

        popular_country = country_counts.index[0]
        popular_country_count = country_counts.iloc[0]

        insight_col1, insight_col2 = st.columns(2)

        with insight_col1:

            insight_card(
                "Most Popular Visit Mode",
                f"{popular_mode} is the leading visitor category, "
                f"with {popular_mode_count:,} transactions in the selected data."
            )

            insight_card(
                "Most Visited Attraction",
                f"{popular_attraction} recorded the highest number of visits, "
                f"with {popular_attraction_count:,} transactions."
            )

        with insight_col2:

            insight_card(
                "Peak Tourism Year",
                f"{highest_year} recorded the highest transaction volume "
                f"with {highest_year_count:,} transactions."
            )

            insight_card(
                "Leading Visitor Country",
                f"{popular_country} contributed the highest number of "
                f"transactions ({popular_country_count:,})."
            )

    else:

        st.info("No records available for the selected filters.")

    # -------------------------------------------------
    # BUSINESS RECOMMENDATIONS
    # -------------------------------------------------

    st.markdown("---")
    st.markdown("## Business Recommendations")

    if not filtered_data.empty:

        mode_counts = filtered_data['VisitModeName'].value_counts()
        attraction_counts = filtered_data['Attraction'].value_counts()

        popular_mode = mode_counts.index[0]
        popular_attraction = attraction_counts.index[0]

        low_rated = (
            filtered_data.groupby('Attraction')['Rating']
            .agg(['mean', 'count'])
        )

        low_rated = low_rated[low_rated['count'] >= 5]

        if not low_rated.empty:

            lowest_attraction = low_rated['mean'].idxmin()
            lowest_rating = low_rated.loc[lowest_attraction, 'mean']

        else:

            lowest_attraction = None
            lowest_rating = None

        recommendation_card(
            "01 | Targeted Marketing",
            f"Design campaigns for the {popular_mode} visitor segment, "
            "which has the highest transaction volume in the selected data."
        )

        recommendation_card(
            "02 | Destination Promotion",
            f"Use {popular_attraction} as a reference for understanding "
            "popular destination preferences and planning attraction promotions."
        )

        if lowest_attraction is not None:

            recommendation_card(
                "03 | Visitor Experience Improvement",
                f"Investigate {lowest_attraction}, which has the lowest average "
                f"rating ({lowest_rating:.2f}/5) among attractions with at least "
                "five recorded transactions. Review visitor feedback before "
                "deciding on improvements."
            )

        recommendation_card(
            "04 | Personalized Recommendations",
            "Use the collaborative filtering system to suggest attractions "
            "based on historical visitor ratings and similarities between attractions."
        )

    else:

        st.info("Select at least one year and one visit mode to see recommendations.")

    # -------------------------------------------------
    # MODEL PERFORMANCE
    # -------------------------------------------------

    st.markdown("---")
    st.markdown("## Machine Learning Model Performance")

    st.markdown("#### Rating Prediction – Regression")

    m1, m2 = st.columns(2)

    m1.metric("R² Score", "0.052")
    m2.metric("RMSE", "0.945")

    st.caption(
        "The low R² indicates that the current features explain only a small "
        "part of the variation in visitor ratings. Predictions should be "
        "treated as estimates, not precise outcomes."
    )

    st.markdown("#### Visit Mode Prediction – Classification")

    m3, m4 = st.columns(2)

    m3.metric("Accuracy", "46.8%")
    m4.metric("Weighted F1 Score", "0.41")

    st.caption(
        "The classifier has limited predictive performance. Class imbalance "
        "and overlapping visitor behaviour may affect its predictions."
    )

    st.markdown("#### Attraction Recommendation System")

    m5, m6 = st.columns(2)

    m5.metric("Recommendation Method", "Item-item CF")
    m6.metric("Attractions with History", "30")

    st.caption(
        "Collaborative filtering uses historical user-attraction ratings. "
        "Recommendations are currently limited to the 30 attractions "
        "with transaction history."
    )

    # -------------------------------------------------
    # DATA EXPLORER
    # -------------------------------------------------

    st.markdown("---")
    st.markdown("## Tourism Data Explorer")

    st.dataframe(
        filtered_data.head(100),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 8. RATING PREDICTION
# =====================================================

elif page == "Rating Prediction":

    st.title("Attraction Rating Prediction")

    st.markdown(
        "Predict an expected attraction rating based on "
        "visit details and attraction information."
    )

    st.markdown("---")
    st.markdown("### Enter Visit Details")

    selected_attraction = st.selectbox(
        "Choose an Attraction",
        attraction_options['Attraction'].tolist(),
        key="rating_attraction"
    )

    attraction_id = int(
        attraction_options.loc[
            attraction_options['Attraction'] == selected_attraction,
            'AttractionId'
        ].iloc[0]
    )

    attraction_type = attraction_lookup.loc[
        attraction_id, 'AttractionTypeClean'
    ]

    col1, col2 = st.columns(2)

    with col1:

        year = st.selectbox(
            "Visit Year",
            list(range(2013, 2023)),
            index=9
        )

    with col2:

        month = st.selectbox(
            "Visit Month",
            list(range(1, 13))
        )

    selected_mode = st.selectbox(
        "Visit Mode",
        visit_modes
    )

    st.markdown("---")

    if st.button("Predict Attraction Rating", use_container_width=True):

        input_data = pd.DataFrame([{
            'VisitYear': year,
            'VisitMonth': month,
            'VisitModeName': selected_mode,
            'AttractionId': attraction_id,
            'AttractionTypeClean': attraction_type
        }])

        try:

            prediction = rating_model.predict(input_data)[0]

            prediction = np.clip(prediction, 1, 5)

            st.markdown("### Prediction Result")

            st.metric(
                "Predicted Rating",
                f"{prediction:.2f} / 5"
            )

            st.caption(
                "This is a machine learning estimate, not a guaranteed visitor rating."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# =====================================================
# 9. VISIT MODE PREDICTION
# =====================================================

elif page == "Visit Mode Prediction":

    st.title("Visitor Mode Prediction")

    st.markdown(
        "Identify the likely visitor category based on "
        "the selected attraction and visit period."
    )

    st.markdown("---")
    st.markdown("### Enter Visit Details")

    selected_attraction = st.selectbox(
        "Choose an Attraction",
        attraction_options['Attraction'].tolist(),
        key="mode_attraction"
    )

    attraction_id = int(
        attraction_options.loc[
            attraction_options['Attraction'] == selected_attraction,
            'AttractionId'
        ].iloc[0]
    )

    attraction_type = attraction_lookup.loc[
        attraction_id, 'AttractionTypeClean'
    ]

    col1, col2 = st.columns(2)

    with col1:

        year = st.selectbox(
            "Visit Year",
            list(range(2013, 2023)),
            index=9
        )

    with col2:

        month = st.selectbox(
            "Visit Month",
            list(range(1, 13))
        )

    st.markdown("---")

    if st.button("Predict Visitor Mode", use_container_width=True):

        input_data = pd.DataFrame([{
            'VisitYear': year,
            'VisitMonth': month,
            'AttractionId': attraction_id,
            'AttractionTypeClean': attraction_type
        }])

        try:

            prediction = visit_model.predict(input_data)[0]

            st.markdown("### Prediction Result")

            st.success(f"Likely Visitor Category: {prediction}")

            st.caption(
                "Prediction is based on patterns learned from historical transactions."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# =====================================================
# 10. ATTRACTION RECOMMENDATIONS
# =====================================================

elif page == "Attraction Recommendations":

    st.title("Personalized Attraction Recommendations")

    st.markdown(
        "Discover attractions based on historical visitor ratings "
        "and similarities between destinations."
    )

    st.markdown("---")
    st.markdown("### Find Your Recommendations")

    user_id = st.number_input(
        "Enter User ID",
        min_value=int(user_item.index.min()),
        max_value=int(user_item.index.max()),
        value=int(user_item.index[0]),
        step=1
    )

    top_n = st.slider(
        "Number of Recommendations",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Discover Attractions", use_container_width=True):

        if user_id not in user_item.index:

            st.warning(
                "This user ID is not available in the transaction history."
            )

        else:

            try:

                user_ratings = user_item.loc[user_id]

                visited = user_ratings[user_ratings > 0].index

                # Item-item similarity scoring
                scores = similarity.dot(user_ratings)

                similarity_totals = similarity.loc[:, visited].sum(axis=1)

                scores = scores / similarity_totals.replace(0, np.nan)

                # Remove attractions already visited
                scores = scores.drop(
                    index=visited,
                    errors='ignore'
                )

                recommendations = scores.dropna().nlargest(top_n)

                if recommendations.empty:

                    st.info(
                        "No new recommendations available for this user."
                    )

                else:

                    st.markdown("### Recommended Attractions")

                    st.success(
                        f"Found {len(recommendations)} recommendations "
                        f"for User {user_id}."
                    )

                    for rank, (attraction_id, score) in enumerate(
                        recommendations.items(), start=1
                    ):

                        attraction_name = attraction_names.get(
                            attraction_id,
                            "Unknown Attraction"
                        )

                        with st.container(border=True):

                            col1, col2 = st.columns([4, 1])

                            with col1:

                                st.markdown(
                                    f"### {rank}. {attraction_name}"
                                )

                                st.caption(
                                    f"Attraction ID: {attraction_id}"
                                )

                            with col2:

                                st.metric(
                                    "Recommendation Score",
                                    f"{score:.2f}"
                                )

            except Exception as e:

                st.error(f"Recommendation generation failed: {e}")


# =====================================================
# 11. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <h3 style="color:#5EEAD4;">TOURISM EXPERIENCE ANALYTICS</h3>
        <p style="color:#94A3B8;">
        Data Analytics | Machine Learning | Recommendation System
        </p>
        <p style="color:#64748B; font-size:12px;">
        Exploring tourism patterns through data-driven insights.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
