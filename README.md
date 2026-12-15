# Tourism Experience Analytics: Classification, Prediction & Recommendation System

## Project Overview

Tourism Experience Analytics is a data analytics and machine learning project designed to explore visitor behaviour, understand attraction preferences, predict visitor ratings, classify visit modes, and generate personalized attraction recommendations.

The project combines data preprocessing, exploratory data analysis, machine learning, and an interactive Streamlit application to transform tourism transaction data into meaningful insights.

## Business Objectives

- Analyse tourism trends across different years and months.
- Understand visitor preferences and travel patterns.
- Identify popular attractions and visitor segments.
- Predict attraction ratings using regression.
- Predict visitor travel modes using classification.
- Recommend attractions based on historical visitor ratings.

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Streamlit charts
- **Machine Learning:** Scikit-learn
- **Recommendation System:** Collaborative Filtering, Cosine Similarity
- **Model Persistence:** Joblib
- **Application:** Streamlit
- **Development Environment:** Jupyter Notebook

## Dataset

The project uses nine interconnected datasets containing information about:

- Users
- Tourism transactions
- Attractions
- Cities
- Countries
- Regions
- Continents
- Visit modes
- Attraction types

### Dataset Summary

| Metric | Value |
|---|---:|
| Total Transactions | 52,930 |
| Unique Users | 33,530 |
| Attraction Catalogue | 1,698 |
| Attractions with Transaction History | 30 |
| Average Visitor Rating | 4.16 / 5 |
| Visit Year Range | 2013–2022 |

## Data Cleaning and Preprocessing

The following activities were performed:

- Checked missing values and duplicate records.
- Validated primary keys and foreign key relationships.
- Handled missing city information without removing valid transactions.
- Standardized attraction type categories.
- Merged related datasets to create a master tourism dataset.
- Validated rating, visit month, and visit year values.

## Exploratory Data Analysis

The analysis explored:

- Year-wise tourism transactions.
- Monthly visitor trends.
- Visit mode distribution.
- Visitor rating distribution.
- Most visited attractions.
- Visitor distribution by continent and country.
- Average ratings by attraction type and visit mode.
- Transaction patterns across attraction categories.

## Machine Learning Models

### 1. Attraction Rating Prediction – Regression

**Objective:** Predict visitor ratings on a scale of 1 to 5.

Features include:
- Visit Year
- Visit Month
- Visit Mode
- Attraction ID
- Attraction Type

**Model:** Random Forest Regressor

| Evaluation Metric | Result |
|---|---:|
| MAE | 0.736 |
| MSE | 0.893 |
| RMSE | 0.945 |
| R² Score | 0.052 |

**Interpretation:** The model currently has limited explanatory power. Further feature engineering and additional relevant data may improve performance.

### 2. Visit Mode Prediction – Classification

**Objective:** Predict the likely visitor category.

Categories:
- Business
- Couples
- Family
- Friends
- Solo

**Model:** Random Forest Classifier

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 46.8% |
| Weighted F1 Score | 0.41 |

**Interpretation:** The model shows limited predictive performance, partly due to class imbalance and overlapping visitor behaviour.

### 3. Attraction Recommendation System

**Method:** Item-item Collaborative Filtering using cosine similarity.

The recommendation system:
- Builds a user-attraction rating matrix.
- Calculates similarities between attractions.
- Identifies attractions already visited by a user.
- Suggests other attractions based on historical rating patterns.

**Limitation:** Recommendations currently cover only 30 attractions with transaction history, rather than the complete catalogue of 1,698 attractions.

## Streamlit Application

The interactive application contains four sections:

1. **Tourism Dashboard** – KPIs, tourism trends, business insights, and recommendations.
2. **Rating Prediction** – Predicts expected attraction ratings.
3. **Visit Mode Prediction** – Predicts likely visitor categories.
4. **Attraction Recommendations** – Generates personalized attraction suggestions for existing users.

## Project Structure

```text
Tourism-Experience-Analytics/
│
├── app.py
├── requirements.txt
│
├── data/
│   ├── Attractions.csv
│   └── Tourism_Master_Dataset.csv
│
└── models/
    ├── attraction_names.pkl
    ├── item_similarity.pkl
    ├── rating_model_compressed.pkl
    ├── visit_mode_model_compressed.pkl
    └── user_item_matrix.pkl
```

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Tourism-Experience-Analytics.git
```

Navigate to the project folder:

```bash
cd Tourism-Experience-Analytics
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Key Learnings

- Working with multiple interconnected datasets.
- Data cleaning, validation, and preprocessing.
- Exploratory data analysis and visualization.
- Building regression and classification pipelines.
- Implementing collaborative filtering.
- Deploying machine learning models through Streamlit.

## Future Improvements

- Improve prediction performance through feature engineering.
- Explore additional recommendation techniques.
- Expand attraction interaction coverage.
- Incorporate more visitor and attraction attributes.
- Enhance model evaluation and recommendation quality.

---

**Project Domain:** Tourism Analytics

**Developed using:** Python, Machine Learning, Data Analytics and Streamlit.
