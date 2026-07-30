# ==========================================================
# Advanced House Price Prediction using Machine Learning
# Streamlit Application
# Part 1A - Imports, Page Configuration & Model Loading
# ==========================================================

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# Page Configuration
# ----------------------------------------------------------

st.set_page_config(
    page_title="🏠 Advanced House Price Prediction AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------
# Project Paths
# ----------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "house_price_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
DATASET_PATH = BASE_DIR / "house_price_dataset.csv"

ASSETS_DIR = BASE_DIR / "assets"
BACKGROUND_IMAGE = ASSETS_DIR / "background.jpg"
LOGO_IMAGE = ASSETS_DIR / "logo.png"

# ----------------------------------------------------------
# Session State
# ----------------------------------------------------------

DEFAULT_SESSION = {
    "prediction_done": False,
    "predicted_price": 0.0,
    "price_category": "",
    "roi": 0.0,
    "emi": 0.0,
}

for key, value in DEFAULT_SESSION.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ----------------------------------------------------------
# Cached Loaders
# ----------------------------------------------------------

@st.cache_resource
def load_model():
    """Load trained ML model."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


@st.cache_resource
def load_scaler():
    """Load feature scaler (optional)."""
    if SCALER_PATH.exists():
        return joblib.load(SCALER_PATH)
    return None


@st.cache_data
def load_dataset():
    """Load dataset for charts and statistics."""
    if DATASET_PATH.exists():
        return pd.read_csv(DATASET_PATH)
    return pd.DataFrame()

# ----------------------------------------------------------
# Load Resources
# ----------------------------------------------------------

model = load_model()
scaler = load_scaler()
dataset = load_dataset()

# ----------------------------------------------------------
# Status Messages
# ----------------------------------------------------------

if model is None:
    st.warning(
        "⚠️ Trained model not found.\n\n"
        "Run `train_model.py` to generate `house_price_model.pkl`."
    )

if dataset.empty:
    st.info(
        "ℹ️ Dataset not found.\n\n"
        "Run `dataset.py` to generate `house_price_dataset.csv`."
    )

# ----------------------------------------------------------
# Common Dropdown Values
# ----------------------------------------------------------

PROPERTY_TYPES = [
    "Apartment",
    "Independent House",
    "Villa",
    "Duplex",
    "Penthouse",
    "Studio Apartment",
    "Farm House",
    "Row House",
]

CITIES = [
    "Hyderabad",
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Chennai",
    "Pune",
    "Ahmedabad",
    "Kolkata",
    "Jaipur",
    "Lucknow",
]

FURNISHING = [
    "Unfurnished",
    "Semi-Furnished",
    "Fully Furnished",
]

QUALITY = [
    "Low",
    "Standard",
    "Premium",
    "Luxury",
]

CONDITION = [
    "Poor",
    "Average",
    "Good",
    "Excellent",
    "Luxury",
]

# ----------------------------------------------------------
# Header
# ----------------------------------------------------------

st.title("🏠 Advanced House Price Prediction using Machine Learning")
st.caption(
    "Predict residential property prices using a trained machine learning model."
)

st.divider()

# ==========================================================
# Part 1B-1
# Professional CSS Theme
# Global Theme • Typography • Sidebar • Cards
# ==========================================================

CUSTOM_CSS = """
<style>

/* ---------------------------------------------------------
   Google Font
--------------------------------------------------------- */

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"]{
    font-family:'Poppins',sans-serif;
}

/* ---------------------------------------------------------
   Main Background
--------------------------------------------------------- */

.stApp{

    background:linear-gradient(
        135deg,
        #0F172A,
        #111827,
        #1E293B,
        #0F172A
    );

    color:white;

}

/* ---------------------------------------------------------
   Hide Streamlit Branding
--------------------------------------------------------- */

#MainMenu{
    visibility:hidden;
}

footer{
    visibility:hidden;
}

header{
    visibility:hidden;
}

/* ---------------------------------------------------------
   Sidebar
--------------------------------------------------------- */

section[data-testid="stSidebar"]{

    background:#111827;

    border-right:1px solid rgba(255,255,255,.08);

    padding-top:10px;

}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] label{

    color:white;

}

section[data-testid="stSidebar"]{

    width:320px;

}

/* ---------------------------------------------------------
   Typography
--------------------------------------------------------- */

h1{

    font-size:42px;

    font-weight:700;

    color:white;

}

h2{

    color:#60A5FA;

    font-weight:600;

}

h3{

    color:#F8FAFC;

    font-weight:600;

}

h4{

    color:#E2E8F0;

}

p{

    color:#CBD5E1;

    line-height:1.7;

}

/* ---------------------------------------------------------
   Glass Card
--------------------------------------------------------- */

.glass-card{

    background:rgba(255,255,255,.08);

    backdrop-filter:blur(16px);

    border-radius:18px;

    border:1px solid rgba(255,255,255,.12);

    padding:22px;

    margin-bottom:20px;

    box-shadow:0 8px 25px rgba(0,0,0,.35);

}

/* ---------------------------------------------------------
   Information Card
--------------------------------------------------------- */

.info-card{

    background:linear-gradient(
        135deg,
        #2563EB,
        #4F46E5
    );

    color:white;

    border-radius:18px;

    padding:20px;

    box-shadow:0 8px 25px rgba(0,0,0,.30);

    margin-bottom:20px;

}

/* ---------------------------------------------------------
   Success Card
--------------------------------------------------------- */

.success-card{

    background:linear-gradient(
        135deg,
        #059669,
        #10B981
    );

    color:white;

    border-radius:18px;

    padding:20px;

    margin-bottom:20px;

}

/* ---------------------------------------------------------
   Warning Card
--------------------------------------------------------- */

.warning-card{

    background:linear-gradient(
        135deg,
        #D97706,
        #F59E0B
    );

    color:white;

    border-radius:18px;

    padding:20px;

    margin-bottom:20px;

}

/* ---------------------------------------------------------
   Danger Card
--------------------------------------------------------- */

.danger-card{

    background:linear-gradient(
        135deg,
        #DC2626,
        #EF4444
    );

    color:white;

    border-radius:18px;

    padding:20px;

    margin-bottom:20px;

}

/* ---------------------------------------------------------
   Section Title
--------------------------------------------------------- */

.section-title{

    font-size:26px;

    font-weight:700;

    color:#F8FAFC;

    margin-bottom:12px;

}

/* ---------------------------------------------------------
   Divider
--------------------------------------------------------- */

hr{

    border:none;

    height:1px;

    background:rgba(255,255,255,.10);

    margin-top:20px;

    margin-bottom:20px;

}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================================
# Part 1B-2
# Buttons • Inputs • Metrics • Tables • Charts • Responsive
# ==========================================================

CUSTOM_CSS += """
<style>

/* ==========================================
   Buttons
========================================== */

.stButton > button{

    width:100%;

    height:52px;

    border:none;

    border-radius:14px;

    font-size:18px;

    font-weight:600;

    color:white;

    background:linear-gradient(
        135deg,
        #2563EB,
        #7C3AED
    );

    transition:0.30s;

    box-shadow:0 8px 20px rgba(0,0,0,.25);

}

.stButton > button:hover{

    transform:translateY(-3px);

    box-shadow:0 15px 30px rgba(37,99,235,.35);

}

/* ==========================================
   Inputs
========================================== */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"]{

    border-radius:12px;

    border:1px solid rgba(255,255,255,.12);

}

/* ==========================================
   Slider
========================================== */

.stSlider{

    padding-top:12px;

}

/* ==========================================
   Metric Cards
========================================== */

div[data-testid="metric-container"]{

    background:rgba(255,255,255,.07);

    border-radius:18px;

    padding:18px;

    border:1px solid rgba(255,255,255,.08);

    box-shadow:0 6px 18px rgba(0,0,0,.20);

}

/* ==========================================
   DataFrames
========================================== */

div[data-testid="stDataFrame"]{

    border-radius:15px;

    overflow:hidden;

}

/* ==========================================
   Plotly Charts
========================================== */

.js-plotly-plot{

    border-radius:18px;

    overflow:hidden;

}

/* ==========================================
   Success Badge
========================================== */

.success-badge{

    display:inline-block;

    padding:8px 16px;

    border-radius:25px;

    background:#10B981;

    color:white;

    font-weight:600;

}

/* ==========================================
   Premium Badge
========================================== */

.premium-badge{

    display:inline-block;

    padding:8px 16px;

    border-radius:25px;

    background:#8B5CF6;

    color:white;

    font-weight:600;

}

/* ==========================================
   Hover Animation
========================================== */

.glass-card:hover{

    transform:translateY(-4px);

    transition:0.3s;

    box-shadow:0 12px 30px rgba(0,0,0,.35);

}

/* ==========================================
   Responsive
========================================== */

@media (max-width:768px){

    h1{

        font-size:30px;

    }

    h2{

        font-size:24px;

    }

    .glass-card{

        padding:15px;

    }

    section[data-testid="stSidebar"]{

        width:100%;

    }

}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================================
# Part 2A-1
# Property Type • Location • Area Details
# ==========================================================

st.markdown(
    """
    <div class="section-title">
        🏠 Property Details
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)

# ----------------------------------------------------------
# Column 1
# ----------------------------------------------------------

with col1:

    property_type = st.selectbox(
        "Property Type",
        [
            "Apartment",
            "Independent House",
            "Villa",
            "Duplex",
            "Penthouse",
            "Studio Apartment",
            "Farm House",
            "Row House"
        ]
    )

    ownership = st.selectbox(
        "Ownership Type",
        [
            "Freehold",
            "Leasehold",
            "Co-operative",
            "Power of Attorney"
        ]
    )

    city = st.selectbox(
        "City",
        [
            "Hyderabad",
            "Bengaluru",
            "Mumbai",
            "Delhi",
            "Chennai",
            "Pune",
            "Ahmedabad",
            "Kolkata",
            "Jaipur",
            "Lucknow",
            "Visakhapatnam",
            "Coimbatore",
            "Indore",
            "Nagpur",
            "Vijayawada"
        ]
    )

# ----------------------------------------------------------
# Column 2
# ----------------------------------------------------------

with col2:

    locality = st.text_input(
        "Locality",
        placeholder="Example: Gachibowli"
    )

    city_tier = st.selectbox(
        "City Tier",
        [
            "Metro",
            "Tier-1",
            "Tier-2",
            "Tier-3"
        ]
    )

    furnished = st.selectbox(
        "Furnishing",
        [
            "Unfurnished",
            "Semi-Furnished",
            "Fully Furnished"
        ]
    )

# ----------------------------------------------------------
# Column 3
# ----------------------------------------------------------

with col3:

    house_condition = st.selectbox(
        "House Condition",
        [
            "Poor",
            "Average",
            "Good",
            "Excellent",
            "Luxury"
        ]
    )

    construction_quality = st.selectbox(
        "Construction Quality",
        [
            "Low",
            "Standard",
            "Premium",
            "Luxury"
        ]
    )

    building_material = st.selectbox(
        "Building Material",
        [
            "Brick",
            "Concrete",
            "Steel",
            "Stone",
            "Mixed"
        ]
    )

st.divider()

# ==========================================================
# Area Details
# ==========================================================

st.markdown(
    """
    <div class="section-title">
        📐 Area Information
    </div>
    """,
    unsafe_allow_html=True,
)

area_col1, area_col2, area_col3 = st.columns(3)

with area_col1:

    builtup_area = st.number_input(
        "Built-up Area (sq.ft)",
        min_value=300,
        max_value=20000,
        value=1200,
        step=50,
    )

    plot_area = st.number_input(
        "Plot Area (sq.ft)",
        min_value=300,
        max_value=30000,
        value=1500,
        step=50,
    )

with area_col2:

    carpet_area = st.number_input(
        "Carpet Area (sq.ft)",
        min_value=250,
        max_value=15000,
        value=1000,
        step=50,
    )

    terrace_area = st.number_input(
        "Terrace Area (sq.ft)",
        min_value=0,
        max_value=5000,
        value=200,
        step=25,
    )

with area_col3:

    garden_area = st.number_input(
        "Garden Area (sq.ft)",
        min_value=0,
        max_value=5000,
        value=100,
        step=25,
    )

    parking_area = st.number_input(
        "Parking Area (sq.ft)",
        min_value=0,
        max_value=2000,
        value=150,
        step=25,
    )

st.divider()

# ==========================================================
# Part 2A-2
# Interior & Building Details
# ==========================================================

st.markdown(
    """
    <div class="section-title">
        🏡 Interior & Building Details
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)

# ----------------------------------------------------------
# Column 1
# ----------------------------------------------------------

with col1:

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=10,
        value=3,
        step=1
    )

    bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=10,
        value=2,
        step=1
    )

    balconies = st.number_input(
        "Balconies",
        min_value=0,
        max_value=10,
        value=2,
        step=1
    )

    living_rooms = st.number_input(
        "Living Rooms",
        min_value=1,
        max_value=5,
        value=1,
        step=1
    )

# ----------------------------------------------------------
# Column 2
# ----------------------------------------------------------

with col2:

    kitchens = st.number_input(
        "Kitchens",
        min_value=1,
        max_value=4,
        value=1,
        step=1
    )

    study_rooms = st.number_input(
        "Study Rooms",
        min_value=0,
        max_value=5,
        value=1,
        step=1
    )

    store_rooms = st.number_input(
        "Store Rooms",
        min_value=0,
        max_value=5,
        value=1,
        step=1
    )

    servant_rooms = st.number_input(
        "Servant Rooms",
        min_value=0,
        max_value=3,
        value=0,
        step=1
    )

# ----------------------------------------------------------
# Column 3
# ----------------------------------------------------------

with col3:

    total_floors = st.number_input(
        "Total Floors",
        min_value=1,
        max_value=60,
        value=2,
        step=1
    )

    floor_number = st.number_input(
        "Floor Number",
        min_value=0,
        max_value=60,
        value=1,
        step=1
    )

    house_age = st.number_input(
        "House Age (Years)",
        min_value=0,
        max_value=100,
        value=5,
        step=1
    )

    parking_spaces = st.number_input(
        "Parking Spaces",
        min_value=0,
        max_value=10,
        value=1,
        step=1
    )

st.divider()

# ==========================================================
# Additional Building Details
# ==========================================================

col4, col5, col6 = st.columns(3)

with col4:

    facing_direction = st.selectbox(
        "Facing Direction",
        [
            "North",
            "South",
            "East",
            "West",
            "North-East",
            "North-West",
            "South-East",
            "South-West"
        ]
    )

    modular_kitchen = st.selectbox(
        "Modular Kitchen",
        ["Yes", "No"]
    )

with col5:

    air_conditioning = st.selectbox(
        "Air Conditioning",
        ["Yes", "No"]
    )

    smart_home = st.selectbox(
        "Smart Home",
        ["Yes", "No"]
    )

with col6:

    corner_property = st.selectbox(
        "Corner Property",
        ["Yes", "No"]
    )

    main_road_access = st.selectbox(
        "Main Road Access",
        ["Yes", "No"]
    )

st.divider()

# ==========================================================
# Part 2B
# Amenities & Environment
# ==========================================================

st.markdown(
    """
    <div class="section-title">
        🏊 Amenities & Environment
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------
# Amenities
# ----------------------------------------------------------

st.subheader("🏢 Premium Amenities")

amenity_col1, amenity_col2, amenity_col3 = st.columns(3)

with amenity_col1:

    swimming_pool = st.selectbox(
        "Swimming Pool",
        ["Yes", "No"]
    )

    gym = st.selectbox(
        "Gym",
        ["Yes", "No"]
    )

    lift = st.selectbox(
        "Lift",
        ["Yes", "No"]
    )

    club_house = st.selectbox(
        "Club House",
        ["Yes", "No"]
    )

with amenity_col2:

    children_play_area = st.selectbox(
        "Children Play Area",
        ["Yes", "No"]
    )

    garden = st.selectbox(
        "Private Garden",
        ["Yes", "No"]
    )

    security_system = st.selectbox(
        "24x7 Security",
        ["Yes", "No"]
    )

    cctv = st.selectbox(
        "CCTV Surveillance",
        ["Yes", "No"]
    )

with amenity_col3:

    power_backup = st.selectbox(
        "Power Backup",
        ["Yes", "No"]
    )

    solar_power = st.selectbox(
        "Solar Power",
        ["Yes", "No"]
    )

    ev_charging = st.selectbox(
        "EV Charging Station",
        ["Yes", "No"]
    )

    rainwater_harvesting = st.selectbox(
        "Rainwater Harvesting",
        ["Yes", "No"]
    )

st.divider()

# ==========================================================
# Environmental Information
# ==========================================================

st.subheader("🌍 Environmental Factors")

env_col1, env_col2, env_col3 = st.columns(3)

with env_col1:

    pollution_index = st.slider(
        "Pollution Index",
        0,
        200,
        60
    )

    green_area = st.slider(
        "Green Area (%)",
        0,
        100,
        35
    )

with env_col2:

    crime_rate = st.slider(
        "Crime Rate Index",
        0,
        100,
        25
    )

    noise_level = st.selectbox(
        "Noise Level",
        [
            "Low",
            "Medium",
            "High"
        ]
    )

with env_col3:

    flood_risk = st.selectbox(
        "Flood Risk",
        [
            "Low",
            "Medium",
            "High"
        ]
    )

    air_quality = st.selectbox(
        "Air Quality",
        [
            "Excellent",
            "Good",
            "Moderate",
            "Poor"
        ]
    )

st.divider()

# ==========================================================
# Nearby Facilities
# ==========================================================

st.subheader("📍 Nearby Facilities")

near_col1, near_col2, near_col3 = st.columns(3)

with near_col1:

    school_distance = st.number_input(
        "School Distance (km)",
        0.0,
        20.0,
        2.0,
        0.1
    )

    hospital_distance = st.number_input(
        "Hospital Distance (km)",
        0.0,
        20.0,
        3.0,
        0.1
    )

with near_col2:

    metro_distance = st.number_input(
        "Metro Distance (km)",
        0.0,
        20.0,
        5.0,
        0.1
    )

    railway_distance = st.number_input(
        "Railway Station Distance (km)",
        0.0,
        50.0,
        10.0,
        0.5
    )

with near_col3:

    airport_distance = st.number_input(
        "Airport Distance (km)",
        0.0,
        100.0,
        25.0,
        0.5
    )

    market_distance = st.number_input(
        "Market Distance (km)",
        0.0,
        20.0,
        1.5,
        0.1
    )

st.divider()

# ==========================================================
# Road & Accessibility
# ==========================================================

st.subheader("🛣️ Road & Accessibility")

road_col1, road_col2 = st.columns(2)

with road_col1:

    road_width = st.slider(
        "Road Width (Feet)",
        10,
        120,
        30
    )

with road_col2:

    highway_distance = st.number_input(
        "Highway Distance (km)",
        0.0,
        50.0,
        5.0,
        0.5
    )

st.divider()

# ==========================================================
# Part 2C
# Financial Details & Property Ratings
# ==========================================================

st.markdown(
    """
    <div class="section-title">
        💰 Financial Details & Property Ratings
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# Financial Information
# ==========================================================

st.subheader("💵 Financial Information")

finance_col1, finance_col2, finance_col3 = st.columns(3)

# ----------------------------------------------------------
# Column 1
# ----------------------------------------------------------

with finance_col1:

    property_tax = st.number_input(
        "Annual Property Tax (₹)",
        min_value=0,
        max_value=500000,
        value=25000,
        step=1000,
        format="%d"
    )

    maintenance_cost = st.number_input(
        "Monthly Maintenance (₹)",
        min_value=0,
        max_value=100000,
        value=3500,
        step=500,
        format="%d"
    )

    hoa_fee = st.number_input(
        "Monthly HOA Fee (₹)",
        min_value=0,
        max_value=50000,
        value=1500,
        step=500,
        format="%d"
    )

# ----------------------------------------------------------
# Column 2
# ----------------------------------------------------------

with finance_col2:

    expected_rent = st.number_input(
        "Expected Monthly Rent (₹)",
        min_value=0,
        max_value=500000,
        value=25000,
        step=1000,
        format="%d"
    )

    market_growth = st.slider(
        "Market Growth (%)",
        0.0,
        20.0,
        8.5,
        0.1
    )

    appreciation_score = st.slider(
        "Future Appreciation Score",
        1,
        10,
        8
    )

# ----------------------------------------------------------
# Column 3
# ----------------------------------------------------------

with finance_col3:

    registration_cost = st.number_input(
        "Registration Cost (₹)",
        min_value=0,
        max_value=5000000,
        value=250000,
        step=10000,
        format="%d"
    )

    interior_cost = st.number_input(
        "Interior Cost (₹)",
        min_value=0,
        max_value=10000000,
        value=500000,
        step=25000,
        format="%d"
    )

    renovation_cost = st.number_input(
        "Renovation Cost (₹)",
        min_value=0,
        max_value=10000000,
        value=0,
        step=25000,
        format="%d"
    )

st.divider()

# ==========================================================
# Builder Information
# ==========================================================

st.subheader("🏗 Builder Information")

builder_col1, builder_col2, builder_col3 = st.columns(3)

with builder_col1:

    builder_name = st.text_input(
        "Builder / Developer",
        placeholder="Example: Prestige Group"
    )

    builder_rating = st.slider(
        "Builder Rating",
        1.0,
        5.0,
        4.2,
        0.1
    )

with builder_col2:

    construction_status = st.selectbox(
        "Construction Status",
        [
            "Ready to Move",
            "Under Construction",
            "New Launch",
            "Resale"
        ]
    )

    possession_year = st.number_input(
        "Possession Year",
        min_value=2000,
        max_value=2055,
        value=2026
    )

with builder_col3:

    year_built = st.number_input(
        "Year Built",
        min_value=1950,
        max_value=2055,
        value=2021
    )

    vastu_compliant = st.selectbox(
        "Vastu Compliant",
        [
            "Yes",
            "No"
        ]
    )

st.divider()

# ==========================================================
# Property Ratings
# ==========================================================

st.subheader("⭐ Property Ratings")

rating_col1, rating_col2, rating_col3 = st.columns(3)

with rating_col1:

    location_rating = st.slider(
        "Location Rating",
        1.0,
        5.0,
        4.3,
        0.1
    )

    connectivity_rating = st.slider(
        "Connectivity Rating",
        1.0,
        5.0,
        4.4,
        0.1
    )

with rating_col2:

    amenities_rating = st.slider(
        "Amenities Rating",
        1.0,
        5.0,
        4.1,
        0.1
    )

    neighborhood_rating = st.slider(
        "Neighborhood Rating",
        1.0,
        5.0,
        4.2,
        0.1
    )

with rating_col3:

    resale_rating = st.slider(
        "Resale Value Rating",
        1.0,
        5.0,
        4.0,
        0.1
    )

    overall_rating = st.slider(
        "Overall Property Rating",
        1.0,
        5.0,
        4.3,
        0.1
    )

st.divider()

# ==========================================================
# Investment & Loan Details
# ==========================================================

st.subheader("📈 Investment Analysis")

loan_col1, loan_col2, loan_col3 = st.columns(3)

with loan_col1:

    down_payment = st.number_input(
        "Down Payment (₹)",
        min_value=0,
        max_value=50000000,
        value=1000000,
        step=50000,
        format="%d"
    )

    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=0,
        max_value=100000000,
        value=5000000,
        step=50000,
        format="%d"
    )

with loan_col2:

    interest_rate = st.slider(
        "Interest Rate (%)",
        5.0,
        15.0,
        8.5,
        0.1
    )

    loan_tenure = st.slider(
        "Loan Tenure (Years)",
        5,
        30,
        20
    )

with loan_col3:

    rental_yield = st.slider(
        "Expected Rental Yield (%)",
        1.0,
        10.0,
        3.5,
        0.1
    )

    investment_score = st.slider(
        "Investment Score",
        1,
        10,
        8
    )

st.divider()

# ==========================================================
# Part 2D
# Create Final Prediction DataFrame
# ==========================================================

st.markdown(
    """
    <div class="section-title">
        📋 Prediction Summary
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------
# Create Input Dictionary
# ----------------------------------------------------------

input_data = {

    # =============================
    # Property Information
    # =============================

    "property_type": property_type,
    "ownership": ownership,
    "city": city,
    "locality": locality,
    "city_tier": city_tier,
    "furnished": furnished,
    "house_condition": house_condition,
    "construction_quality": construction_quality,
    "building_material": building_material,

    # =============================
    # Area
    # =============================

    "builtup_area": builtup_area,
    "plot_area": plot_area,
    "carpet_area": carpet_area,
    "terrace_area": terrace_area,
    "garden_area": garden_area,
    "parking_area": parking_area,

    # =============================
    # Interior
    # =============================

    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "balconies": balconies,
    "living_rooms": living_rooms,
    "kitchens": kitchens,
    "study_rooms": study_rooms,
    "store_rooms": store_rooms,
    "servant_rooms": servant_rooms,
    "total_floors": total_floors,
    "floor_number": floor_number,
    "house_age": house_age,
    "parking_spaces": parking_spaces,
    "facing_direction": facing_direction,

    "modular_kitchen": modular_kitchen,
    "air_conditioning": air_conditioning,
    "smart_home": smart_home,
    "corner_property": corner_property,
    "main_road_access": main_road_access,

    # =============================
    # Amenities
    # =============================

    "swimming_pool": swimming_pool,
    "gym": gym,
    "lift": lift,
    "club_house": club_house,
    "children_play_area": children_play_area,
    "garden": garden,
    "security_system": security_system,
    "cctv": cctv,
    "power_backup": power_backup,
    "solar_power": solar_power,
    "ev_charging": ev_charging,
    "rainwater_harvesting": rainwater_harvesting,

    # =============================
    # Environment
    # =============================

    "pollution_index": pollution_index,
    "green_area": green_area,
    "crime_rate": crime_rate,
    "noise_level": noise_level,
    "flood_risk": flood_risk,
    "air_quality": air_quality,

    # =============================
    # Nearby Facilities
    # =============================

    "school_distance": school_distance,
    "hospital_distance": hospital_distance,
    "metro_distance": metro_distance,
    "railway_distance": railway_distance,
    "airport_distance": airport_distance,
    "market_distance": market_distance,
    "road_width": road_width,
    "highway_distance": highway_distance,

    # =============================
    # Financial
    # =============================

    "property_tax": property_tax,
    "maintenance_cost": maintenance_cost,
    "hoa_fee": hoa_fee,
    "expected_rent": expected_rent,
    "market_growth": market_growth,
    "appreciation_score": appreciation_score,
    "registration_cost": registration_cost,
    "interior_cost": interior_cost,
    "renovation_cost": renovation_cost,

    # =============================
    # Builder
    # =============================

    "builder_name": builder_name,
    "builder_rating": builder_rating,
    "construction_status": construction_status,
    "possession_year": possession_year,
    "year_built": year_built,
    "vastu_compliant": vastu_compliant,

    # =============================
    # Ratings
    # =============================

    "location_rating": location_rating,
    "connectivity_rating": connectivity_rating,
    "amenities_rating": amenities_rating,
    "neighborhood_rating": neighborhood_rating,
    "resale_rating": resale_rating,
    "overall_rating": overall_rating,

    # =============================
    # Investment
    # =============================

    "down_payment": down_payment,
    "loan_amount": loan_amount,
    "interest_rate": interest_rate,
    "loan_tenure": loan_tenure,
    "rental_yield": rental_yield,
    "investment_score": investment_score
}

# ----------------------------------------------------------
# Convert to DataFrame
# ----------------------------------------------------------

input_df = pd.DataFrame([input_data])

# ----------------------------------------------------------
# Preview
# ----------------------------------------------------------

with st.expander("📋 Preview Input Data", expanded=False):
    st.dataframe(input_df, use_container_width=True)

# ----------------------------------------------------------
# Predict Button
# ----------------------------------------------------------

predict_button = st.button(
    "🏠 Predict House Price",
    type="primary",
    use_container_width=True
)

# ==========================================================
# Part 3A
# Prediction Engine
# ==========================================================

# ==========================================================
# Part 3A
# Prediction Engine
# ==========================================================

import traceback

# ----------------------------------------------------------
# Predict House Price
# ----------------------------------------------------------

if predict_button:

    if model is None:

        st.error(
            """
            ❌ Prediction model not found.

            Please run train_model.py first.

            Expected file:
            house_price_model.pkl
            """
        )

    else:

        with st.spinner("🔍 Predicting House Price..."):

            try:

                # -----------------------------------------
                # Make Prediction
                # -----------------------------------------

                if isinstance(model, dict):

                    # Model saved as dictionary

                    if "pipeline" in model:

                        prediction = model["pipeline"].predict(
                            input_df
                        )[0]

                    elif "model" in model:

                        prediction = model["model"].predict(
                            input_df
                        )[0]

                    else:

                        raise ValueError(
                            "No trained model found in dictionary."
                        )

                else:

                    # Model saved directly

                    prediction = model.predict(
                        input_df
                    )[0]

                # -----------------------------------------
                # Store Results
                # -----------------------------------------

                prediction = float(prediction)

                st.session_state.prediction_done = True

                st.session_state.predicted_price = prediction

                # -----------------------------------------
                # Success
                # -----------------------------------------

                st.success(
                    "✅ House price predicted successfully."
                )

            except Exception as e:

                st.session_state.prediction_done = False

                st.error(
                    "Prediction failed."
                )

                with st.expander(
                    "⚠️ Technical Details"
                ):

                    st.code(
                        traceback.format_exc(),
                        language="text"
                    )

                    # ==========================================================
# Part 3B-1
# Price Formatting • Price Category • Prediction Summary
# ==========================================================

# ----------------------------------------------------------
# Currency Formatter
# ----------------------------------------------------------

def format_price(price):

    price = float(price)

    if price >= 10000000:
        return f"₹ {price/10000000:.2f} Cr"

    elif price >= 100000:
        return f"₹ {price/100000:.2f} Lakh"

    elif price >= 1000:
        return f"₹ {price/1000:.2f} Thousand"

    else:
        return f"₹ {price:.2f}"


# ----------------------------------------------------------
# Price Category
# ----------------------------------------------------------

def get_price_category(price):

    if price < 3000000:
        return "💲 Budget House"

    elif price < 6000000:
        return "🏠 Affordable House"

    elif price < 12000000:
        return "🏡 Mid-Range House"

    elif price < 25000000:
        return "🏘 Premium House"

    elif price < 50000000:
        return "🏰 Luxury House"

    else:
        return "👑 Ultra Luxury Property"


# ----------------------------------------------------------
# Investment Recommendation
# ----------------------------------------------------------

def investment_recommendation(price, market_growth):

    if market_growth >= 10:

        return (
            "🟢 Excellent Investment",
            "Strong appreciation potential."
        )

    elif market_growth >= 7:

        return (
            "🟢 Good Investment",
            "Healthy long-term growth expected."
        )

    elif market_growth >= 4:

        return (
            "🟡 Moderate Investment",
            "Stable market with average returns."
        )

    else:

        return (
            "🔴 Low Growth",
            "Limited appreciation expected."
        )


# ==========================================================
# Display Prediction
# ==========================================================

if st.session_state.prediction_done:

    predicted_price = st.session_state.predicted_price

    formatted_price = format_price(predicted_price)

    category = get_price_category(predicted_price)

    recommendation, recommendation_text = investment_recommendation(
        predicted_price,
        market_growth
    )

    st.session_state.price_category = category

    st.divider()

    st.markdown(
        """
        <div class="section-title">
            🎯 House Price Prediction Result
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # Main Prediction Card
    # ------------------------------------------------------

    st.markdown(
        f"""
        <div class="success-card">

        <h2>Estimated Property Price</h2>

        <h1>{formatted_price}</h1>

        <h3>{category}</h3>

        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # Summary
    # ------------------------------------------------------

    st.markdown(
        f"""
        <div class="glass-card">

        <h3>📋 Prediction Summary</h3>

        <hr>

        <b>Property Type:</b> {property_type}<br><br>

        <b>City:</b> {city}<br><br>

        <b>Locality:</b> {locality}<br><br>

        <b>Built-up Area:</b> {builtup_area} sq.ft<br><br>

        <b>Bedrooms:</b> {bedrooms}<br><br>

        <b>Bathrooms:</b> {bathrooms}<br><br>

        <b>House Age:</b> {house_age} Years<br><br>

        <b>Construction Quality:</b> {construction_quality}<br><br>

        <b>Overall Rating:</b> ⭐ {overall_rating}/5

        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------

    st.info(
        f"""
{recommendation}

{recommendation_text}
"""
    )

    st.divider()

    # ==========================================================
# Part 3B-2A
# Professional KPI Dashboard
# ==========================================================

if st.session_state.prediction_done:

    predicted_price = st.session_state.predicted_price

    # ------------------------------------------------------
    # KPI Calculations
    # ------------------------------------------------------

    price_per_sqft = predicted_price / max(builtup_area, 1)

    annual_rent = expected_rent * 12

    rental_yield = (annual_rent / predicted_price) * 100

    appreciation_1yr = predicted_price * (1 + market_growth / 100)

    appreciation_3yr = predicted_price * ((1 + market_growth / 100) ** 3)

    appreciation_5yr = predicted_price * ((1 + market_growth / 100) ** 5)

    estimated_profit = appreciation_5yr - predicted_price

    # ------------------------------------------------------
    # KPI Dashboard
    # ------------------------------------------------------

    st.markdown(
        """
        <div class="section-title">
            📊 Property Analytics Dashboard
        </div>
        """,
        unsafe_allow_html=True
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:

        st.metric(
            label="💰 Estimated Price",
            value=format_price(predicted_price)
        )

    with metric2:

        st.metric(
            label="📐 Price / Sq.ft",
            value=f"₹ {price_per_sqft:,.0f}"
        )

    with metric3:

        st.metric(
            label="🏠 Rental Yield",
            value=f"{rental_yield:.2f}%"
        )

    with metric4:

        st.metric(
            label="📈 Market Growth",
            value=f"{market_growth:.1f}%"
        )

    st.divider()

    # ------------------------------------------------------
    # Appreciation Projection
    # ------------------------------------------------------

    st.subheader("📈 Estimated Property Appreciation")

    year1, year3, year5 = st.columns(3)

    with year1:

        st.metric(
            "After 1 Year",
            format_price(appreciation_1yr),
            delta=f"+{market_growth:.1f}%"
        )

    with year3:

        growth3 = (
            (appreciation_3yr / predicted_price - 1)
            * 100
        )

        st.metric(
            "After 3 Years",
            format_price(appreciation_3yr),
            delta=f"+{growth3:.1f}%"
        )

    with year5:

        growth5 = (
            (appreciation_5yr / predicted_price - 1)
            * 100
        )

        st.metric(
            "After 5 Years",
            format_price(appreciation_5yr),
            delta=f"+{growth5:.1f}%"
        )

    st.divider()

    # ------------------------------------------------------
    # Rental Analysis
    # ------------------------------------------------------

    st.subheader("🏠 Rental Income Analysis")

    rent1, rent2, rent3 = st.columns(3)

    with rent1:

        st.metric(
            "Monthly Rent",
            format_price(expected_rent)
        )

    with rent2:

        st.metric(
            "Annual Rent",
            format_price(annual_rent)
        )

    with rent3:

        st.metric(
            "Rental Yield",
            f"{rental_yield:.2f}%"
        )

    st.divider()

    # ------------------------------------------------------
    # Investment Summary
    # ------------------------------------------------------

    st.subheader("💼 Investment Summary")

    inv1, inv2 = st.columns(2)

    with inv1:

        st.success(f"""
**Estimated Profit (5 Years)**

{format_price(estimated_profit)}
""")

    with inv2:

        total_return = (
            (estimated_profit / predicted_price)
            * 100
        )

        st.info(f"""
**Estimated Total Return**

{total_return:.2f}%
""")

        # ==========================================================
# Part 3B-2B-1
# AI Confidence • Property Quality • Investment Score
# ==========================================================

if st.session_state.prediction_done:

    st.markdown(
        """
        <div class="section-title">
            🤖 AI Property Intelligence
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # Confidence Score
    # ------------------------------------------------------

    confidence = None

    try:

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            confidence = float(np.max(probabilities) * 100)

    except:
        confidence = None

    # ------------------------------------------------------
    # Heuristic Confidence (Regression Models)
    # ------------------------------------------------------

    if confidence is None:

        confidence = (
            overall_rating * 12 +
            builder_rating * 6 +
            (10 - min(house_age, 10)) * 2 +
            market_growth * 2
        )

        confidence = max(70, min(99, confidence))

    # ------------------------------------------------------
    # Property Quality Score
    # ------------------------------------------------------

    quality_score = 0

    quality_score += overall_rating * 20
    quality_score += builder_rating * 10

    if construction_quality == "Luxury":
        quality_score += 15

    elif construction_quality == "Premium":
        quality_score += 10

    elif construction_quality == "Standard":
        quality_score += 6

    else:
        quality_score += 2

    if furnished == "Fully Furnished":
        quality_score += 10

    elif furnished == "Semi-Furnished":
        quality_score += 5

    quality_score += min(10, balconies)

    quality_score -= min(house_age * 0.5, 10)

    quality_score = round(max(0, min(100, quality_score)), 1)

    # ------------------------------------------------------
    # Investment Score
    # ------------------------------------------------------

    investment_ai_score = 0

    investment_ai_score += market_growth * 4

    investment_ai_score += rental_yield * 4

    investment_ai_score += overall_rating * 5

    investment_ai_score += builder_rating * 3

    investment_ai_score -= crime_rate * 0.20

    investment_ai_score -= pollution_index * 0.05

    investment_ai_score += green_area * 0.10

    investment_ai_score = round(
        max(0, min(100, investment_ai_score)),
        1
    )

    # ------------------------------------------------------
    # Dashboard Metrics
    # ------------------------------------------------------

    m1, m2, m3 = st.columns(3)

    with m1:

        st.metric(
            "🎯 AI Confidence",
            f"{confidence:.1f}%"
        )

        st.progress(confidence / 100)

    with m2:

        st.metric(
            "🏡 Property Quality",
            f"{quality_score}/100"
        )

        st.progress(quality_score / 100)

    with m3:

        st.metric(
            "📈 Investment Score",
            f"{investment_ai_score}/100"
        )

        st.progress(investment_ai_score / 100)

    st.divider()

    # ------------------------------------------------------
    # AI Summary
    # ------------------------------------------------------

    if confidence >= 95:
        confidence_text = "Excellent prediction confidence."

    elif confidence >= 90:
        confidence_text = "Very high prediction confidence."

    elif confidence >= 80:
        confidence_text = "High prediction confidence."

    else:
        confidence_text = "Moderate prediction confidence."

    st.info(
        f"""
### 🤖 AI Analysis Summary

**Prediction Confidence:** {confidence:.1f}%

**Property Quality Score:** {quality_score}/100

**Investment Score:** {investment_ai_score}/100

{confidence_text}
"""
    )

    # ==========================================================
# Part 3B-2B-2
# Buy / Hold / Wait Recommendation
# Risk Analysis
# AI Insights
# Final Decision Dashboard
# ==========================================================

if st.session_state.prediction_done:

    st.markdown(
        """
        <div class="section-title">
            🧠 AI Investment Decision
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # Risk Score
    # ------------------------------------------------------

    risk_score = 0

    risk_score += crime_rate * 0.30
    risk_score += pollution_index * 0.15

    if flood_risk == "High":
        risk_score += 20
    elif flood_risk == "Medium":
        risk_score += 10

    if noise_level == "High":
        risk_score += 10
    elif noise_level == "Medium":
        risk_score += 5

    if house_age > 30:
        risk_score += 15
    elif house_age > 15:
        risk_score += 8

    risk_score = round(min(risk_score, 100), 1)

    # ------------------------------------------------------
    # Recommendation Logic
    # ------------------------------------------------------

    if (
        investment_ai_score >= 85
        and risk_score <= 25
    ):

        verdict = "🟢 BUY"

        verdict_color = "#16A34A"

        verdict_message = (
            "Excellent property with strong appreciation "
            "potential and relatively low investment risk."
        )

    elif (
        investment_ai_score >= 70
        and risk_score <= 45
    ):

        verdict = "🟡 HOLD"

        verdict_color = "#F59E0B"

        verdict_message = (
            "Good long-term investment. "
            "Suitable if it matches your budget and goals."
        )

    else:

        verdict = "🔴 WAIT"

        verdict_color = "#DC2626"

        verdict_message = (
            "Current market or property factors suggest "
            "waiting or comparing additional properties."
        )

    # ------------------------------------------------------
    # Risk Level
    # ------------------------------------------------------

    if risk_score <= 25:
        risk_level = "🟢 Low Risk"

    elif risk_score <= 50:
        risk_level = "🟡 Moderate Risk"

    else:
        risk_level = "🔴 High Risk"

    # ------------------------------------------------------
    # Dashboard Metrics
    # ------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "⚠️ Risk Score",
            f"{risk_score}/100"
        )

        st.progress(
            max(0, 1 - (risk_score / 100))
        )

        st.write(risk_level)

    with col2:

        st.metric(
            "🏆 Final Decision",
            verdict
        )

    st.divider()

    # ------------------------------------------------------
    # AI Insights
    # ------------------------------------------------------

    insights = []

    if market_growth >= 10:
        insights.append(
            "📈 Strong market growth may support long-term appreciation."
        )

    if rental_yield >= 4:
        insights.append(
            "🏠 Rental yield is attractive for income-focused investors."
        )

    if builder_rating >= 4.5:
        insights.append(
            "🏗️ Highly rated builder with a strong reputation."
        )

    if overall_rating >= 4.5:
        insights.append(
            "⭐ Property has an excellent overall rating."
        )

    if green_area >= 50:
        insights.append(
            "🌳 Large green area enhances living quality."
        )

    if pollution_index > 120:
        insights.append(
            "🌫️ High pollution may affect long-term desirability."
        )

    if crime_rate > 60:
        insights.append(
            "🚔 Elevated crime rate increases investment risk."
        )

    if flood_risk == "High":
        insights.append(
            "🌊 High flood risk should be carefully considered."
        )

    if len(insights) == 0:

        insights.append(
            "✅ No major positive or negative indicators detected."
        )

    st.subheader("💡 AI Property Insights")

    for item in insights:
        st.write(item)

    st.divider()

    # ------------------------------------------------------
    # Final Decision Card
    # ------------------------------------------------------

    st.markdown(
        f"""
<div style="
background:{verdict_color};
padding:25px;
border-radius:18px;
color:white;
box-shadow:0 8px 20px rgba(0,0,0,.25);
">

<h2 style="color:white;">
{verdict}
</h2>

<p style="font-size:18px;">
{verdict_message}
</p>

<hr>

<b>Property Quality Score:</b> {quality_score}/100<br><br>

<b>Investment Score:</b> {investment_ai_score}/100<br><br>

<b>Risk Score:</b> {risk_score}/100<br><br>

<b>AI Confidence:</b> {confidence:.1f}%<br><br>

<b>Predicted Price:</b> {format_price(predicted_price)}

</div>
""",
        unsafe_allow_html=True
    )

    st.success(
        "✅ AI analysis completed successfully."
    )

    # ==========================================================
# Part 3C-1
# EMI Calculator & Loan Summary
# ==========================================================

import math

if st.session_state.prediction_done:

    st.markdown(
        """
        <div class="section-title">
            💳 EMI Calculator & Loan Summary
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # Loan Validation
    # ------------------------------------------------------

    valid_loan = (
        loan_amount > 0
        and interest_rate > 0
        and loan_tenure > 0
    )

    if valid_loan:

        # --------------------------------------------------
        # EMI Calculation
        # --------------------------------------------------

        monthly_rate = (interest_rate / 12) / 100

        total_months = loan_tenure * 12

        emi = (
            loan_amount
            * monthly_rate
            * ((1 + monthly_rate) ** total_months)
        ) / (
            ((1 + monthly_rate) ** total_months) - 1
        )

        total_payment = emi * total_months

        total_interest = total_payment - loan_amount

        # Save for next sections
        st.session_state.emi = emi
        st.session_state.total_payment = total_payment
        st.session_state.total_interest = total_interest

        st.subheader("🏦 Loan Summary")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "💳 Monthly EMI",
                format_price(emi)
            )

        with col2:

            st.metric(
                "💰 Total Payment",
                format_price(total_payment)
            )

        with col3:

            st.metric(
                "📈 Total Interest",
                format_price(total_interest)
            )

        st.divider()

        # --------------------------------------------------
        # Loan Details
        # --------------------------------------------------

        detail1, detail2, detail3 = st.columns(3)

        with detail1:

            st.info(f"""
**Loan Amount**

{format_price(loan_amount)}
""")

        with detail2:

            st.info(f"""
**Interest Rate**

{interest_rate:.2f}% per annum
""")

        with detail3:

            st.info(f"""
**Loan Tenure**

{loan_tenure} Years
({total_months} Months)
""")

        st.divider()

        # --------------------------------------------------
        # Payment Breakdown
        # --------------------------------------------------

        principal_percent = (
            loan_amount / total_payment
        ) * 100

        interest_percent = (
            total_interest / total_payment
        ) * 100

        breakdown1, breakdown2 = st.columns(2)

        with breakdown1:

            st.success(f"""
### 💵 Principal

Amount: **{format_price(loan_amount)}**

Share of Total Payment:
**{principal_percent:.2f}%**
""")

        with breakdown2:

            st.warning(f"""
### 📈 Interest

Amount: **{format_price(total_interest)}**

Share of Total Payment:
**{interest_percent:.2f}%**
""")

        st.divider()

        # --------------------------------------------------
        # EMI Summary Card
        # --------------------------------------------------

        st.markdown(
            f"""
<div style="
background:#0F172A;
padding:25px;
border-radius:16px;
border:1px solid #334155;
">

<h3 style="color:#60A5FA;">
🏦 EMI Summary
</h3>

<b>Monthly EMI:</b>
{format_price(emi)}
<br><br>

<b>Total Loan:</b>
{format_price(loan_amount)}
<br><br>

<b>Total Interest:</b>
{format_price(total_interest)}
<br><br>

<b>Total Payment:</b>
{format_price(total_payment)}
<br><br>

<b>Interest Rate:</b>
{interest_rate:.2f}% p.a.
<br><br>

<b>Loan Duration:</b>
{loan_tenure} Years

</div>
""",
            unsafe_allow_html=True
        )

    else:

        st.warning(
            """
Please enter a valid loan amount,
interest rate, and loan tenure
to calculate EMI.
"""
        )

        # ==========================================================
# Part 3C-2A
# Loan Affordability Analysis
# Loan-to-Value • Down Payment • EMI Analysis
# ==========================================================

if st.session_state.prediction_done:

    st.markdown(
        """
        <div class="section-title">
            🏦 Loan Affordability Analysis
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # Basic Financial Calculations
    # ------------------------------------------------------

    property_value = predicted_price

    # Loan-To-Value Ratio

    ltv = (loan_amount / property_value) * 100

    # Down Payment %

    down_payment_percent = (
        down_payment / property_value
    ) * 100

    # EMI compared with Expected Rent

    if expected_rent > 0:

        emi_to_rent = (
            emi / expected_rent
        ) * 100

    else:

        emi_to_rent = 0

    # ------------------------------------------------------
    # Affordability Score (0-100)
    # ------------------------------------------------------

    affordability_score = 100

    # LTV Penalty

    if ltv > 90:

        affordability_score -= 35

    elif ltv > 80:

        affordability_score -= 20

    elif ltv > 70:

        affordability_score -= 10

    # EMI Penalty

    if emi_to_rent > 150:

        affordability_score -= 25

    elif emi_to_rent > 120:

        affordability_score -= 15

    elif emi_to_rent > 100:

        affordability_score -= 8

    # Interest Rate Penalty

    if interest_rate > 11:

        affordability_score -= 15

    elif interest_rate > 9:

        affordability_score -= 8

    # Market Bonus

    if market_growth >= 10:

        affordability_score += 10

    elif market_growth >= 7:

        affordability_score += 5

    affordability_score = max(
        0,
        min(100, round(affordability_score, 1))
    )

    # Save for next section

    st.session_state.affordability_score = affordability_score

    st.session_state.ltv = ltv

    st.session_state.emi_to_rent = emi_to_rent

    # ------------------------------------------------------
    # KPI Cards
    # ------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "🏦 LTV Ratio",
            f"{ltv:.1f}%"
        )

    with col2:

        st.metric(
            "💵 Down Payment",
            f"{down_payment_percent:.1f}%"
        )

    with col3:

        st.metric(
            "💳 EMI / Rent",
            f"{emi_to_rent:.1f}%"
        )

    with col4:

        st.metric(
            "⭐ Affordability",
            f"{affordability_score}/100"
        )

    st.divider()

    # ------------------------------------------------------
    # Progress Indicators
    # ------------------------------------------------------

    left, right = st.columns(2)

    with left:

        st.subheader("🏦 Loan Health")

        st.progress(min(ltv,100)/100)

        if ltv <= 70:

            st.success("Excellent Loan-to-Value Ratio")

        elif ltv <= 80:

            st.info("Healthy Loan-to-Value Ratio")

        elif ltv <= 90:

            st.warning("High Loan-to-Value Ratio")

        else:

            st.error("Very High Loan-to-Value Ratio")

    with right:

        st.subheader("⭐ Affordability")

        st.progress(affordability_score/100)

        if affordability_score >= 85:

            st.success("Excellent Affordability")

        elif affordability_score >= 70:

            st.info("Good Affordability")

        elif affordability_score >= 50:

            st.warning("Average Affordability")

        else:

            st.error("Poor Affordability")

    st.divider()

    # ------------------------------------------------------
    # Financial Summary
    # ------------------------------------------------------

    st.markdown(
        f"""
<div style="
background:#111827;
padding:25px;
border-radius:18px;
border:1px solid #334155;
">

<h3 style="color:#60A5FA;">
💼 Financial Snapshot
</h3>

<b>Property Value</b><br>
{format_price(property_value)}

<br><br>

<b>Loan Amount</b><br>
{format_price(loan_amount)}

<br><br>

<b>Down Payment</b><br>
{format_price(down_payment)}

({down_payment_percent:.1f}%)

<br><br>

<b>Monthly EMI</b><br>
{format_price(emi)}

<br><br>

<b>Expected Monthly Rent</b><br>
{format_price(expected_rent)}

<br><br>

<b>EMI to Rent Ratio</b><br>
{emi_to_rent:.1f}%

<br><br>

<b>Affordability Score</b><br>
{affordability_score}/100

</div>
""",
        unsafe_allow_html=True
    )

    st.divider()

    # ==========================================================
# Part 3C-2B-1
# Financial Risk Score
# Loan Approval Likelihood
# Financing Recommendation
# ==========================================================

if st.session_state.prediction_done:

    st.markdown(
        """
        <div class="section-title">
            🏦 Financial Risk Assessment
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # Financial Risk Score (0 - 100)
    # Lower score = Better
    # ------------------------------------------------------

    financial_risk = 0

    # Loan-To-Value Risk

    if ltv >= 95:
        financial_risk += 35

    elif ltv >= 90:
        financial_risk += 28

    elif ltv >= 80:
        financial_risk += 18

    elif ltv >= 70:
        financial_risk += 10

    # Interest Rate Risk

    if interest_rate >= 12:
        financial_risk += 20

    elif interest_rate >= 10:
        financial_risk += 12

    elif interest_rate >= 8:
        financial_risk += 6

    # EMI Burden

    if emi_to_rent >= 180:
        financial_risk += 20

    elif emi_to_rent >= 150:
        financial_risk += 15

    elif emi_to_rent >= 120:
        financial_risk += 8

    # Property Investment Strength

    if investment_ai_score >= 90:
        financial_risk -= 12

    elif investment_ai_score >= 80:
        financial_risk -= 8

    elif investment_ai_score >= 70:
        financial_risk -= 4

    # Market Growth Bonus

    if market_growth >= 10:
        financial_risk -= 8

    elif market_growth >= 8:
        financial_risk -= 5

    financial_risk = round(
        max(0, min(financial_risk, 100)),
        1
    )

    st.session_state.financial_risk = financial_risk

    # ------------------------------------------------------
    # Loan Approval Probability
    # ------------------------------------------------------

    approval_probability = (
        affordability_score * 0.45 +
        (100 - financial_risk) * 0.35 +
        investment_ai_score * 0.20
    )

    approval_probability = round(
        max(0, min(approval_probability, 99)),
        1
    )

    st.session_state.loan_probability = approval_probability

    # ------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------

    if approval_probability >= 90:

        finance_status = "🟢 Excellent"

        finance_message = (
            "High likelihood of loan approval. "
            "Financial profile appears strong."
        )

    elif approval_probability >= 75:

        finance_status = "🟢 Good"

        finance_message = (
            "Good approval prospects. "
            "Financing looks comfortable."
        )

    elif approval_probability >= 60:

        finance_status = "🟡 Moderate"

        finance_message = (
            "Approval is possible, but improving the "
            "down payment or reducing the loan amount "
            "could strengthen the application."
        )

    else:

        finance_status = "🔴 High Risk"

        finance_message = (
            "Approval may be difficult under the current "
            "financing assumptions. Consider reviewing "
            "loan terms or increasing the down payment."
        )

    # ------------------------------------------------------
    # KPI Dashboard
    # ------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "⚠️ Financial Risk",
            f"{financial_risk}/100"
        )

        st.progress(max(0, 1 - financial_risk / 100))

    with col2:

        st.metric(
            "🏦 Approval Chance",
            f"{approval_probability:.1f}%"
        )

        st.progress(approval_probability / 100)

    with col3:

        st.metric(
            "📋 Financing Status",
            finance_status
        )

    st.divider()

    # ------------------------------------------------------
    # Financing Recommendation
    # ------------------------------------------------------

    st.markdown(
        f"""
<div style="
background:#0F172A;
padding:24px;
border-radius:18px;
border:1px solid #334155;
">

<h3 style="color:#60A5FA;">
💡 Financing Recommendation
</h3>

<b>Financial Risk Score</b><br>
{financial_risk}/100

<br><br>

<b>Estimated Loan Approval Probability</b><br>
{approval_probability:.1f}%

<br><br>

<b>Status</b><br>
{finance_status}

<br><br>

<b>Recommendation</b><br>
{finance_message}

</div>
""",
        unsafe_allow_html=True
    )
