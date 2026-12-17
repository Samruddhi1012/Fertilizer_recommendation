
import os
import json
import math
import sqlite3
import logging
import joblib
import pandas as pd

from datetime import datetime
from functools import wraps

from flask import (
    Flask, request, redirect, url_for,
    session, flash, render_template_string
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from markupsafe import escape


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "agriwise.db")

MODEL_PATH = os.path.join(MODEL_DIR, "fertilizer_model.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "fertilizer_label_encoder.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "feature_columns.json")

app = Flask(__name__)

app.secret_key = os.environ.get(
    "AGRIWISE_SECRET_KEY",
    "change-this-secret-key-before-deployment"
)

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

logging.basicConfig(level=logging.INFO)


# =========================================================
# 2. MODEL FEATURES
# =========================================================

FEATURES = [
    "Soil_Type",
    "Soil_pH",
    "Soil_Moisture",
    "Organic_Carbon",
    "Electrical_Conductivity",
    "Nitrogen_Level",
    "Phosphorus_Level",
    "Potassium_Level",
    "Temperature",
    "Humidity",
    "Rainfall",
    "Crop_Type",
    "Crop_Growth_Stage",
    "Season",
    "Irrigation_Type",
    "Previous_Crop",
    "Region",
    "Fertilizer_Used_Last_Season",
    "Yield_Last_Season"
]

NUMERIC_FIELDS = [
    ("Soil_pH", "Soil pH", "Soil acidity or alkalinity", 0, 14, "0.1"),
    ("Soil_Moisture", "Soil Moisture", "Enter the value", 0, None, "0.1"),
    ("Organic_Carbon", "Organic Carbon", "Enter the soil-test value", 0, None, "0.01"),
    ("Electrical_Conductivity", "Electrical Conductivity", "Enter the soil-test value", 0, None, "0.01"),
    ("Nitrogen_Level", "Nitrogen Level", "Soil nitrogen measurement", 0, None, "0.1"),
    ("Phosphorus_Level", "Phosphorus Level", "Soil phosphorus measurement", 0, None, "0.1"),
    ("Potassium_Level", "Potassium Level", "Soil potassium measurement", 0, None, "0.1"),
    ("Temperature", "Temperature", "Enter temperature in the training dataset's units", None, None, "0.1"),
    ("Humidity", "Humidity", "Enter humidity in the training dataset's units", 0, 100, "0.1"),
    ("Rainfall", "Rainfall", "Enter rainfall in the training dataset's units", 0, None, "0.1"),
    ("Fertilizer_Used_Last_Season", "Fertilizer Used Last Season", "Use 1 for Yes and 0 for No", 0, 1, "1"),
    ("Yield_Last_Season", "Yield Last Season", "Enter the previous season's yield value", 0, None, "0.1")
]

TEXT_FIELDS = [
    ("Soil_Type", "Soil Type", "Example: Clay, Sandy, Loamy"),
    ("Crop_Type", "Crop Type", "Enter the crop category"),
    ("Crop_Growth_Stage", "Crop Growth Stage", "Example: Vegetative, Flowering"),
    ("Season", "Season", "Example: Kharif, Rabi, Summer"),
    ("Irrigation_Type", "Irrigation Type", "Example: Drip, Flood, Rainfed"),
    ("Previous_Crop", "Previous Crop", "Enter the previous crop"),
    ("Region", "Region", "Enter the region category")
]


# =========================================================
# 3. DATABASE
# =========================================================

def connect_db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def initialize_database():

    with connect_db() as con:

        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                role TEXT DEFAULT 'farmer',
                is_active INTEGER DEFAULT 1
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                fertilizer TEXT NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        # Support databases created before role/status columns existed.
        columns = {
            row["name"]
            for row in con.execute("PRAGMA table_info(users)").fetchall()
        }

        if "role" not in columns:
            con.execute(
                "ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'farmer'"
            )

        if "is_active" not in columns:
            con.execute(
                "ALTER TABLE users ADD COLUMN is_active INTEGER DEFAULT 1"
            )


initialize_database()


# =========================================================
# 4. MODEL LOADING
# =========================================================

def model_files_ready():

    return all([
        os.path.exists(MODEL_PATH),
        os.path.exists(ENCODER_PATH),
        os.path.exists(FEATURE_PATH)
    ])


def load_model():

    if not model_files_ready():
        raise FileNotFoundError(
            "Required model files are missing from the models folder."
        )

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
        model_features = json.load(file)

    if not isinstance(model_features, list):
        raise ValueError("feature_columns.json must contain a JSON list.")

    if set(model_features) != set(FEATURES):
        raise ValueError(
            "The feature list does not match this application's input fields."
        )

    return model, encoder, model_features


# =========================================================
# 5. AUTHENTICATION DECORATORS
# =========================================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:
            flash("Please login to continue.", "warning")
            return redirect(url_for("login"))

        with connect_db() as con:
            user = con.execute(
                "SELECT is_active FROM users WHERE id=?",
                (session["user_id"],)
            ).fetchone()

        if not user or not user["is_active"]:
            session.clear()
            flash("Your account is unavailable. Contact the administrator.", "danger")
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


def admin_required(function):

    @wraps(function)
    @login_required
    def wrapper(*args, **kwargs):

        if session.get("role") != "admin":
            flash("Administrator access required.", "danger")
            return redirect(url_for("dashboard"))

        return function(*args, **kwargs)

    return wrapper


# =========================================================
# 6. ADVANCED UI DESIGN
# =========================================================

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --forest: #153f32;
    --forest-dark: #102f26;
    --green: #23734f;
    --lime: #b7e477;
    --cream: #f6f7ef;
    --white: #ffffff;
    --text: #233b32;
    --muted: #829087;
    --border: #e7ebe2;
    --red: #b84d43;
    --shadow: 0 12px 40px rgba(27, 57, 43, .07);
}

* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

body {
    background: var(--cream);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
    min-height: 100vh;
}

a {
    text-decoration: none;
    color: inherit;
}

button, input {
    font: inherit;
}

.app-layout {
    display: flex;
    min-height: 100vh;
}

/* SIDEBAR */

.sidebar {
    width: 255px;
    background: var(--forest-dark);
    color: white;
    padding: 28px 18px;
    display: flex;
    flex-direction: column;
    position: fixed;
    top: 0;
    bottom: 0;
    left: 0;
    z-index: 10;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 10px 34px;
}

.brand-icon {
    height: 43px;
    width: 43px;
    background: var(--lime);
    color: var(--forest);
    border-radius: 14px;
    display: grid;
    place-items: center;
    font-size: 23px;
}

.brand-name {
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -.7px;
}

.brand-sub {
    color: #a9c0b3;
    font-size: 10px;
    letter-spacing: 1.5px;
    margin-top: 2px;
}

.nav-label {
    color: #91aa9c;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.6px;
    padding: 12px 12px;
}

.nav-link {
    padding: 12px 14px;
    display: flex;
    gap: 13px;
    align-items: center;
    color: #c4d3c9;
    font-size: 13px;
    font-weight: 600;
    border-radius: 10px;
    margin-bottom: 5px;
    transition: .2s;
}

.nav-link:hover {
    background: #244a3c;
    color: white;
}

.nav-link.active {
    background: #2a5945;
    color: var(--lime);
}

.nav-icon {
    font-size: 17px;
    width: 22px;
    text-align: center;
}

.sidebar-bottom {
    margin-top: auto;
    border-top: 1px solid #355448;
    padding-top: 18px;
}

.user-mini {
    background: #1b4133;
    border-radius: 13px;
    padding: 13px;
    display: flex;
    gap: 10px;
    align-items: center;
    margin-bottom: 12px;
}

.avatar {
    width: 37px;
    height: 37px;
    background: var(--lime);
    color: var(--forest);
    display: grid;
    place-items: center;
    border-radius: 50%;
    font-weight: 800;
}

.user-mini strong {
    font-size: 12px;
    display: block;
}

.user-mini small {
    color: #a9c0b3;
    font-size: 10px;
}

/* MAIN AREA */

.main-area {
    margin-left: 255px;
    width: calc(100% - 255px);
    min-width: 0;
}

.topbar {
    height: 75px;
    background: rgba(255,255,255,.85);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 38px;
    position: sticky;
    top: 0;
    z-index: 5;
    backdrop-filter: blur(12px);
}

.topbar-title {
    font-size: 13px;
    color: var(--muted);
}

.topbar-title strong {
    color: var(--text);
}

.topbar-right {
    display: flex;
    align-items: center;
    gap: 13px;
    font-size: 12px;
    font-weight: 600;
}

.status-dot {
    width: 8px;
    height: 8px;
    background: #65b87a;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
}

.content {
    max-width: 1450px;
    padding: 34px 38px 55px;
    margin: auto;
}

.page-heading {
    margin-bottom: 25px;
}

.eyebrow {
    color: var(--green);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
}

h1 {
    font-size: clamp(25px, 3vw, 34px);
    letter-spacing: -1.2px;
    color: var(--forest-dark);
    font-weight: 800;
}

.page-heading p {
    margin-top: 8px;
    color: var(--muted);
    font-size: 13px;
    line-height: 1.7;
}

/* HERO */

.hero {
    background: var(--forest);
    color: white;
    padding: 34px;
    border-radius: 22px;
    position: relative;
    overflow: hidden;
    margin-bottom: 25px;
    box-shadow: var(--shadow);
}

.hero:after {
    content: "🌿";
    position: absolute;
    font-size: 150px;
    right: 35px;
    top: 5px;
    opacity: .12;
    transform: rotate(-15deg);
}

.hero-tag {
    background: rgba(183,228,119,.15);
    color: var(--lime);
    border: 1px solid rgba(183,228,119,.25);
    display: inline-block;
    padding: 7px 12px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero h1 {
    color: white;
    margin: 17px 0 10px;
    max-width: 650px;
}

.hero p {
    color: #c2d3c8;
    font-size: 13px;
    line-height: 1.8;
    max-width: 570px;
    margin-bottom: 22px;
    position: relative;
    z-index: 1;
}

.hero .btn {
    position: relative;
    z-index: 1;
}

/* BUTTONS */

.btn, button {
    border: none;
    background: var(--green);
    color: white;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 12px 19px;
    border-radius: 10px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: .2s;
    gap: 8px;
}

.btn:hover, button:hover {
    background: var(--forest-dark);
    transform: translateY(-1px);
}

.btn.lime {
    background: var(--lime);
    color: var(--forest-dark);
}

.btn.secondary {
    background: #edf2eb;
    color: var(--forest);
}

.btn.secondary:hover {
    background: #dfe9dc;
}

.btn.danger, button.danger {
    background: #fcebe9;
    color: var(--red);
}

/* STAT CARDS */

.stats {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 17px;
    margin-bottom: 24px;
}

.stat-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 21px;
    box-shadow: var(--shadow);
    min-width: 0;
}

.stat-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.stat-icon {
    height: 40px;
    width: 40px;
    background: #eff5e8;
    display: grid;
    place-items: center;
    border-radius: 12px;
    font-size: 19px;
}

.stat-card h2 {
    font-size: 28px;
    color: var(--forest);
    margin-top: 15px;
    overflow-wrap: anywhere;
}

.stat-card p {
    color: var(--muted);
    font-size: 11px;
    margin-top: 5px;
}

/* CARDS */

.card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 25px;
    margin-bottom: 20px;
    box-shadow: var(--shadow);
}

.card h2 {
    font-size: 17px;
    color: var(--forest-dark);
    margin-bottom: 9px;
}

.card > p {
    font-size: 12px;
    color: var(--muted);
    line-height: 1.8;
    margin-bottom: 17px;
}

.action-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
}

.action-card {
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 22px;
    transition: .2s;
}

.action-card:hover {
    border-color: #9cbe7a;
    transform: translateY(-3px);
    box-shadow: var(--shadow);
}

.action-icon {
    font-size: 25px;
    margin-bottom: 13px;
}

.action-card h3 {
    font-size: 14px;
    margin-bottom: 7px;
}

.action-card p {
    color: var(--muted);
    font-size: 11px;
    line-height: 1.7;
    margin-bottom: 15px;
}

.action-card span {
    color: var(--green);
    font-size: 11px;
    font-weight: 800;
}

/* FORMS */

.form-section {
    background: white;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 25px;
    margin-bottom: 18px;
    box-shadow: var(--shadow);
}

.section-heading {
    display: flex;
    align-items: flex-start;
    gap: 13px;
    margin-bottom: 22px;
}

.section-number {
    background: #eaf3df;
    color: var(--green);
    width: 38px;
    height: 38px;
    flex-shrink: 0;
    display: grid;
    place-items: center;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 800;
}

.section-heading h2 {
    font-size: 16px;
    margin-bottom: 5px;
}

.section-heading p {
    color: var(--muted);
    font-size: 11px;
    line-height: 1.6;
}

.grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 19px;
}

.field label {
    display: block;
    font-size: 11px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 8px;
}

.field input {
    width: 100%;
    height: 44px;
    padding: 0 13px;
    border: 1px solid #dfe6dc;
    border-radius: 9px;
    background: #fbfcf9;
    outline: none;
    font-size: 12px;
    color: var(--text);
    transition: .2s;
}

.field input:focus {
    border-color: var(--green);
    box-shadow: 0 0 0 3px rgba(35,115,79,.10);
    background: white;
}

.field-help {
    color: #98a198;
    font-size: 10px;
    margin-top: 6px;
    line-height: 1.5;
}

.form-actions {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 20px;
}

/* TABLES */

.table-wrap {
    width: 100%;
    overflow-x: auto;
}

table {
    width: 100%;
    border-collapse: collapse;
    min-width: 570px;
}

th {
    background: #f3f6ef;
    color: #718076;
    font-size: 10px;
    text-align: left;
    letter-spacing: .5px;
    padding: 14px 13px;
    text-transform: uppercase;
}

td {
    border-bottom: 1px solid #edf0e9;
    padding: 15px 13px;
    font-size: 11px;
    color: #526259;
    vertical-align: middle;
}

tr:last-child td {
    border-bottom: none;
}

td strong {
    color: var(--forest);
}

summary {
    color: var(--green);
    font-weight: 700;
    cursor: pointer;
}

/* RESULT */

.result-panel {
    background: var(--forest);
    border-radius: 21px;
    padding: 38px;
    color: white;
    margin-bottom: 22px;
    box-shadow: var(--shadow);
}

.result-panel .eyebrow {
    color: var(--lime);
}

.result-name {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(26px, 5vw, 42px);
    font-weight: 800;
    margin: 18px 0;
    overflow-wrap: anywhere;
}

.result-panel p {
    color: #c6d7cc;
    font-size: 12px;
    line-height: 1.8;
}

/* NOTICES */

.notice {
    padding: 15px 17px;
    border-radius: 12px;
    background: #eff5e7;
    color: #496344;
    border: 1px solid #dce9cf;
    font-size: 11px;
    line-height: 1.8;
    margin: 17px 0;
}

.flash {
    padding: 13px 16px;
    border-radius: 10px;
    margin-bottom: 14px;
    font-size: 12px;
    font-weight: 600;
}

.flash.success {
    background: #e9f5e9;
    color: #286b3b;
}

.flash.danger, .flash.error {
    background: #fcebea;
    color: #a53d36;
}

.flash.warning {
    background: #fff5df;
    color: #85611e;
}

/* AUTHENTICATION */

.auth-page {
    min-height: 100vh;
    background: var(--forest-dark);
    display: grid;
    grid-template-columns: 1fr 1fr;
}

.auth-side {
    padding: 65px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    color: white;
}

.auth-side h1 {
    color: white;
    font-size: clamp(35px, 5vw, 55px);
    line-height: 1.15;
    margin: 25px 0 15px;
}

.auth-side p {
    color: #b8cbbf;
    line-height: 1.9;
    font-size: 13px;
    max-width: 430px;
}

.auth-box-wrap {
    background: var(--cream);
    display: grid;
    place-items: center;
    padding: 35px;
}

.auth-box {
    width: 100%;
    max-width: 420px;
    background: white;
    padding: 34px;
    border-radius: 20px;
    box-shadow: var(--shadow);
}

.auth-box h2 {
    color: var(--forest);
    font-size: 24px;
    margin-bottom: 8px;
}

.auth-box > p {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 25px;
    line-height: 1.7;
}

.auth-box .field {
    margin-bottom: 17px;
}

.auth-box button {
    width: 100%;
    height: 46px;
}

.auth-footer {
    font-size: 11px;
    text-align: center;
    margin-top: 20px;
    color: var(--muted);
}

.auth-footer a {
    color: var(--green);
    font-weight: 800;
}

/* EMPTY STATES */

.empty-state {
    text-align: center;
    padding: 45px 20px;
}

.empty-state div {
    font-size: 40px;
    margin-bottom: 15px;
}

.empty-state h3 {
    font-size: 16px;
    margin-bottom: 8px;
}

.empty-state p {
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 18px;
}

/* RESPONSIVE */

@media(max-width: 950px) {
    .sidebar {
        width: 205px;
    }

    .main-area {
        margin-left: 205px;
        width: calc(100% - 205px);
    }

    .content {
        padding: 27px 22px;
    }

    .topbar {
        padding: 0 22px;
    }
}

@media(max-width: 700px) {
    .app-layout {
        display: block;
    }

    .sidebar {
        position: relative;
        width: 100%;
        height: auto;
        padding: 13px;
    }

    .brand {
        padding: 5px 8px 12px;
    }

    .sidebar .nav-label,
    .sidebar-bottom {
        display: none;
    }

    .sidebar nav {
        display: flex;
        overflow-x: auto;
        gap: 5px;
    }

    .nav-link {
        white-space: nowrap;
        padding: 10px;
        font-size: 11px;
    }

    .main-area {
        width: 100%;
        margin-left: 0;
    }

    .topbar {
        position: static;
        height: 55px;
    }

    .content {
        padding: 22px 15px;
    }

    .stats {
        grid-template-columns: 1fr;
    }

    .grid, .action-grid {
        grid-template-columns: 1fr;
    }

    .hero {
        padding: 25px;
    }

    .hero:after {
        right: 5px;
        font-size: 95px;
    }

    .form-section, .card {
        padding: 19px;
    }

    .auth-page {
        grid-template-columns: 1fr;
    }

    .auth-side {
        padding: 35px 25px;
    }

    .auth-side h1 {
        font-size: 34px;
    }

    .auth-box-wrap {
        padding: 20px;
    }
}
</style>
"""


# =========================================================
# 7. PAGE LAYOUT
# =========================================================

def page(title, content, auth=False):

    if auth:
        return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{{ title }} | AgriWise</title>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            """ + STYLE + """
        </head>
        <body>
            {{ content|safe }}
        </body>
        </html>
        """, title=title, content=content)

    user_name = session.get("user_name", "Farmer")
    role = session.get("role", "farmer")
    initial = escape(user_name[:1].upper())

    if role == "admin":
        navigation = [
            ("admin_dashboard", "▦", "Overview"),
            ("admin_users", "♙", "Farmers"),
            ("admin_predictions", "◷", "All Predictions")
        ]
    else:
        navigation = [
            ("dashboard", "▦", "Dashboard"),
            ("predict", "✳", "New Prediction"),
            ("history", "◷", "Prediction History")
        ]

    current_endpoint = request.endpoint

    nav_html = ""

    for endpoint, icon, label in navigation:

        active = "active" if current_endpoint == endpoint else ""

        nav_html += f"""
        <a class="nav-link {active}" href="{url_for(endpoint)}">
            <span class="nav-icon">{icon}</span>
            {label}
        </a>
        """

    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>{{ title }} | AgriWise</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <meta name="theme-color" content="#102f26">
        """ + STYLE + """
    </head>

    <body>
    <div class="app-layout">

        <aside class="sidebar">

            <div class="brand">
                <div class="brand-icon">🌱</div>
                <div>
                    <div class="brand-name">AgriWise</div>
                    <div class="brand-sub">SMART AGRICULTURE</div>
                </div>
            </div>

            <div class="nav-label">WORKSPACE</div>
            <nav>{{ navigation|safe }}</nav>

            <div class="sidebar-bottom">
                <div class="user-mini">
                    <div class="avatar">{{ initial }}</div>
                    <div>
                        <strong>{{ user_name }}</strong>
                        <small>{{ role|title }} Account</small>
                    </div>
                </div>
                <a class="nav-link" href="{{ url_for('logout') }}">
                    <span class="nav-icon">↪</span> Logout
                </a>
            </div>

        </aside>

        <main class="main-area">

            <header class="topbar">
                <div class="topbar-title">
                    AgriWise <span> / </span> <strong>{{ title }}</strong>
                </div>

                <div class="topbar-right">
                    <span><i class="status-dot"></i> Smart Farming Portal</span>
                </div>
            </header>

            <div class="content">

                {% with messages = get_flashed_messages(with_categories=true) %}
                    {% for category, message in messages %}
                        <div class="flash {{ category }}">
                            {{ message }}
                        </div>
                    {% endfor %}
                {% endwith %}

                {{ content|safe }}

            </div>
        </main>

    </div>
    </body>
    </html>
    """,
    title=title,
    content=content,
    navigation=nav_html,
    user_name=user_name,
    initial=initial,
    role=role
    )


# =========================================================
# 8. HOME PAGE
# =========================================================

@app.route("/")
def home():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>AgriWise | Smart Agriculture</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        """ + STYLE + """
    </head>

    <body>

    <div style="background:var(--forest-dark);min-height:100vh;color:white">

        <div style="padding:25px 7%;display:flex;justify-content:space-between;align-items:center">
            <div class="brand">
                <div class="brand-icon">🌱</div>
                <div>
                    <div class="brand-name">AgriWise</div>
                    <div class="brand-sub">SMART AGRICULTURE</div>
                </div>
            </div>

            <div style="display:flex;gap:10px">
                <a class="btn secondary" href="/login">Login</a>
                <a class="btn lime" href="/signup">Get Started</a>
            </div>
        </div>

        <div style="padding:85px 9%;max-width:1100px">

            <span class="hero-tag">INTELLIGENT FARMING · ML POWERED</span>

            <h1 style="color:white;font-size:clamp(40px,7vw,76px);max-width:850px;line-height:1.12;margin:25px 0">
                Smarter Soil.<br>
                <span style="color:var(--lime)">Better Decisions.</span>
            </h1>

            <p style="color:#bfd0c5;max-width:600px;line-height:2;font-size:15px;margin-bottom:30px">
                AgriWise uses machine learning and soil, crop and weather
                information to predict a suitable fertilizer category
                and support informed agricultural decisions.
            </p>

            <a href="/signup" class="btn lime" style="padding:16px 24px">
                Explore AgriWise →
            </a>

        </div>

        <div style="padding:20px 9% 70px">
            <div class="action-grid">

                <div class="action-card" style="background:#1b4133;border-color:#355448">
                    <div class="action-icon">🧪</div>
                    <h3 style="color:white">Soil Analysis</h3>
                    <p>Use soil characteristics and nutrient measurements as model inputs.</p>
                </div>

                <div class="action-card" style="background:#1b4133;border-color:#355448">
                    <div class="action-icon">🌦️</div>
                    <h3 style="color:white">Weather Information</h3>
                    <p>Include temperature, humidity and rainfall information.</p>
                </div>

                <div class="action-card" style="background:#1b4133;border-color:#355448">
                    <div class="action-icon">🤖</div>
                    <h3 style="color:white">ML Prediction</h3>
                    <p>Generate a fertilizer category prediction using a trained model.</p>
                </div>

                <div class="action-card" style="background:#1b4133;border-color:#355448">
                    <div class="action-icon">📊</div>
                    <h3 style="color:white">Prediction History</h3>
                    <p>Keep your previous prediction records in your account.</p>
                </div>

            </div>
        </div>

        <div style="text-align:center;padding:20px;color:#9db6a7;font-size:11px">
            © 2026 AgriWise · Smart Fertilizer Recommendation System
        </div>

    </div>
    </body>
    </html>
    """)


# =========================================================
# 9. SIGNUP
# =========================================================

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("Please fill in all fields.", "danger")

        elif len(password) < 8:
            flash("Password must contain at least 8 characters.", "warning")

        else:
            try:
                with connect_db() as con:
                    con.execute("""
                        INSERT INTO users(name,email,password,role,is_active)
                        VALUES(?,?,?,?,?)
                    """, (
                        name,
                        email,
                        generate_password_hash(password),
                        "farmer",
                        1
                    ))

                flash("Account created successfully. Please login.", "success")
                return redirect(url_for("login"))

            except sqlite3.IntegrityError:
                flash("This email is already registered.", "danger")

    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Sign Up | AgriWise</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        """ + STYLE + """
    </head>
    <body>

    <div class="auth-page">

        <div class="auth-side">
            <div class="brand">
                <div class="brand-icon">🌱</div>
                <div>
                    <div class="brand-name">AgriWise</div>
                    <div class="brand-sub">SMART AGRICULTURE</div>
                </div>
            </div>

            <span class="hero-tag">GROW WITH INTELLIGENCE</span>
            <h1>Make every<br>field decision<br>count.</h1>
            <p>Create your farmer account and start exploring machine-learning-based fertilizer predictions.</p>
        </div>

        <div class="auth-box-wrap">
            <div class="auth-box">

                <div class="eyebrow">JOIN AGRIWISE</div>
                <h2>Create account</h2>
                <p>Enter your details to get started.</p>

                {% with messages = get_flashed_messages(with_categories=true) %}
                    {% for category, message in messages %}
                        <div class="flash {{ category }}">{{ message }}</div>
                    {% endfor %}
                {% endwith %}

                <form method="post">

                    <div class="field">
                        <label>Full Name</label>
                        <input type="text" name="name" required placeholder="Enter your name">
                    </div>

                    <div class="field">
                        <label>Email Address</label>
                        <input type="email" name="email" required placeholder="Enter your email">
                    </div>

                    <div class="field">
                        <label>Password</label>
                        <input type="password" name="password" required minlength="8" placeholder="Minimum 8 characters">
                    </div>

                    <button type="submit">Create My Account →</button>

                </form>

                <div class="auth-footer">
                    Already registered? <a href="/login">Login here</a>
                </div>

            </div>
        </div>

    </div>
    </body>
    </html>
    """)


# =========================================================
# 10. LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        with connect_db() as con:
            user = con.execute(
                "SELECT * FROM users WHERE email=?",
                (email,)
            ).fetchone()

        if user and check_password_hash(user["password"], password):

            if not user["is_active"]:
                flash("Your account is inactive.", "danger")

            else:
                session.clear()
                session["user_id"] = user["id"]
                session["user_name"] = user["name"]
                session["role"] = user["role"]

                return redirect(
                    url_for("admin_dashboard")
                    if user["role"] == "admin"
                    else url_for("dashboard")
                )

        else:
            flash("Invalid email or password.", "danger")

    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Login | AgriWise</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        """ + STYLE + """
    </head>
    <body>

    <div class="auth-page">

        <div class="auth-side">
            <div class="brand">
                <div class="brand-icon">🌱</div>
                <div>
                    <div class="brand-name">AgriWise</div>
                    <div class="brand-sub">SMART AGRICULTURE</div>
                </div>
            </div>

            <span class="hero-tag">WELCOME BACK</span>
            <h1>Your farm.<br>Your data.<br>Smarter insights.</h1>
            <p>Sign in to access your personalized fertilizer prediction dashboard and farming records.</p>
        </div>

        <div class="auth-box-wrap">
            <div class="auth-box">

                <div class="eyebrow">WELCOME BACK</div>
                <h2>Login to AgriWise</h2>
                <p>Enter your registered account details.</p>

                {% with messages = get_flashed_messages(with_categories=true) %}
                    {% for category, message in messages %}
                        <div class="flash {{ category }}">{{ message }}</div>
                    {% endfor %}
                {% endwith %}

                <form method="post">

                    <div class="field">
                        <label>Email Address</label>
                        <input type="email" name="email" required placeholder="Enter your email">
                    </div>

                    <div class="field">
                        <label>Password</label>
                        <input type="password" name="password" required placeholder="Enter password">
                    </div>

                    <button type="submit">Login to Dashboard →</button>

                </form>

                <div class="auth-footer">
                    New to AgriWise? <a href="/signup">Create an account</a>
                </div>

            </div>
        </div>

    </div>
    </body>
    </html>
    """)


# =========================================================
# 11. LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()
    flash("You have logged out successfully.", "success")

    return redirect(url_for("login"))


# =========================================================
# 12. FARMER DASHBOARD
# =========================================================

@app.route("/dashboard")
@login_required
def dashboard():

    user_id = session["user_id"]

    with connect_db() as con:

        total = con.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id=?",
            (user_id,)
        ).fetchone()[0]

        latest = con.execute("""
            SELECT fertilizer,created_at
            FROM predictions
            WHERE user_id=?
            ORDER BY id DESC LIMIT 1
        """, (user_id,)).fetchone()

        recent = con.execute("""
            SELECT fertilizer,created_at
            FROM predictions
            WHERE user_id=?
            ORDER BY id DESC LIMIT 5
        """, (user_id,)).fetchall()

    latest_name = escape(latest["fertilizer"]) if latest else "No prediction yet"
    latest_date = escape(latest["created_at"]) if latest else "Start your first analysis"

    recent_rows = "".join(
        f"""
        <tr>
            <td><strong>{escape(row['fertilizer'])}</strong></td>
            <td>{escape(row['created_at'])}</td>
        </tr>
        """
        for row in recent
    )

    recent_content = f"""
    <div class="table-wrap">
        <table>
            <tr><th>Predicted Fertilizer</th><th>Date</th></tr>
            {recent_rows if recent_rows else '<tr><td colspan="2">No records yet.</td></tr>'}
        </table>
    </div>
    """

    return page("Dashboard", f"""

    <div class="hero">
        <span class="hero-tag">YOUR SMART FARMING WORKSPACE</span>
        <h1>Welcome back, {escape(session['user_name'])} 👋</h1>
        <p>
            Your farming insights are just a few clicks away.
            Analyze soil and crop information to generate a machine learning
            fertilizer category prediction.
        </p>
        <a href="/predict" class="btn lime">＋ New Prediction</a>
    </div>

    <div class="page-heading">
        <div class="eyebrow">OVERVIEW</div>
        <h1>Your Dashboard</h1>
        <p>A quick overview of your AgriWise activity.</p>
    </div>

    <div class="stats">

        <div class="stat-card">
            <div class="stat-top">
                <span class="stat-icon">📊</span>
                <span class="status-dot"></span>
            </div>
            <h2>{total}</h2>
            <p>Total Predictions</p>
        </div>

        <div class="stat-card">
            <div class="stat-top">
                <span class="stat-icon">🌱</span>
            </div>
            <h2 style="font-size:19px">{latest_name}</h2>
            <p>Latest Fertilizer Prediction</p>
        </div>

        <div class="stat-card">
            <div class="stat-top">
                <span class="stat-icon">🤖</span>
            </div>
            <h2 style="font-size:19px">{'Model Ready' if model_files_ready() else 'Model Missing'}</h2>
            <p>Machine Learning Status</p>
        </div>

    </div>

    <div class="card">
        <div class="eyebrow">QUICK ACCESS</div>
        <h2>What would you like to do?</h2>
        <p>Choose an action to continue.</p>

        <div class="action-grid">

            <a class="action-card" href="/predict">
                <div class="action-icon">🧪</div>
                <h3>New Fertilizer Prediction</h3>
                <p>Enter soil, nutrient, crop and weather details.</p>
                <span>Start analysis →</span>
            </a>

            <a class="action-card" href="/history">
                <div class="action-icon">📚</div>
                <h3>Prediction History</h3>
                <p>Explore your saved prediction records.</p>
                <span>View history →</span>
            </a>

        </div>
    </div>

    <div class="card">
        <div class="eyebrow">RECENT ACTIVITY</div>
        <h2>Latest Predictions</h2>
        {recent_content}
        <div style="margin-top:17px">
            <a class="btn secondary" href="/history">View all records →</a>
        </div>
    </div>

    <div class="notice">
        <strong>Important:</strong> AgriWise predicts a fertilizer category.
        It does not calculate dosage or guarantee crop yield. Verify
        agricultural decisions using soil testing and local expert guidance.
    </div>

    """)


# =========================================================
# 13. PREDICTION FORM
# =========================================================

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():

    if not model_files_ready():
        return page("Model Unavailable", """
        <div class="card">
            <h2>Machine Learning Model Unavailable</h2>
            <p>Please check your models folder.</p>
            <ul>
                <li>fertilizer_model.pkl</li>
                <li>fertilizer_label_encoder.pkl</li>
                <li>feature_columns.json</li>
            </ul>
        </div>
        """)

    if request.method == "POST":

        values = {}

        try:

            for field, label, help_text, min_val, max_val, step in NUMERIC_FIELDS:

                raw = request.form.get(field, "").strip()

                if not raw:
                    raise ValueError(f"Please enter {label}.")

                number = float(raw)

                if not math.isfinite(number):
                    raise ValueError(f"Invalid value for {label}.")

                if min_val is not None and number < min_val:
                    raise ValueError(f"{label} must be at least {min_val}.")

                if max_val is not None and number > max_val:
                    raise ValueError(f"{label} must not exceed {max_val}.")

                values[field] = number

            for field, label, help_text in TEXT_FIELDS:

                raw = request.form.get(field, "").strip()

                if not raw:
                    raise ValueError(f"Please enter {label}.")

                values[field] = raw

            model, encoder, model_features = load_model()

            sample = pd.DataFrame(
                [{feature: values[feature] for feature in model_features}],
                columns=model_features
            )

            prediction = model.predict(sample)

            fertilizer = str(
                encoder.inverse_transform(
                    prediction.astype(int)
                )[0]
            )

            details = json.dumps(values)

            created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            with connect_db() as con:

                cursor = con.execute("""
                    INSERT INTO predictions(
                        user_id,fertilizer,details,created_at
                    )
                    VALUES(?,?,?,?)
                """, (
                    session["user_id"],
                    fertilizer,
                    details,
                    created_at
                ))

                prediction_id = cursor.lastrowid

            session["latest_prediction_id"] = prediction_id

            return redirect(url_for("prediction_result"))

        except ValueError as error:
            flash(str(error), "warning")

        except Exception:
            app.logger.exception("Prediction failed")
            flash("Prediction failed. Please check your model and input values.", "danger")

    def numeric_inputs(fields):

        html = ""

        for field, label, help_text, min_val, max_val, step in fields:

            min_attr = f'min="{min_val}"' if min_val is not None else ""
            max_attr = f'max="{max_val}"' if max_val is not None else ""

            html += f"""
            <div class="field">
                <label>{escape(label)}</label>
                <input
                    type="number"
                    name="{escape(field)}"
                    step="{escape(step)}"
                    {min_attr}
                    {max_attr}
                    required
                    placeholder="Enter value"
                >
                <div class="field-help">{escape(help_text)}</div>
            </div>
            """

        return html

    def text_inputs(fields):

        html = ""

        for field, label, help_text in fields:

            html += f"""
            <div class="field">
                <label>{escape(label)}</label>
                <input
                    type="text"
                    name="{escape(field)}"
                    required
                    placeholder="Enter {escape(label.lower())}"
                >
                <div class="field-help">{escape(help_text)}</div>
            </div>
            """

        return html

    content = f"""
    <div class="page-heading">
        <div class="eyebrow">INTELLIGENT FARM ANALYSIS</div>
        <h1>New Prediction 🌱</h1>
        <p>Provide your field information to generate a fertilizer category prediction.</p>
    </div>

    <form method="post">

        <section class="form-section">

            <div class="section-heading">
                <div class="section-number">01</div>
                <div>
                    <h2>Soil Characteristics</h2>
                    <p>Enter soil type, pH, moisture and nutrient measurements.</p>
                </div>
            </div>

            <div class="grid">
                {text_inputs(TEXT_FIELDS[0:1])}
                {numeric_inputs(NUMERIC_FIELDS[0:7])}
            </div>

        </section>

        <section class="form-section">

            <div class="section-heading">
                <div class="section-number">02</div>
                <div>
                    <h2>Weather Conditions</h2>
                    <p>Provide the environmental information used by the model.</p>
                </div>
            </div>

            <div class="grid">
                {numeric_inputs(NUMERIC_FIELDS[7:10])}
            </div>

        </section>

        <section class="form-section">

            <div class="section-heading">
                <div class="section-number">03</div>
                <div>
                    <h2>Crop Information</h2>
                    <p>Describe the crop and its current growth stage.</p>
                </div>
            </div>

            <div class="grid">
                {text_inputs(TEXT_FIELDS[1:4])}
            </div>

        </section>

        <section class="form-section">

            <div class="section-heading">
                <div class="section-number">04</div>
                <div>
                    <h2>Farm Management Details</h2>
                    <p>Enter irrigation, previous crop, region and previous-season details.</p>
                </div>
            </div>

            <div class="grid">
                {text_inputs(TEXT_FIELDS[4:])}
                {numeric_inputs(NUMERIC_FIELDS[10:])}
            </div>

        </section>

        <div class="notice">
          
            In particular, enter 1 for fertilizer used last season and 0 for
            not used. Do not guess soil-test measurements.
        </div>

        <div class="form-actions">
            <button type="submit">✳ Generate Prediction</button>
            <a href="/dashboard" class="btn secondary">Cancel</a>
        </div>

    </form>
    """

    return page("New Prediction", content)


# =========================================================
# 14. PREDICTION RESULT
# =========================================================

@app.route("/prediction-result")
@login_required
def prediction_result():

    prediction_id = session.get("latest_prediction_id")

    if not prediction_id:
        flash("No recent prediction found.", "warning")
        return redirect(url_for("dashboard"))

    with connect_db() as con:

        result = con.execute("""
            SELECT fertilizer,created_at
            FROM predictions
            WHERE id=? AND user_id=?
        """, (
            prediction_id,
            session["user_id"]
        )).fetchone()

    if not result:
        flash("Prediction record not found.", "warning")
        return redirect(url_for("dashboard"))

    fertilizer = escape(result["fertilizer"])
    created_at = escape(result["created_at"])

    return page("Prediction Result", f"""

    <div class="page-heading">
        <div class="eyebrow">ANALYSIS COMPLETED</div>
        <h1>Your Prediction Result</h1>
        <p>Your machine learning analysis has been completed successfully.</p>
    </div>

    <section class="result-panel">

        <span class="eyebrow">PREDICTED FERTILIZER CATEGORY</span>

        <div class="result-name">{fertilizer}</div>

        <p>
            This category was predicted using the trained AgriWise
            machine learning model and the information you provided.
        </p>

        <p style="margin-top:15px">
            <strong>Prediction Date:</strong> {created_at}
        </p>

    </section>

    <div class="card">
        <h2>What's next?</h2>
        <p>
            Review the prediction alongside your soil-test report
            and consult a qualified agricultural expert before applying fertilizer.
        </p>

        <div class="form-actions">
            <a class="btn" href="/predict">＋ New Prediction</a>
            <a class="btn secondary" href="/history">View History</a>
            <a class="btn secondary" href="/dashboard">Dashboard</a>
        </div>
    </div>

    <div class="notice">
        <strong>Model limitation:</strong> This is a fertilizer category
        prediction, not a recommended dosage. It does not guarantee
        crop yield or replace professional agricultural advice.
    </div>

    """)


# =========================================================
# 15. PREDICTION HISTORY
# =========================================================

@app.route("/history")
@login_required
def history():

    with connect_db() as con:

        rows = con.execute("""
            SELECT id,fertilizer,details,created_at
            FROM predictions
            WHERE user_id=?
            ORDER BY id DESC
        """, (session["user_id"],)).fetchall()

    table_rows = ""

    for row in rows:

        try:
            details = json.loads(row["details"])
        except (TypeError, json.JSONDecodeError):
            details = {}

        details_html = "".join(
            f"<strong>{escape(str(key))}:</strong> {escape(str(value))}<br>"
            for key, value in details.items()
        )

        table_rows += f"""
        <tr>
            <td>#{row['id']}</td>
            <td><strong>{escape(row['fertilizer'])}</strong></td>
            <td>{escape(row['created_at'])}</td>
            <td>
                <details>
                    <summary>View Inputs</summary>
                    <div style="padding:12px;line-height:1.9">
                        {details_html}
                    </div>
                </details>
            </td>
        </tr>
        """

    if not table_rows:

        table_rows = """
        <tr>
            <td colspan="4">
                No prediction records found. Create your first prediction!
            </td>
        </tr>
        """

    return page("Prediction History", f"""

    <div class="page-heading">
        <div class="eyebrow">YOUR FARM RECORDS</div>
        <h1>Prediction History</h1>
        <p>Review your previous fertilizer category predictions.</p>
    </div>

    <div class="card">

        <div class="table-wrap">
            <table>
                <tr>
                    <th>Prediction ID</th>
                    <th>Fertilizer Category</th>
                    <th>Date</th>
                    <th>Input Details</th>
                </tr>

                {table_rows}

            </table>
        </div>

        <div style="margin-top:20px">
            <a href="/predict" class="btn">＋ New Prediction</a>
        </div>

    </div>

    """)


# =========================================================
# 16. ADMIN DASHBOARD
# =========================================================

@app.route("/admin")
@admin_required
def admin_dashboard():

    with connect_db() as con:

        total_users = con.execute("""
            SELECT COUNT(*) FROM users WHERE role='farmer'
        """).fetchone()[0]

        active_users = con.execute("""
            SELECT COUNT(*) FROM users
            WHERE role='farmer' AND is_active=1
        """).fetchone()[0]

        total_predictions = con.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]

        recent = con.execute("""
            SELECT p.fertilizer,p.created_at,u.name,u.email
            FROM predictions p
            JOIN users u ON p.user_id=u.id
            ORDER BY p.id DESC LIMIT 10
        """).fetchall()

        counts = con.execute("""
            SELECT fertilizer,COUNT(*) AS total
            FROM predictions
            GROUP BY fertilizer
            ORDER BY total DESC
        """).fetchall()

    recent_html = "".join(
        f"""
        <tr>
            <td>{escape(row['name'])}</td>
            <td>{escape(row['email'])}</td>
            <td><strong>{escape(row['fertilizer'])}</strong></td>
            <td>{escape(row['created_at'])}</td>
        </tr>
        """
        for row in recent
    ) or '<tr><td colspan="4">No records found.</td></tr>'

    count_html = "".join(
        f"""
        <tr>
            <td>{escape(row['fertilizer'])}</td>
            <td><strong>{row['total']}</strong></td>
        </tr>
        """
        for row in counts
    ) or '<tr><td colspan="2">No data found.</td></tr>'

    return page("Admin Overview", f"""

    <div class="page-heading">
        <div class="eyebrow">SYSTEM ADMINISTRATION</div>
        <h1>Admin Overview ⚙️</h1>
        <p>Monitor platform activity and registered farmer accounts.</p>
    </div>

    <div class="stats">

        <div class="stat-card">
            <div class="stat-top"><span class="stat-icon">👨‍🌾</span></div>
            <h2>{total_users}</h2>
            <p>Total Farmers</p>
        </div>

        <div class="stat-card">
            <div class="stat-top"><span class="stat-icon">✅</span></div>
            <h2>{active_users}</h2>
            <p>Active Farmers</p>
        </div>

        <div class="stat-card">
            <div class="stat-top"><span class="stat-icon">📊</span></div>
            <h2>{total_predictions}</h2>
            <p>Total Predictions</p>
        </div>

    </div>

    <div class="card">
        <div class="eyebrow">ADMIN TOOLS</div>
        <h2>Manage Your Platform</h2>

        <div class="action-grid">

            <a href="/admin/users" class="action-card">
                <div class="action-icon">👥</div>
                <h3>Farmer Accounts</h3>
                <p>View and manage registered farmers.</p>
                <span>Manage users →</span>
            </a>

            <a href="/admin/predictions" class="action-card">
                <div class="action-icon">📈</div>
                <h3>Prediction Records</h3>
                <p>Review predictions submitted by all farmers.</p>
                <span>View records →</span>
            </a>

        </div>
    </div>

    <div class="card">
        <h2>Fertilizer Category Statistics</h2>
        <div class="table-wrap">
            <table>
                <tr><th>Fertilizer Category</th><th>Total Predictions</th></tr>
                {count_html}
            </table>
        </div>
    </div>

    <div class="card">
        <h2>Recent Platform Activity</h2>
        <div class="table-wrap">
            <table>
                <tr>
                    <th>Farmer</th>
                    <th>Email</th>
                    <th>Fertilizer</th>
                    <th>Date</th>
                </tr>
                {recent_html}
            </table>
        </div>
    </div>

    """)


# =========================================================
# 17. ADMIN - FARMER MANAGEMENT
# =========================================================

@app.route("/admin/users")
@admin_required
def admin_users():

    with connect_db() as con:

        users = con.execute("""
            SELECT id,name,email,role,is_active
            FROM users
            ORDER BY id DESC
        """).fetchall()

    rows = ""

    for user in users:

        status = (
            '<span style="color:#31804b;font-weight:800">● Active</span>'
            if user["is_active"]
            else '<span style="color:#b84d43;font-weight:800">● Inactive</span>'
        )

        action = ""

        if user["role"] != "admin":

            action = f"""
            <form method="post"
                  action="/admin/users/{user['id']}/toggle"
                  onsubmit="return confirm('Change this account status?')">

                <button type="submit"
                    class="{'danger' if user['is_active'] else ''}">
                    {'Deactivate' if user['is_active'] else 'Activate'}
                </button>

            </form>
            """

        rows += f"""
        <tr>
            <td>#{user['id']}</td>
            <td><strong>{escape(user['name'])}</strong></td>
            <td>{escape(user['email'])}</td>
            <td>{escape(user['role'])}</td>
            <td>{status}</td>
            <td>{action}</td>
        </tr>
        """

    return page("Manage Farmers", f"""

    <div class="page-heading">
        <div class="eyebrow">ADMINISTRATION</div>
        <h1>Farmer Management</h1>
        <p>View registered accounts and manage farmer access.</p>
    </div>

    <div class="card">
        <div class="table-wrap">
            <table>
                <tr>
                    <th>ID</th>
                    <th>Name</th>
                    <th>Email</th>
                    <th>Role</th>
                    <th>Status</th>
                    <th>Action</th>
                </tr>
                {rows}
            </table>
        </div>
    </div>

    """)


@app.route("/admin/users/<int:user_id>/toggle", methods=["POST"])
@admin_required
def toggle_user(user_id):

    if user_id == session["user_id"]:
        flash("You cannot change your own account status.", "warning")
        return redirect(url_for("admin_users"))

    with connect_db() as con:

        user = con.execute(
            "SELECT role,is_active FROM users WHERE id=?",
            (user_id,)
        ).fetchone()

        if not user:
            flash("User not found.", "danger")

        elif user["role"] == "admin":
            flash("Admin accounts cannot be changed here.", "warning")

        else:

            new_status = 0 if user["is_active"] else 1

            con.execute(
                "UPDATE users SET is_active=? WHERE id=?",
                (new_status, user_id)
            )

            flash("Farmer account status updated.", "success")

    return redirect(url_for("admin_users"))


# =========================================================
# 18. ADMIN - ALL PREDICTIONS
# =========================================================

@app.route("/admin/predictions")
@admin_required
def admin_predictions():

    with connect_db() as con:

        records = con.execute("""
            SELECT p.id,p.fertilizer,p.details,p.created_at,
                   u.name,u.email
            FROM predictions p
            JOIN users u ON p.user_id=u.id
            ORDER BY p.id DESC
        """).fetchall()

    rows = ""

    for record in records:

        try:
            details = json.loads(record["details"])
        except (TypeError, json.JSONDecodeError):
            details = {}

        detail_html = "".join(
            f"<strong>{escape(str(key))}:</strong> {escape(str(value))}<br>"
            for key, value in details.items()
        )

        rows += f"""
        <tr>
            <td>#{record['id']}</td>
            <td>{escape(record['name'])}</td>
            <td>{escape(record['email'])}</td>
            <td><strong>{escape(record['fertilizer'])}</strong></td>
            <td>{escape(record['created_at'])}</td>
            <td>
                <details>
                    <summary>View</summary>
                    <div style="padding:10px;line-height:1.8">
                        {detail_html}
                    </div>
                </details>
            </td>
        </tr>
        """

    if not rows:
        rows = '<tr><td colspan="6">No prediction records found.</td></tr>'

    return page("All Predictions", f"""

    <div class="page-heading">
        <div class="eyebrow">SYSTEM RECORDS</div>
        <h1>All Predictions</h1>
        <p>Review fertilizer predictions generated by registered farmers.</p>
    </div>

    <div class="card">
        <div class="table-wrap">
            <table>
                <tr>
                    <th>ID</th>
                    <th>Farmer</th>
                    <th>Email</th>
                    <th>Fertilizer</th>
                    <th>Date</th>
                    <th>Details</th>
                </tr>

                {rows}

            </table>
        </div>
    </div>

    """)


# =========================================================
# 19. ERROR HANDLING
# =========================================================

@app.errorhandler(404)
def not_found(error):

    return page("Page Not Found", """
    <div class="card">
        <h2>404 - Page Not Found</h2>
        <p>The page you are looking for does not exist.</p>
        <a href="/" class="btn">Go Home</a>
    </div>
    """), 404


@app.errorhandler(500)
def server_error(error):

    app.logger.exception("Internal server error")

    return page("Server Error", """
    <div class="card">
        <h2>Something went wrong.</h2>
        <p>Please return to the dashboard and try again.</p>
        <a href="/" class="btn">Go Home</a>
    </div>
    """), 500


# =========================================================
# 20. START APPLICATION
# =========================================================

if __name__ == "__main__":
    app.run(debug=True)
