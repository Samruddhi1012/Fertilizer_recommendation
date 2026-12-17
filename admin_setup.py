
import sqlite3
import os
from getpass import getpass
from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "agriwise.db")

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# Check whether the role column already exists
cursor.execute("PRAGMA table_info(users)")
columns = [column[1] for column in cursor.fetchall()]

if "role" not in columns:
    cursor.execute("""
        ALTER TABLE users
        ADD COLUMN role TEXT NOT NULL DEFAULT 'farmer'
    """)
    print("Role column added successfully.")
else:
    print("Role column already exists.")

# Get admin details securely
print("\n--- Create AgriWise Admin Account ---")

name = input("Enter admin name: ").strip()
email = input("Enter admin email: ").strip().lower()
password = getpass("Enter admin password: ")
confirm_password = getpass("Confirm admin password: ")

if not name or not email or not password:
    print("All fields are required.")
elif password != confirm_password:
    print("Passwords do not match.")
else:
    password_hash = generate_password_hash(password)

    cursor.execute(
        "SELECT id FROM users WHERE email = ?",
        (email,)
    )
    existing_user = cursor.fetchone()

    if existing_user:
        cursor.execute("""
            UPDATE users
            SET name = ?, password = ?, role = 'admin'
            WHERE email = ?
        """, (name, password_hash, email))

        print("Existing account updated to admin.")
    else:
        cursor.execute("""
            INSERT INTO users (name, email, password, role)
            VALUES (?, ?, ?, 'admin')
        """, (name, email, password_hash))

        print("Admin account created successfully!")

    conn.commit()

conn.close()
print("\nAdmin setup finished.")
