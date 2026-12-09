"""ITUC301 - Data Engineering: Practical Set 1.

Online data ingestion, profiling, automated quality validation,
and SQLite storage for REST APIs (users, posts) and online CSV (tips.csv).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "delivery_lab.db"
TIPS_CSV_PATH = BASE_DIR / "tips.csv"
REJECTED_CSV_PATH = BASE_DIR / "rejected_records.csv"
REPORT_CSV_PATH = BASE_DIR / "ingestion_report.csv"

USERS_URL = "https://jsonplaceholder.typicode.com/users"
POSTS_URL = "https://jsonplaceholder.typicode.com/posts"
TIPS_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 70}")
    print(title)
    print("=" * 70)


def record_environment_versions() -> None:
    """Task 1: Display Python and library versions."""
    print_section("TASK 1 - WORKSPACE & ENVIRONMENT VERSIONS")
    print(f"Project Folder : {BASE_DIR}")
    print(f"Python Version : {sys.version.split()[0]} ({sys.executable})")
    print(f"requests       : {requests.__version__}")
    print(f"pandas         : {pd.__version__}")
    print(f"sqlite3        : {sqlite3.sqlite_version} (built into Python)")


def fetch_with_retry(
    url: str, source_name: str, timeout: int = 30, max_attempts: int = 3
) -> requests.Response:
    """Send a GET request with retries and verify HTTP 200 status."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, timeout=timeout)
            print(f"[{source_name}] GET {url} -> HTTP {response.status_code}")
            if response.status_code != 200:
                raise RuntimeError(
                    f"Failed to fetch {source_name}: HTTP {response.status_code}"
                )
            return response
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_attempts:
                print(
                    f"[{source_name}] Attempt {attempt}/{max_attempts} failed ({exc}); retrying..."
                )
                time.sleep(2 * attempt)
    raise RuntimeError(
        f"Failed to fetch {source_name} after {max_attempts} attempts"
    ) from last_exc


def fetch_api_json(url: str, source_name: str, timeout: int = 30) -> pd.DataFrame:
    """Fetch a JSON REST API endpoint, verify HTTP 200, and flatten nested objects."""
    response = fetch_with_retry(url, source_name, timeout=timeout)
    payload = response.json()
    # json_normalize flattens nested dicts (e.g. address.city, address.geo.lat, company.name).
    df = pd.json_normalize(payload)
    df.columns = [str(col).replace(".", "_") for col in df.columns]
    return df


def download_csv(url: str, dest_path: Path, timeout: int = 30) -> pd.DataFrame:
    """Download a CSV file, verify HTTP 200, save locally, and load as DataFrame."""
    response = fetch_with_retry(url, "tips_csv", timeout=timeout)
    dest_path.write_bytes(response.content)
    print(f"[tips_csv] Saved downloaded file to {dest_path.name}")
    return pd.read_csv(dest_path)


def profile_dataset(df: pd.DataFrame, name: str) -> None:
    """Task 3: Display rows, columns, data types, missing values, and duplicates."""
    print(f"\n--- Profile: {name} ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    print("Column Data Types & Missing Values:")
    profile_df = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "blank_text_count": [
                int(df[col].astype(str).str.strip().eq("").sum())
                if df[col].dtype == object or pd.api.types.is_string_dtype(df[col])
                else 0
                for col in df.columns
            ],
        }
    )
    print(profile_df.to_string())
    print(f"Exact duplicate rows: {int(df.duplicated().sum())}")


def is_blank(value: Any) -> bool:
    """Return True if a value is NaN/None or whitespace-only text."""
    if pd.isna(value):
        return True
    return str(value).strip() == ""


def parse_positive_int(value: Any) -> int | None:
    """Parse value as a positive integer, returning None if invalid."""
    if pd.isna(value):
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return num if num > 0 else None


def check_required_columns(
    df: pd.DataFrame, required_cols: list[str], source_name: str
) -> list[str]:
    """Return any missing required columns and print verification result."""
    missing = [col for col in required_cols if col not in df.columns]
    status = "OK" if not missing else f"MISSING {missing}"
    print(f"[{source_name}] Required columns check {required_cols}: {status}")
    return missing


def validate_users(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Validate API user records (practice customer data)."""
    required = ["id", "name", "email"]
    missing_cols = check_required_columns(df, required, "api_users")

    accepted_indices: list[int] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for idx, row in df.iterrows():
        reasons: list[tuple[str, str]] = []
        if missing_cols:
            reasons.append(("missing_schema_field", f"Missing columns: {missing_cols}"))

        user_id = parse_positive_int(row.get("id"))
        if user_id is None:
            reasons.append(("invalid_id", f"Invalid or missing id: {row.get('id')}"))
        elif user_id in seen_ids:
            reasons.append(("duplicate_id", f"Duplicate user id: {user_id}"))
        else:
            seen_ids.add(user_id)

        if is_blank(row.get("name")):
            reasons.append(("blank_or_missing_value", "Blank or missing name"))

        email_val = row.get("email")
        if is_blank(email_val):
            reasons.append(("blank_or_missing_value", "Blank or missing email"))
        elif not EMAIL_PATTERN.match(str(email_val).strip()):
            reasons.append(("invalid_email", f"Invalid email format: {email_val}"))

        if reasons:
            rejected.append(
                {
                    "source_name": "api_users",
                    "record_identifier": str(row.get("id", idx)),
                    "raw_record": json.dumps(row.to_dict(), default=str),
                    "reason_category": "; ".join(sorted({cat for cat, _ in reasons})),
                    "rejection_reason": "; ".join(msg for _, msg in reasons),
                }
            )
        else:
            accepted_indices.append(idx)

    return df.loc[accepted_indices].copy(), rejected


def validate_posts(
    df: pd.DataFrame, valid_user_ids: set[int]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Validate API post records."""
    required = ["id", "userId", "title", "body"]
    missing_cols = check_required_columns(df, required, "api_posts")

    accepted_indices: list[int] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for idx, row in df.iterrows():
        reasons: list[tuple[str, str]] = []
        if missing_cols:
            reasons.append(("missing_schema_field", f"Missing columns: {missing_cols}"))

        post_id = parse_positive_int(row.get("id"))
        if post_id is None:
            reasons.append(("invalid_id", f"Invalid or missing post id: {row.get('id')}"))
        elif post_id in seen_ids:
            reasons.append(("duplicate_id", f"Duplicate post id: {post_id}"))
        else:
            seen_ids.add(post_id)

        user_id = parse_positive_int(row.get("userId"))
        if user_id is None:
            reasons.append(("invalid_foreign_key", f"Invalid userId: {row.get('userId')}"))
        elif valid_user_ids and user_id not in valid_user_ids:
            reasons.append(
                ("orphan_foreign_key", f"userId {user_id} not in accepted users")
            )

        for text_col in ("title", "body"):
            if is_blank(row.get(text_col)):
                reasons.append(("blank_or_missing_value", f"Blank or missing {text_col}"))

        if reasons:
            rejected.append(
                {
                    "source_name": "api_posts",
                    "record_identifier": str(row.get("id", idx)),
                    "raw_record": json.dumps(row.to_dict(), default=str),
                    "reason_category": "; ".join(sorted({cat for cat, _ in reasons})),
                    "rejection_reason": "; ".join(msg for _, msg in reasons),
                }
            )
        else:
            accepted_indices.append(idx)

    return df.loc[accepted_indices].copy(), rejected


def validate_tips(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Validate tips.csv records: missing values, blank text, and numeric parsing."""
    required = ["total_bill", "tip", "sex", "smoker", "day", "time", "size"]
    missing_cols = check_required_columns(df, required, "tips_csv")

    numeric_cols = ["total_bill", "tip", "size"]
    text_cols = ["sex", "smoker", "day", "time"]

    # Coerce numeric columns on a copy to verify every value can be interpreted as a number.
    parsed_numeric = {
        col: pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series()
        for col in numeric_cols
    }

    accepted_indices: list[int] = []
    rejected: list[dict[str, Any]] = []

    for idx, row in df.iterrows():
        reasons: list[tuple[str, str]] = []
        if missing_cols:
            reasons.append(("missing_schema_field", f"Missing columns: {missing_cols}"))

        for col in numeric_cols:
            raw_val = row.get(col)
            num_val = parsed_numeric[col].loc[idx] if col in df.columns else None
            if pd.isna(raw_val) or pd.isna(num_val):
                reasons.append(
                    ("non_numeric_or_missing", f"Non-numeric or missing {col}: {raw_val}")
                )
            elif col in ("total_bill", "size") and num_val <= 0:
                reasons.append(
                    ("invalid_numeric_range", f"{col} must be > 0, got {num_val}")
                )
            elif col == "tip" and num_val < 0:
                reasons.append(
                    ("invalid_numeric_range", f"tip must be >= 0, got {num_val}")
                )

        for col in text_cols:
            if is_blank(row.get(col)):
                reasons.append(("blank_or_missing_value", f"Blank or missing {col}"))

        if reasons:
            rejected.append(
                {
                    "source_name": "tips_csv",
                    "record_identifier": f"row_{idx}",
                    "raw_record": json.dumps(row.to_dict(), default=str),
                    "reason_category": "; ".join(sorted({cat for cat, _ in reasons})),
                    "rejection_reason": "; ".join(msg for _, msg in reasons),
                }
            )
        else:
            accepted_indices.append(idx)

    accepted_df = df.loc[accepted_indices].copy()
    for col in numeric_cols:
        if col in accepted_df.columns:
            accepted_df[col] = pd.to_numeric(accepted_df[col])
    return accepted_df, rejected


def store_in_sqlite(
    db_path: Path,
    users_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    tips_df: pd.DataFrame,
    rejected_df: pd.DataFrame,
) -> None:
    """Task 4: Create SQLite tables, insert accepted/rejected rows, and verify with SQL."""
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        for table in ("api_users", "api_posts", "tips_data", "rejected_records"):
            cursor.execute(f"DROP TABLE IF EXISTS {table}")

        cursor.execute(
            """
            CREATE TABLE api_users (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                username TEXT,
                email TEXT NOT NULL,
                phone TEXT,
                website TEXT,
                address_street TEXT,
                address_suite TEXT,
                address_city TEXT,
                address_zipcode TEXT,
                address_geo_lat TEXT,
                address_geo_lng TEXT,
                company_name TEXT,
                company_catchPhrase TEXT,
                company_bs TEXT
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE api_posts (
                id INTEGER PRIMARY KEY,
                userId INTEGER NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                FOREIGN KEY (userId) REFERENCES api_users(id)
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE tips_data (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                total_bill REAL NOT NULL,
                tip REAL NOT NULL,
                sex TEXT NOT NULL,
                smoker TEXT NOT NULL,
                day TEXT NOT NULL,
                time TEXT NOT NULL,
                size INTEGER NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE rejected_records (
                rejection_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_name TEXT NOT NULL,
                record_identifier TEXT,
                raw_record TEXT NOT NULL,
                reason_category TEXT NOT NULL,
                rejection_reason TEXT NOT NULL
            )
            """
        )

        users_df.to_sql("api_users", conn, if_exists="append", index=False)
        posts_df.to_sql("api_posts", conn, if_exists="append", index=False)
        tips_df.to_sql("tips_data", conn, if_exists="append", index=False)
        if not rejected_df.empty:
            rejected_df.to_sql("rejected_records", conn, if_exists="append", index=False)

        conn.commit()

        print("\nSQLite Verification Queries:")
        for table in ("api_users", "api_posts", "tips_data", "rejected_records"):
            count = cursor.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"\nTable '{table}' -> Row Count: {count}")
            sample = pd.read_sql_query(f"SELECT * FROM {table} LIMIT 3", conn)
            if sample.empty:
                print("(no rows)")
            else:
                print(sample.to_string(index=False))


def build_ingestion_report(
    source_stats: list[tuple[str, int, int, list[dict[str, Any]]]]
) -> pd.DataFrame:
    """Task 5: Build summary ingestion report DataFrame."""
    rows = []
    for source_name, received, accepted, rejected in source_stats:
        categories = sorted(
            {
                cat.strip()
                for item in rejected
                for cat in item["reason_category"].split(";")
                if cat.strip()
            }
        )
        rows.append(
            {
                "source_name": source_name,
                "records_received": received,
                "accepted_records": accepted,
                "rejected_records": len(rejected),
                "reason_categories": ", ".join(categories) if categories else "None",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Execute Tasks 1-5 end-to-end."""
    record_environment_versions()

    print_section("TASK 2 - COLLECT DATA FROM ONLINE SOURCES")
    users_df = fetch_api_json(USERS_URL, "api_users")
    posts_df = fetch_api_json(POSTS_URL, "api_posts")
    tips_df = download_csv(TIPS_URL, TIPS_CSV_PATH)

    for label, df in (
        ("api_users", users_df),
        ("api_posts", posts_df),
        ("tips_csv", tips_df),
    ):
        print(f"\n[{label}] Records collected: {len(df)}")
        print(f"[{label}] Columns ({len(df.columns)}): {list(df.columns)}")
        print(f"[{label}] First 5 records:")
        print(df.head(5).to_string(index=False))

    print_section("TASK 3 - PROFILE AND VALIDATE DATA")
    profile_dataset(users_df, "api_users")
    profile_dataset(posts_df, "api_posts")
    profile_dataset(tips_df, "tips_csv")

    print("\nRunning validation rules...")
    accepted_users, rejected_users = validate_users(users_df)
    valid_user_ids = (
        set(accepted_users["id"].astype(int).tolist())
        if not accepted_users.empty
        else set()
    )
    accepted_posts, rejected_posts = validate_posts(posts_df, valid_user_ids)
    accepted_tips, rejected_tips = validate_tips(tips_df)

    all_rejected = rejected_users + rejected_posts + rejected_tips
    rejected_columns = [
        "source_name",
        "record_identifier",
        "raw_record",
        "reason_category",
        "rejection_reason",
    ]
    rejected_df = pd.DataFrame(all_rejected, columns=rejected_columns)
    rejected_df.to_csv(REJECTED_CSV_PATH, index=False)

    print(
        f"\nValidation Summary:"
        f"\n  api_users -> accepted: {len(accepted_users)}, rejected: {len(rejected_users)}"
        f"\n  api_posts -> accepted: {len(accepted_posts)}, rejected: {len(rejected_posts)}"
        f"\n  tips_csv  -> accepted: {len(accepted_tips)}, rejected: {len(rejected_tips)}"
    )

    print_section("TASK 4 - STORE ACCEPTED DATA IN SQLITE")
    store_in_sqlite(
        DB_PATH,
        accepted_users,
        accepted_posts,
        accepted_tips,
        rejected_df,
    )
    print(f"\nSaved SQLite database to: {DB_PATH}")
    print(f"Saved rejected records CSV to: {REJECTED_CSV_PATH}")

    print_section("TASK 5 - PRODUCE MINI INGESTION REPORT")
    report_df = build_ingestion_report(
        [
            ("api_users", len(users_df), len(accepted_users), rejected_users),
            ("api_posts", len(posts_df), len(accepted_posts), rejected_posts),
            ("tips_csv", len(tips_df), len(accepted_tips), rejected_tips),
        ]
    )
    report_df.to_csv(REPORT_CSV_PATH, index=False)
    print(report_df.to_string(index=False))
    print(f"\nSaved ingestion report to: {REPORT_CSV_PATH}")


if __name__ == "__main__":
    main()
