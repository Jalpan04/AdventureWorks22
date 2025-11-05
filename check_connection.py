# check_connection.py
"""
Check connection to AdventureWorks database.
Reads DB credentials from .env file:
DB_DRIVER, DB_SERVER, DB_DATABASE, DB_USER, DB_PASSWORD
"""

import os
import sys
from dotenv import load_dotenv
import pyodbc

load_dotenv()

def get_conn_string():
    driver = os.getenv("DB_DRIVER")
    server = os.getenv("DB_SERVER")
    database = os.getenv("DB_DATABASE")
    user = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")

    if not all([driver, server, database, user, password]):
        missing = [k for k,v in {
            "DB_DRIVER": driver, "DB_SERVER": server, "DB_DATABASE": database,
            "DB_USER": user, "DB_PASSWORD": password
        }.items() if not v]
        raise RuntimeError(f"Missing environment variables: {missing}")

    # If values contain surrounding quotes (from some .env exports), strip them
    driver = driver.strip('"').strip("'")
    server = server.strip('"').strip("'")
    database = database.strip('"').strip("'")
    user = user.strip('"').strip("'")
    password = password.strip('"').strip("'")

    conn_str = f"DRIVER={driver};SERVER={server};DATABASE={database};UID={user};PWD={password}"
    return conn_str

def test_connection():
    conn_str = get_conn_string()
    print("Attempting connection using connection string:")
    print(conn_str)
    try:
        conn = pyodbc.connect(conn_str, timeout=5)
    except Exception as e:
        print("Connection failed. Error:")
        print(e)
        return 1

    try:
        cur = conn.cursor()
        # Simple server/database metadata query depending on SQL Server
        # Try to fetch top 5 table names from INFORMATION_SCHEMA.TABLES
        cur.execute("SELECT TOP 5 TABLE_SCHEMA, TABLE_NAME FROM INFORMATION_SCHEMA.TABLES;")
        rows = cur.fetchall()
        print("Connection successful. Sample tables:")
        for r in rows:
            print(f"{r.TABLE_SCHEMA}.{r.TABLE_NAME}")
        cur.close()
        conn.close()
        return 0
    except Exception as e:
        print("Connected but test query failed. Error:")
        print(e)
        try:
            conn.close()
        except:
            pass
        return 2

if __name__ == "__main__":
    code = test_connection()
    sys.exit(code)
