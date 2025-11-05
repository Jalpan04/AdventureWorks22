# cognitive_map.py
"""
Extract a cognitive map of the AdventureWorks database and write it to JSON.

Outputs file: adventureworks_cognitive_map.json
"""

import os
import json
from dotenv import load_dotenv
import pyodbc

load_dotenv()

OUTPUT_FILENAME = "adventureworks_cognitive_map.json"

def get_connection():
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

    driver = driver.strip('"').strip("'")
    server = server.strip('"').strip("'")
    database = database.strip('"').strip("'")
    user = user.strip('"').strip("'")
    password = password.strip('"').strip("'")

    conn_str = f"DRIVER={driver};SERVER={server};DATABASE={database};UID={user};PWD={password}"
    return pyodbc.connect(conn_str)

def fetch_tables(cursor):
    sql = """
    SELECT TABLE_SCHEMA, TABLE_NAME
    FROM INFORMATION_SCHEMA.TABLES
    WHERE TABLE_TYPE = 'BASE TABLE'
    ORDER BY TABLE_SCHEMA, TABLE_NAME;
    """
    cursor.execute(sql)
    return [dict(TABLE_SCHEMA=row.TABLE_SCHEMA, TABLE_NAME=row.TABLE_NAME) for row in cursor.fetchall()]

def fetch_columns(cursor):
    sql = """
    SELECT TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME, ORDINAL_POSITION,
           DATA_TYPE, IS_NULLABLE, CHARACTER_MAXIMUM_LENGTH, COLUMN_DEFAULT
    FROM INFORMATION_SCHEMA.COLUMNS
    ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION;
    """
    cursor.execute(sql)
    cols = []
    for r in cursor.fetchall():
        cols.append({
            "table_schema": r.TABLE_SCHEMA,
            "table_name": r.TABLE_NAME,
            "column_name": r.COLUMN_NAME,
            "ordinal_position": int(r.ORDINAL_POSITION) if r.ORDINAL_POSITION is not None else None,
            "data_type": r.DATA_TYPE,
            "is_nullable": r.IS_NULLABLE,
            "max_length": int(r.CHARACTER_MAXIMUM_LENGTH) if r.CHARACTER_MAXIMUM_LENGTH is not None else None,
            "column_default": r.COLUMN_DEFAULT
        })
    return cols

def fetch_primary_keys(cursor):
    sql = """
    SELECT
      KCU.TABLE_SCHEMA,
      KCU.TABLE_NAME,
      KCU.COLUMN_NAME,
      KCU.CONSTRAINT_NAME,
      KCU.ORDINAL_POSITION
    FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS TC
    JOIN INFORMATION_SCHEMA.KEY_COLUMN_USAGE KCU
      ON TC.CONSTRAINT_NAME = KCU.CONSTRAINT_NAME
     AND TC.TABLE_SCHEMA = KCU.TABLE_SCHEMA
    WHERE TC.CONSTRAINT_TYPE = 'PRIMARY KEY'
    ORDER BY KCU.TABLE_SCHEMA, KCU.TABLE_NAME, KCU.ORDINAL_POSITION;
    """
    cursor.execute(sql)
    pks = []
    for r in cursor.fetchall():
        pks.append({
            "table_schema": r.TABLE_SCHEMA,
            "table_name": r.TABLE_NAME,
            "column_name": r.COLUMN_NAME,
            "constraint_name": r.CONSTRAINT_NAME,
            "ordinal_position": int(r.ORDINAL_POSITION) if r.ORDINAL_POSITION is not None else None
        })
    return pks

def fetch_foreign_keys(cursor):
    # Using sys.foreign_key_columns for SQL Server
    sql = """
    SELECT
      sch_parent.name as parent_schema,
      tp.name as parent_table,
      cp.name as parent_column,
      sch_ref.name as ref_schema,
      tr.name as ref_table,
      cr.name as ref_column,
      fk.name as fk_name
    FROM sys.foreign_key_columns fkc
    JOIN sys.foreign_keys fk ON fkc.constraint_object_id = fk.object_id
    JOIN sys.tables tp ON fkc.parent_object_id = tp.object_id
    JOIN sys.schemas sch_parent ON tp.schema_id = sch_parent.schema_id
    JOIN sys.columns cp ON fkc.parent_object_id = cp.object_id AND fkc.parent_column_id = cp.column_id
    JOIN sys.tables tr ON fkc.referenced_object_id = tr.object_id
    JOIN sys.schemas sch_ref ON tr.schema_id = sch_ref.schema_id
    JOIN sys.columns cr ON fkc.referenced_object_id = cr.object_id AND fkc.referenced_column_id = cr.column_id
    ORDER BY sch_parent.name, tp.name;
    """
    cursor.execute(sql)
    fks = []
    for r in cursor.fetchall():
        fks.append({
            "parent_schema": r.parent_schema,
            "parent_table": r.parent_table,
            "parent_column": r.parent_column,
            "ref_schema": r.ref_schema,
            "ref_table": r.ref_table,
            "ref_column": r.ref_column,
            "fk_name": r.fk_name
        })
    return fks

def estimate_row_counts(cursor, schema, table):
    """Try to get an estimate of row count using sys.partitions.
       Returns int or None if fails.
    """
    try:
        sql = """
        SELECT SUM(p.rows) as row_count
        FROM sys.partitions p
        JOIN sys.objects o ON p.object_id = o.object_id
        JOIN sys.schemas s ON o.schema_id = s.schema_id
        WHERE o.name = ? AND s.name = ? AND p.index_id IN (0,1);
        """
        cursor.execute(sql, (table, schema))
        r = cursor.fetchone()
        if r and r.row_count is not None:
            return int(r.row_count)
    except Exception:
        return None
    return None

def build_map():
    conn = get_connection()
    cur = conn.cursor()
    try:
        tables = fetch_tables(cur)
        columns = fetch_columns(cur)
        pks = fetch_primary_keys(cur)
        fks = fetch_foreign_keys(cur)

        # Build base structure
        tree = {}
        for t in tables:
            schema = t['TABLE_SCHEMA']
            table = t['TABLE_NAME']
            tree.setdefault(schema, {})[table] = {
                "columns": [],
                "primary_key": [],
                "foreign_keys": [],
                "row_count_estimate": None
            }

        for c in columns:
            schema = c['table_schema']
            table = c['table_name']
            if schema in tree and table in tree[schema]:
                tree[schema][table]['columns'].append({
                    "name": c['column_name'],
                    "ordinal": c['ordinal_position'],
                    "data_type": c['data_type'],
                    "is_nullable": c['is_nullable'],
                    "max_length": c['max_length'],
                    "default": c['column_default']
                })

        for pk in pks:
            schema = pk['table_schema']
            table = pk['table_name']
            if schema in tree and table in tree[schema]:
                tree[schema][table]['primary_key'].append(pk['column_name'])

        for fk in fks:
            parent_schema = fk['parent_schema']
            parent_table = fk['parent_table']
            if parent_schema in tree and parent_table in tree[parent_schema]:
                tree[parent_schema][parent_table]['foreign_keys'].append({
                    "fk_name": fk['fk_name'],
                    "column": fk['parent_column'],
                    "references": {
                        "schema": fk['ref_schema'],
                        "table": fk['ref_table'],
                        "column": fk['ref_column']
                    }
                })

        # Optionally add estimated row counts (may be helpful)
        for schema, tables in tree.items():
            for table_name in tables:
                rc = estimate_row_counts(cur, schema, table_name)
                tree[schema][table_name]['row_count_estimate'] = rc

        return tree
    finally:
        cur.close()
        conn.close()

def write_json(mapping, filename=OUTPUT_FILENAME):
    with open(filename, "w", encoding="utf8") as fh:
        json.dump(mapping, fh, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    mapping = build_map()
    write_json(mapping)
    print(f"Wrote cognitive map to: {OUTPUT_FILENAME}")
