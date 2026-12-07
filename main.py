from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
from time import perf_counter
import tracemalloc

import duckdb
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
OUT.mkdir(exist_ok=True)

def timed(label, action):
    start = perf_counter()
    result = action()
    print(f"{label}: {perf_counter() - start:.4f} s")
    return result

def measured(label, action):
    tracemalloc.start()
    try:
        result = timed(label, action)
        print(f"Peak traced Python allocations: {tracemalloc.get_traced_memory()[1]:,} bytes")
        return result
    finally:
        tracemalloc.stop()

def print_rows(conn, sql, labels):
    for row in conn.execute(sql):
        print()
        for label, value in zip(labels, row, strict=True):
            print(f"{label}: {value}")

# 1. SQLite: Schools и Teachers
test = OUT / "test.db"
test.unlink(missing_ok=True)
with closing(sqlite3.connect(test)) as conn, conn:
    conn.executescript((ROOT / "SQL.txt").read_text(encoding="utf-8"))
    print("SQLite", conn.execute("SELECT sqlite_version()").fetchone()[0])
    conn.execute("""UPDATE Teachers SET experience =
        CAST(strftime('%Y','now') AS INTEGER) - CAST(strftime('%Y',hire_date) AS INTEGER)
        - (strftime('%m-%d','now') < strftime('%m-%d',hire_date))""")
    print_rows(conn, "SELECT * FROM Schools", ["ID школы", "Название школы", "Количество мест"])
    fields = ["ID Учителя", "Имя учителя", "ID школы"]
    details = ["Дата начала работы", "Специализация", "Зарплата", "Опыт работы"]
    print_rows(conn, "SELECT * FROM Teachers", fields + details)
    print_rows(conn, """SELECT t.id,t.name,t.school_id,s.name,t.hire_date,
                               t.specialization,t.salary,t.experience
                        FROM Teachers t LEFT JOIN Schools s ON s.id=t.school_id""",
               fields + ["Название школы"] + details)

# 2. SQLite и pandas: Students и Cars
students = OUT / "Students.db"
shutil.copyfile(ROOT / "Students.db", students)
with closing(sqlite3.connect(students)) as conn, conn:
    print(pd.read_sql("SELECT * FROM Students", conn))
    new = pd.DataFrame({"Student_Id": [4, 5, 6], "Student_Name": ["Maria", "Oleg", "Irina"]})
    new.to_sql("Students", conn, if_exists="append", index=False)
    conn.execute("""CREATE TABLE Cars (Car TEXT NOT NULL,
                    Student_Id INTEGER NOT NULL REFERENCES Students(Student_Id))""")
    conn.executemany("INSERT INTO Cars VALUES (?,?)", [("Lada", 4), ("Kia", 5), ("Ford", 6)])
    cars = pd.read_sql("SELECT Student_Name, Car FROM Students JOIN Cars USING (Student_Id)", conn)
    print(cars)
    cars.to_excel(OUT / "task2.xlsx", index=False)

# 3. SQLAlchemy
db = OUT / "lab.db"
db.unlink(missing_ok=True)
engine = create_engine(f"sqlite:///{db.as_posix()}")
ids = np.arange(10000)
employees = pd.DataFrame({"id": ids, "name": [f"Employee {i}" for i in ids],
    "department": np.take(["IT", "HR", "Sales"], ids % 3), "salary": 50000 + ids * 5,
    "hire_date": pd.Timestamp("2020-01-01") + pd.to_timedelta(ids % 1500, unit="D")})
employees.to_sql("employees", engine, index=False)
print(pd.read_sql_table("employees", engine).head())
print(pd.read_sql_query("SELECT * FROM employees ORDER BY id LIMIT 5", engine))

# 4. Параметры, время и память
minimum = 80000
query = text("SELECT * FROM employees WHERE salary >= :minimum ORDER BY id").bindparams(minimum=minimum)
def filter_in_pandas():
    full = pd.read_sql("SELECT * FROM employees ORDER BY id", engine)
    return full.loc[full.salary.ge(minimum)].reset_index(drop=True)
a = measured("Full read + pandas filter", filter_in_pandas)
b = measured("SQL filter", lambda: pd.read_sql(query, engine))
pd.testing.assert_frame_equal(a, b)
print("Result bytes:", a.memory_usage(deep=True).sum(), b.memory_usage(deep=True).sum())

# 5. Чтение 2 000 000 строк
with engine.begin() as conn:
    conn.exec_driver_sql("""CREATE TABLE events AS
        WITH RECURSIVE seq(i) AS (SELECT 0 UNION ALL SELECT i+1 FROM seq WHERE i<1999999)
        SELECT i AS id, i%10 AS event_type, i%97 AS value FROM seq""")
sql = "SELECT * FROM events"
def aggregate(frame):
    return frame.groupby("event_type")["value"].agg(["sum", "count"])
def chunked():
    parts = [aggregate(part) for part in pd.read_sql(sql, engine, chunksize=100_000)]
    return pd.concat(parts).groupby(level=0).sum()
full = measured("Full read and aggregation", lambda: aggregate(pd.read_sql(sql, engine)))
chunks = measured("Chunked aggregation", chunked)
direct = pd.read_sql("""SELECT event_type, SUM(value) AS sum, COUNT(*) AS count
                        FROM events GROUP BY event_type ORDER BY event_type""", engine,
                     index_col="event_type")
pd.testing.assert_frame_equal(full, direct)
pd.testing.assert_frame_equal(chunks, direct)
print(direct)

# 6. Запись 200 000 строк тремя способами
ids = np.arange(200000)
batch = pd.DataFrame({"id": ids, "group_id": ids % 1000, "value": ids % 97})
timed("to_sql default", lambda: batch.to_sql("bulk_default", engine, index=False))
timed("to_sql multi", lambda: batch.to_sql("bulk_multi", engine, index=False,
                                          method="multi", chunksize=250))
with closing(sqlite3.connect(db)) as conn:
    conn.execute("CREATE TABLE bulk_native (id INTEGER, group_id INTEGER, value INTEGER)")
    def native():
        with conn:
            conn.executemany("INSERT INTO bulk_native VALUES (?,?,?)",
                             batch.itertuples(index=False, name=None))
    timed("SQLite executemany", native)
for mode in ("append", "replace"):
    timed(f"to_sql {mode}", lambda: batch.to_sql("bulk_default", engine, index=False, if_exists=mode))

# 7. Явная схема и индекс
with engine.begin() as conn:
    conn.exec_driver_sql("""CREATE TABLE indexed_events (
        id INTEGER PRIMARY KEY, group_id INTEGER NOT NULL, value INTEGER NOT NULL)""")
    conn.exec_driver_sql("INSERT INTO indexed_events SELECT * FROM bulk_native")
    lookup = "SELECT * FROM indexed_events WHERE group_id = 42"
    for label in ("Without index", "With index"):
        if label == "With index":
            conn.exec_driver_sql("CREATE INDEX idx_events_group ON indexed_events(group_id)")
        print(conn.exec_driver_sql("EXPLAIN QUERY PLAN " + lookup).fetchall())
        timed(label, lambda: [conn.exec_driver_sql(lookup).fetchall() for _ in range(20)])
    print(conn.exec_driver_sql("PRAGMA table_info(indexed_events)").fetchall())
print("SQLite: int64/Int64/bool → INTEGER; float64 → REAL; "
      "строки, категории и даты ISO → TEXT.")

# 8. DuckDB по Parquet и сравнение с pandas → SQLite → pandas
parquet = OUT / "events_200k.parquet"
batch.to_parquet(parquet, index=False)
analytics = "SELECT group_id, SUM(value) AS total FROM {} GROUP BY group_id ORDER BY group_id"
with duckdb.connect() as con:
    duck = timed("DuckDB on Parquet", lambda: con.execute(
        analytics.format("read_parquet(?)"), [str(parquet)]).df())
def sqlite_chain():
    with closing(sqlite3.connect(":memory:")) as conn:
        pd.read_parquet(parquet).to_sql("events", conn, index=False)
        return pd.read_sql(analytics.format("events"), conn)
sql_result = timed("pandas → SQLite → pandas", sqlite_chain)
pd.testing.assert_frame_equal(duck, sql_result, check_dtype=False)
print(duck.head())

# 9. ETL
extract = text("""SELECT id,name,department,salary,hire_date FROM employees
                  WHERE salary >= :minimum""").bindparams(minimum=minimum)
etl = pd.read_sql(extract, engine, parse_dates=["hire_date"])
etl["salary_category"] = np.where(etl["salary"] >= 90000, "high", "medium")
etl["tenure_days"] = (pd.Timestamp.today().normalize() - etl["hire_date"]).dt.days
etl.to_sql("employees_enriched", engine, index=False, if_exists="replace")
print(pd.read_sql("""SELECT department, salary_category, COUNT(*) AS employees,
                            AVG(tenure_days) AS mean_tenure_days
                     FROM employees_enriched GROUP BY department, salary_category""", engine))
engine.dispose()
