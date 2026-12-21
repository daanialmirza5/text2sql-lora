"""Execution-based scoring of predicted SQL against gold SQL.

The dataset ships a schema (CREATE TABLE statements) but no rows, so two queries cannot
be compared by running them on "the" database. Instead, following the test-suite idea
of Zhong, Yu and Klein (EMNLP 2020), each example gets several small random databases
built from its schema. Column values are drawn from the literals that appear in the gold
and predicted queries plus a few random values, so WHERE clauses, joins and GROUP BYs
actually select rows. A prediction counts as correct only if it returns the same result
as the gold query on every database.

Choices that are documented in the README:
* Text columns use COLLATE NOCASE. The gold labels lower-case many literals
  ("columbia" for a question that says "Columbia"); a case-only difference is not
  treated as a wrong answer.
* Results are compared as multisets of rows, in order only when the gold query has a
  top-level ORDER BY. Column order may differ (as in the test-suite evaluator).
* Only a single SELECT/WITH statement is executed; anything else is invalid.
"""
from __future__ import annotations

import itertools
import random
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field

N_DATABASES = 3
ROWS_PER_TABLE = 8
RANDOM_VALUES_PER_COLUMN = 3
MAX_VM_STEPS = 2_000_000  # aborts runaway queries (e.g. large cross joins)
MAX_PERMUTED_COLUMNS = 6

_TABLE_RE = re.compile(r"CREATE\s+TABLE\s+([`\"\[]?[\w ]+?[`\"\]]?)\s*\((.*?)\)\s*(?:;|$)", re.I | re.S)
_STRING_RE = re.compile(r"'((?:[^']|'')*)'|\"((?:[^\"]|\"\")*)\"")
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet")


@dataclass
class Column:
    name: str
    sql_type: str  # INTEGER, REAL or TEXT


@dataclass
class Table:
    name: str
    columns: list[Column] = field(default_factory=list)


def _unquote(name: str) -> str:
    name = name.strip()
    if len(name) >= 2 and name[0] in "`\"[" and name[-1] in "`\"]":
        return name[1:-1]
    return name


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _affinity(declared: str) -> str:
    d = declared.upper()
    if "INT" in d:
        return "INTEGER"
    if any(t in d for t in ("REAL", "FLOA", "DOUB", "DEC", "NUM")):
        return "REAL"
    return "TEXT"


def parse_schema(context: str) -> list[Table]:
    """Parse the dataset's `CREATE TABLE t (col TYPE, ...)` statements. Some contexts
    declare the same table twice with different columns; those are merged."""
    tables: dict[str, Table] = {}
    for m in _TABLE_RE.finditer(context.strip()):
        name = _unquote(m.group(1))
        table = tables.setdefault(name.lower(), Table(name))
        have = {c.name.lower() for c in table.columns}
        for part in m.group(2).split(","):
            bits = part.strip().split()
            if not bits or _unquote(bits[0]).lower() in have:
                continue
            declared = " ".join(bits[1:]) if len(bits) > 1 else "TEXT"
            table.columns.append(Column(_unquote(bits[0]), _affinity(declared)))
            have.add(_unquote(bits[0]).lower())
    return [t for t in tables.values() if t.columns]


def literals(*queries: str) -> tuple[list[str], list[float]]:
    """String and number literals found in the queries (deduplicated, stable order)."""
    strings: list[str] = []
    numbers: list[float] = []
    for q in queries:
        if not q:
            continue
        for m in _STRING_RE.finditer(q):
            s = m.group(1) if m.group(1) is not None else m.group(2).replace('""', '"')
            s = s.replace("''", "'")
            if s not in strings:
                strings.append(s)
        stripped = _STRING_RE.sub(" ", q)
        for m in _NUMBER_RE.finditer(stripped):
            v = float(m.group(0))
            if v not in numbers:
                numbers.append(v)
    return strings, numbers


def _column_pools(tables: list[Table], strings: list[str], numbers: list[float], rng: random.Random) -> dict[str, list]:
    """One value pool per column name, shared across tables so equi-joins match."""
    pools: dict[str, list] = {}
    for t in tables:
        for c in t.columns:
            key = c.name.lower()
            if key in pools:
                continue
            ints = [int(n) for n in numbers if float(n).is_integer()]
            if c.sql_type == "INTEGER":
                pool = ints + [rng.randint(1, 6) for _ in range(RANDOM_VALUES_PER_COLUMN)]
            elif c.sql_type == "REAL":
                pool = list(numbers) + [round(rng.uniform(1, 100), 1) for _ in range(RANDOM_VALUES_PER_COLUMN)]
            else:
                # Text columns also hold numbers: the dataset declares most numeric columns VARCHAR.
                num_text = [str(int(n)) if float(n).is_integer() else str(n) for n in numbers]
                pool = strings + num_text + [rng.choice(_WORDS) for _ in range(RANDOM_VALUES_PER_COLUMN)]
            pools[key] = pool or [rng.choice(_WORDS)]
    return pools


def build_database(tables: list[Table], strings: list[str], numbers: list[float], seed: int) -> sqlite3.Connection:
    rng = random.Random(seed)
    pools = _column_pools(tables, strings, numbers, rng)
    conn = sqlite3.connect(":memory:")
    for t in tables:
        cols = ", ".join(
            f"{_quote(c.name)} {c.sql_type}{' COLLATE NOCASE' if c.sql_type == 'TEXT' else ''}" for c in t.columns
        )
        conn.execute(f"CREATE TABLE {_quote(t.name)} ({cols})")
        placeholders = ", ".join("?" for _ in t.columns)
        rows = [tuple(rng.choice(pools[c.name.lower()]) for c in t.columns) for _ in range(ROWS_PER_TABLE)]
        conn.executemany(f"INSERT INTO {_quote(t.name)} VALUES ({placeholders})", rows)
    conn.commit()
    conn.execute("PRAGMA query_only = ON")
    return conn


def first_statement(sql: str) -> str:
    """The query up to the first semicolon that is not inside a string literal."""
    out, quote = [], None
    for ch in sql:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == ";":
            break
        out.append(ch)
    return "".join(out).strip()


def is_select(sql: str) -> bool:
    head = sql.lstrip("( \n\t").upper()
    return head.startswith("SELECT") or head.startswith("WITH")


def has_top_level_order_by(sql: str) -> bool:
    depth, i, s = 0, 0, _STRING_RE.sub("''", sql).upper()
    while i < len(s):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and s.startswith("ORDER BY", i):
            return True
        i += 1
    return False


def run(conn: sqlite3.Connection, sql: str) -> list[tuple]:
    steps = {"n": 0}

    def guard() -> int:
        steps["n"] += 1000
        return 1 if steps["n"] > MAX_VM_STEPS else 0

    conn.set_progress_handler(guard, 1000)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.set_progress_handler(None, 0)


def _norm_value(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(float(v), 4)
    if isinstance(v, str):
        try:
            return round(float(v), 4)
        except ValueError:
            return v.casefold().strip()
    return v


def _norm_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(_norm_value(v) for v in r) for r in rows]


def results_match(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    g, p = _norm_rows(gold), _norm_rows(pred)
    if len(g) != len(p):
        return False
    if not g:
        return True
    width = len(g[0])
    if any(len(r) != width for r in p):
        return False

    def same(rows: list[tuple]) -> bool:
        return rows == g if ordered else Counter(rows) == Counter(g)

    if same(p):
        return True
    if width > MAX_PERMUTED_COLUMNS:
        return False
    for perm in itertools.permutations(range(width)):
        if same([tuple(r[i] for i in perm) for r in p]):
            return True
    return False


@dataclass
class ExecResult:
    status: str  # correct | wrong | pred_error | pred_invalid | gold_error | schema_error
    gold_nonempty_dbs: int = 0
    detail: str = ""

    @property
    def correct(self) -> bool:
        return self.status == "correct"


def execution_match(context: str, gold_sql: str, pred_sql: str, n_databases: int = N_DATABASES) -> ExecResult:
    tables = parse_schema(context)
    if not tables:
        return ExecResult("schema_error", detail="no CREATE TABLE parsed")
    gold = first_statement(gold_sql)
    pred = first_statement(pred_sql or "")
    if not pred or not is_select(pred):
        return ExecResult("pred_invalid", detail="not a single SELECT/WITH query")
    strings, numbers = literals(gold, pred)
    ordered = has_top_level_order_by(gold)
    nonempty = 0
    verdict = "correct"
    for k in range(n_databases):
        try:
            conn = build_database(tables, strings, numbers, seed=k)
        except sqlite3.Error as exc:
            return ExecResult("schema_error", detail=str(exc))
        try:
            try:
                g_rows = run(conn, gold)
            except sqlite3.Error as exc:
                return ExecResult("gold_error", detail=str(exc))
            nonempty += bool(g_rows)
            try:
                p_rows = run(conn, pred)
            except sqlite3.Error as exc:
                return ExecResult("pred_error", nonempty, detail=str(exc))
            if verdict == "correct" and not results_match(g_rows, p_rows, ordered):
                verdict = "wrong"
        finally:
            conn.close()
    return ExecResult(verdict, nonempty)
