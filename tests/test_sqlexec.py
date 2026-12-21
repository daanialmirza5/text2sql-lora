from t2s.sqlexec import (
    execution_match,
    first_statement,
    has_top_level_order_by,
    literals,
    parse_schema,
    results_match,
)

ONE = "CREATE TABLE head (name VARCHAR, born_state VARCHAR, age INTEGER)"
TWO = (
    "CREATE TABLE services (service_name VARCHAR, service_id VARCHAR); "
    "CREATE TABLE first_notification_of_loss (service_id VARCHAR)"
)


def test_parse_schema_reads_tables_columns_and_affinity():
    tables = parse_schema(TWO)
    assert [t.name for t in tables] == ["services", "first_notification_of_loss"]
    assert [(c.name, c.sql_type) for c in tables[0].columns] == [("service_name", "TEXT"), ("service_id", "TEXT")]
    assert parse_schema(ONE)[0].columns[2].sql_type == "INTEGER"


def test_duplicate_table_definitions_are_merged():
    tables = parse_schema("CREATE TABLE review (a VARCHAR); CREATE TABLE review (a VARCHAR, b INTEGER)")
    assert len(tables) == 1
    assert [c.name for c in tables[0].columns] == ["a", "b"]


def test_literals_finds_strings_and_numbers_but_not_identifier_digits():
    s, n = literals('SELECT a FROM table_name_27 WHERE label = "columbia" AND x > 102.3 AND y = \'it\'\'s\'')
    assert s == ["columbia", "it's"]
    assert n == [102.3]


def test_identical_query_is_correct():
    q = "SELECT name FROM head WHERE age > 56"
    assert execution_match(ONE, q, q).correct


def test_equivalent_rewrites_are_correct():
    gold = "SELECT COUNT(*) FROM head WHERE age > 56"
    assert execution_match(ONE, gold, "select count(*) from head where 56 < age").correct
    assert execution_match(ONE, gold, "SELECT COUNT(name) FROM head WHERE NOT age <= 56").correct


def test_wrong_filter_is_caught():
    res = execution_match(ONE, "SELECT name FROM head WHERE age > 56", "SELECT name FROM head WHERE age < 56")
    assert res.status == "wrong"


def test_wrong_column_is_caught():
    gold = 'SELECT name FROM head WHERE born_state = "California"'
    pred = 'SELECT born_state FROM head WHERE born_state = "California"'
    assert execution_match(ONE, gold, pred).status == "wrong"


def test_case_of_literal_does_not_matter():
    gold = 'SELECT name FROM head WHERE born_state = "california"'
    pred = "SELECT name FROM head WHERE born_state = 'California'"
    assert execution_match(ONE, gold, pred).correct


def test_join_query_matches_equivalent_join():
    gold = ("SELECT t2.service_name FROM first_notification_of_loss AS t1 JOIN services AS t2 "
            "ON t1.service_id = t2.service_id GROUP BY t2.service_name HAVING COUNT(*) > 2")
    pred = ("SELECT s.service_name FROM services s JOIN first_notification_of_loss f "
            "ON s.service_id = f.service_id GROUP BY s.service_name HAVING COUNT(*) > 2")
    res = execution_match(TWO, gold, pred)
    assert res.correct and res.gold_nonempty_dbs > 0


def test_join_with_wrong_threshold_is_caught():
    gold = ("SELECT t2.service_name FROM first_notification_of_loss AS t1 JOIN services AS t2 "
            "ON t1.service_id = t2.service_id GROUP BY t2.service_name HAVING COUNT(*) > 2")
    pred = gold.replace("> 2", "> 200")
    assert execution_match(TWO, gold, pred).status == "wrong"


def test_order_matters_only_when_gold_orders():
    assert results_match([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not results_match([(1,), (2,)], [(2,), (1,)], ordered=True)


def test_column_order_may_differ():
    assert results_match([("a", 1)], [(1, "a")], ordered=False)


def test_numbers_compare_across_int_float_and_text():
    assert results_match([(3,)], [(3.0,)], ordered=False)
    assert results_match([("30",)], [(30,)], ordered=False)


def test_invalid_and_failing_predictions():
    gold = "SELECT name FROM head"
    assert execution_match(ONE, gold, "").status == "pred_invalid"
    assert execution_match(ONE, gold, "DROP TABLE head").status == "pred_invalid"
    assert execution_match(ONE, gold, "SELECT nope FROM head").status == "pred_error"


def test_runaway_query_is_stopped():
    gold = "SELECT name FROM head"
    pred = "SELECT a.name FROM head a, head b, head c, head d, head e, head f, head g, head h"
    assert execution_match(ONE, gold, pred).status in {"pred_error", "wrong"}


def test_first_statement_ignores_semicolons_in_strings():
    assert first_statement("SELECT 'a;b' FROM t; DROP TABLE t") == "SELECT 'a;b' FROM t"


def test_top_level_order_by_detection():
    assert has_top_level_order_by("SELECT a FROM t ORDER BY a")
    assert not has_top_level_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3)")
    assert not has_top_level_order_by("SELECT a FROM t WHERE b = 'ORDER BY'")


def test_gold_nonempty_count_is_reported():
    res = execution_match(ONE, "SELECT name FROM head", "SELECT name FROM head")
    assert res.gold_nonempty_dbs == 3
