from t2s.data import schema_key, split
from t2s.metrics import bootstrap_ci, category, exact_match, normalize_sql, paired_bootstrap_ci
from t2s.prompt import SYSTEM, extract_sql, messages


def test_messages_shape():
    m = messages("CREATE TABLE t (a VARCHAR)", "What is a?")
    assert [x["role"] for x in m] == ["system", "user"]
    assert m[0]["content"] == SYSTEM
    assert "CREATE TABLE t" in m[1]["content"] and "What is a?" in m[1]["content"]
    assert messages("c", "q", "SELECT 1")[-1] == {"role": "assistant", "content": "SELECT 1"}


def test_extract_sql_handles_fences_think_blocks_and_chatter():
    assert extract_sql("```sql\nSELECT a\nFROM t;\n```") == "SELECT a FROM t"
    assert extract_sql("<think>\n\n</think>\n\nSELECT a FROM t") == "SELECT a FROM t"
    reply = "Here is the query:\nSELECT a FROM t WHERE b = 'x;y'; -- done"
    assert extract_sql(reply) == "SELECT a FROM t WHERE b = 'x;y'"
    assert extract_sql("SELECT a FROM t\n\nThis query selects a.") == "SELECT a FROM t"
    assert extract_sql("I don't know.") == ""


def test_exact_match_normalisation():
    assert normalize_sql('SELECT  a FROM t WHERE b = "x";') == "select a from t where b='x'"
    assert exact_match("SELECT COUNT(*) FROM t", "select count( * ) from t")
    assert not exact_match("SELECT a FROM t", "SELECT b FROM t")


def test_category_buckets():
    assert category("SELECT a FROM t WHERE b IN (SELECT b FROM u)") == "nested"
    assert category("SELECT a FROM t JOIN u ON t.x = u.x") == "join"
    assert category("SELECT a FROM t GROUP BY a") == "group/order"
    assert category("SELECT COUNT(*) FROM t") == "aggregate"
    assert category("SELECT a FROM t WHERE b = 1") == "filter only"


def test_bootstrap_intervals_contain_the_mean():
    vals = [1.0] * 70 + [0.0] * 30
    lo, hi = bootstrap_ci(vals)
    assert lo < 0.7 < hi
    lo, hi = paired_bootstrap_ci([1.0] * 100, [0.0] * 50 + [1.0] * 50)
    assert lo > 0.3 and hi < 0.7


def _row(i: int, schema: int) -> dict:
    return {"question": f"q{i}", "context": f"CREATE TABLE t{schema} (a VARCHAR)", "answer": f"SELECT a FROM t{schema}"}


def test_split_keeps_each_schema_in_one_split_and_drops_duplicates():
    rows = [_row(i, i % 40) for i in range(200)] + [_row(0, 0)]
    train, val, test, dropped = split(rows, n_test=30, n_val=20)
    assert dropped["duplicates"] == 1
    keys = [{schema_key(r["context"]) for r in part} for part in (train, val, test)]
    assert not (keys[0] & keys[1]) and not (keys[0] & keys[2]) and not (keys[1] & keys[2])
    assert len(test) >= 30


def test_split_drops_test_examples_whose_gold_does_not_run():
    bad = {"question": "q", "context": "CREATE TABLE t (a VARCHAR)", "answer": "SELECT missing FROM t"}
    train, val, test, dropped = split([bad], n_test=5, n_val=0)
    assert test == [] and dropped["gold_does_not_run"] == 1
