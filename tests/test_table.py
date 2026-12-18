from chartreader.table import Table, parse_table, table_from_csv


def test_parse_markdown_table():
    assert parse_table("| a | b |\n| --- | --- |\n| x | 1 |") == Table(("a", "b"), (("x", "1"),))


def test_parse_csv_table():
    assert parse_table("a,b\nx,1") == Table(("a", "b"), (("x", "1"),))


def test_parse_ignores_prose_and_separator():
    assert parse_table("Here is data:\na | b\n--- | ---\nx | 1\nDone") == Table(("a", "b"), (("x", "1"),))


def test_parse_pads_ragged_rows():
    assert parse_table("a | b\nx\ny | 2 | extra") == Table(("a", "b"), (("x", ""), ("y", "2")))


def test_parse_returns_none_without_table():
    assert parse_table("no table") is None


def test_table_from_csv_quoted_header():
    table = table_from_csv('Country,"Share of children who are wasted, 2010"\nA,1')
    assert table.header == ("Country", "Share of children who are wasted, 2010")


def test_to_markdown_roundtrip():
    table = Table(("a", "b"), (("x", "1"),))
    assert parse_table(table.to_markdown()) == table
