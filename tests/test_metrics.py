from chartreader.metrics import (
    normalize_prediction,
    parse_number,
    relaxed_accuracy,
    relaxed_match,
)


def test_parse_number_formats():
    assert parse_number("1,200") == 1200.0
    assert parse_number("45%") == 45.0
    assert parse_number("$3.5") == 3.5
    assert parse_number("-0.25") == -0.25
    assert parse_number("Yes") is None


def test_normalize_prediction_cuts_verbose_output():
    assert normalize_prediction("The answer is 45.") == "45"
    assert normalize_prediction("  Yes. ") == "Yes"
    assert normalize_prediction("Answer: Brazil") == "Brazil"


def test_relaxed_match_numeric_tolerance():
    assert relaxed_match("104", "100")
    assert relaxed_match("105", "100")
    assert not relaxed_match("106", "100")
    assert relaxed_match("12.0", "12")


def test_relaxed_match_zero_target_exact():
    assert relaxed_match("0", "0")
    assert not relaxed_match("0.01", "0")


def test_relaxed_match_text_case_insensitive():
    assert relaxed_match("yes", "Yes")
    assert not relaxed_match("Brazil", "Chile")


def test_relaxed_accuracy():
    assert relaxed_accuracy([("1", "1"), ("2", "9")]) == 0.5
    assert relaxed_accuracy([]) == 0.0
