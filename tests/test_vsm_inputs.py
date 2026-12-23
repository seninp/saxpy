"""SAX-VSM inputs: UCR labels (SXP2-F12)."""

import pytest

from saxpy.saxvsm import load_ucr_data


def _write(tmp_path, labels):
    p = tmp_path / "data.txt"
    p.write_text("".join(f"{lab} 1 2 3 4\n" for lab in labels))
    return str(p)


def test_labels_are_kept_as_written(tmp_path):
    """Before, 1.5, 2 and 2.4999 were rounded to '2' and merged into one class."""
    data = load_ucr_data(_write(tmp_path, ["1.5", "2", "2.4999", "1.0000000e+000", "walk", "-3"]))
    assert sorted(data) == ["-3", "1", "1.5", "2", "2.4999", "walk"]


def test_whole_numbers_are_compared_exactly(tmp_path):
    """Before, a label went through float, so integers above 2**53 merged:
    10000000000000001 and 10000000000000000 loaded as one class."""
    labels = ["10000000000000001", "10000000000000000", "1", "1.0", "01", "+1", "1e0", "1."]
    big = "9" * 4301  # 4301 digits: over the limit, kept as written
    edge = ["1e4299", "1e4300", "-1e4300", big, "1e5000"]
    data = load_ucr_data(_write(tmp_path, labels + ["1.5", "1.50", "-0", "1e3"] + edge))
    assert {k: len(v) for k, v in data.items()} == {
        "10000000000000001": 1,
        "10000000000000000": 1,
        "1": 6,
        "1.5": 1,
        "1.50": 1,
        "0": 1,
        "1000": 1,
        "1" + "0" * 4299: 1,  # 1e4299 has 4300 digits, the most Python converts to text
        "1e4300": 1,
        "-1e4300": 1,
        big: 1,
        "1e5000": 1,
    }


@pytest.mark.parametrize("label", ["inf"])
def test_an_inf_label_names_the_line(tmp_path, label):
    """Before, 'inf' raised OverflowError without naming the line."""
    path = _write(tmp_path, ["1", "2", label])
    with pytest.raises(ValueError, match=rf"line 3: the label '{label}' is not finite$"):
        load_ucr_data(path)


def test_bad_value_names_the_line(tmp_path):
    """Before, 'could not convert string to float' without the file or line."""
    path = tmp_path / "bad.txt"
    path.write_text("1 1 2 3\n2 1 NA 3\n")
    with pytest.raises(
        ValueError, match=r"bad.txt: line 2: could not convert string to float: 'NA'$"
    ):
        load_ucr_data(path)
