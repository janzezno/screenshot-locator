import pytest

from locator.suspect import suspect_click


@pytest.mark.parametrize(
    "certain_without, errors, expected",
    [
        ([2], [20, 20, 3, 20, 20], 2),
        ([], [20, 20, 3, 20, 20], None),
        ([1, 3], [20, 3, 20, 4, 20], None),  # no telling which of the two it is
        ([3], [20, 20, 2, 5, 20], None),  # leaving out click 2 helps more
    ],
)
def test_only_a_click_that_stands_out_is_named(certain_without, errors, expected):
    def judge(kept):
        (left_out,) = set(range(5)) - set(kept)
        return errors[left_out], left_out in certain_without

    assert suspect_click(5, judge) == expected
