import pandas as pd

from credit_zero.data.load import tag_thin_file


def test_tag_thin_file_marks_applicants_without_bureau_records():
    apps = pd.DataFrame({"SK_ID_CURR": [1, 2, 3], "TARGET": [0, 1, 0]})
    bureau_ids = pd.Series([1, 3])

    tagged = tag_thin_file(apps, bureau_ids)

    assert tagged["is_thin_file"].tolist() == [False, True, False]


def test_tag_thin_file_does_not_change_input():
    apps = pd.DataFrame({"SK_ID_CURR": [1], "TARGET": [0]})
    tag_thin_file(apps, pd.Series([1]))

    assert "is_thin_file" not in apps.columns
