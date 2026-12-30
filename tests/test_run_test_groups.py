from scripts.run_test_groups import make_groups


def test_groups_keep_files_whole_and_bound_normal_groups():
    files = [("tests/a.py", 2), ("tests/b.py", 3), ("tests/c.py", 4)]
    assert make_groups(files, 5) == [
        ["tests/a.py", "tests/b.py"],
        ["tests/c.py"],
    ]


def test_single_large_file_gets_its_own_group():
    files = [("tests/a.py", 2), ("tests/large.py", 9), ("tests/b.py", 1)]
    assert make_groups(files, 5) == [
        ["tests/a.py"],
        ["tests/large.py"],
        ["tests/b.py"],
    ]
