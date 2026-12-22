import recsys


def test_package_is_importable() -> None:
    assert recsys.__version__ == "0.1.0"
