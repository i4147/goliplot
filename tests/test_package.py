import goliplot


class TestPackageMetadata:
    def test_version(self):
        assert goliplot.__version__
        assert goliplot.__version__.startswith("2.")

    def test_author_attribution(self):
        assert goliplot.__author__ == "Rami Al-Rfou"
        assert goliplot.__license__ == "MIT"

    def test_public_api(self):
        for name in ("Sequence", "TokenSequence", "TextFile", "TextFiles", "Detector", "Language", "data_path"):
            assert hasattr(goliplot, name), name

    def test_data_path_is_path(self):
        import pathlib

        assert isinstance(goliplot.data_path, pathlib.Path)
