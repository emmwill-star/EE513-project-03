import numpy as np
import pytest
import yaml

from utils.results import export_latex, write_result


def test_writer_creates_adds_and_updates_keys_without_a_template(tmp_path) -> None:
    path = tmp_path / "results.yml"
    write_result(path, "dataset", {"fitCount": np.int64(180), "holdoutCount": 40})
    write_result(path, "throughput", {"imageShape": (256, 256, 3), "rate": np.float32(12.5)})
    write_result(path, "dataset", {"fitCount": 180, "holdoutCount": 40, "verified": True})

    saved = yaml.safe_load(path.read_text())
    assert saved == {
        "dataset": {"fitCount": 180, "holdoutCount": 40, "verified": True},
        "throughput": {"imageShape": [256, 256, 3], "rate": 12.5},
    }
    assert "!!python" not in path.read_text()


@pytest.mark.parametrize("contents", ["", "# Ready for measurements\n"])
def test_writer_initializes_an_empty_file(tmp_path, contents) -> None:
    path = tmp_path / "results.yml"
    path.write_text(contents)
    write_result(path, "measurement", None)
    assert yaml.safe_load(path.read_text()) == {"measurement": None}


@pytest.mark.parametrize(
    "contents, error",
    [("- not\n- a mapping\n", ValueError), ("broken: [", yaml.YAMLError)],
)
def test_writer_preserves_invalid_existing_files(tmp_path, contents, error) -> None:
    path = tmp_path / "results.yml"
    path.write_text(contents)
    with pytest.raises(error):
        write_result(path, "newKey", 3)
    assert path.read_text() == contents


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object()])
def test_invalid_new_values_do_not_replace_existing_results(tmp_path, value) -> None:
    path = tmp_path / "results.yml"
    write_result(path, "existing", 3)
    original = path.read_bytes()
    with pytest.raises((ValueError, TypeError)):
        write_result(path, "newKey", value)
    assert path.read_bytes() == original


def test_latex_export_flattens_yaml_and_escapes_text(tmp_path) -> None:
    source = tmp_path / "results.yml"
    target = tmp_path / "results_values.tex"
    write_result(source, "throughput", {
        "rate": 12.5,
        "size": [256, 256],
        "missing": None,
        "verified": True,
        "cpu": r"Fixture_CPU 50% & {A} \model #1 $ ~ ^",
    })
    export_latex(source, target)
    text = target.read_text()
    assert r"\csname Result@throughput.rate\endcsname{12.5}" in text
    assert r"\csname Result@throughput.size[0]\endcsname{256}" in text
    assert r"\csname Result@throughput.missing\endcsname{null}" in text
    assert r"\csname Result@throughput.verified\endcsname{true}" in text
    assert (
        r"Fixture\_CPU 50\% \& \{A\} \textbackslash{}model "
        r"\#1 \$ \textasciitilde{} \textasciicircum{}"
    ) in text
    assert yaml.safe_load(source.read_text())["throughput"]["rate"] == 12.5


def test_latex_export_refuses_to_overwrite_yaml_source(tmp_path) -> None:
    path = tmp_path / "results.yml"
    write_result(path, "rate", 12.5)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        export_latex(path, path)
    assert path.read_bytes() == original


def test_latex_export_rejects_ambiguous_key_paths(tmp_path) -> None:
    source = tmp_path / "results.yml"
    target = tmp_path / "results_values.tex"
    write_result(source, "ambiguous.key", 3)
    with pytest.raises(ValueError, match="LaTeX result keys"):
        export_latex(source, target)
    assert not target.exists()
