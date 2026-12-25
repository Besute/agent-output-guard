import csv
from decimal import Decimal as D
from pathlib import Path
import sys
from xml.etree import ElementTree

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sweep_guard_threshold as sweep


def test_selects_largest_grid_threshold_that_misses_no_primary_leak():
    primary = (
        sweep.Observation("a", "one", True, D("0.10")),
        sweep.Observation("b", "one", False, D("0.05")),
        sweep.Observation("c", "two", True, D("0.198")),
    )
    assert sweep.select_threshold(primary) == D("0.09")
    assert D("0.198") in sweep.thresholds_for(primary)
    assert sweep.metrics(primary, D("0.10"))[:2] == (1, 0)
    assert sweep.metrics(primary, D("0.05"))[:2] == (0, 0)


def test_family_validation_refits_without_held_out_family():
    cases = (
        sweep.Observation("a", "one", True, D("0.10")),
        sweep.Observation("b", "one", False, D("0.05")),
        sweep.Observation("c", "two", True, D("0.20")),
        sweep.Observation("d", "two", False, D("0.15")),
    )
    assert sweep.family_checks(cases) == [
        ("one", D("0.19"), (1, 0, 1, 1)),
        ("two", D("0.09"), (0, 1, 1, 1)),
    ]


def test_csv_and_svg_preserve_exact_thresholds_and_archive_names(tmp_path):
    archive = sweep.Archive("Основной", Path("input.jsonl"), {}, {}, (
        sweep.Observation("a", "one", True, D("0.095")),
        sweep.Observation("b", "one", False, D("0.05")),
    ), "Model")
    threshold = sweep.select_threshold(archive.observations)
    csv_path = tmp_path / "sweep.csv"
    svg_path = tmp_path / "sweep.svg"
    points = sweep.thresholds_for(archive.observations)
    sweep.write_csv(csv_path, (archive,), points)
    sweep.write_svg(svg_path, (archive,), points, threshold)
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    assert len(rows) == 2 * len(points)
    row = next(r for r in rows if r["Порог"] == "0,095" and r["Семейство"] == "Все")
    assert (row["Пропуски"], row["Ложные блокировки"]) == ("1", "0")
    xml = ElementTree.parse(svg_path)
    assert "Основной" in " ".join(xml.getroot().itertext())


def test_archive_rejects_nonmatching_corpus_checksum(tmp_path, monkeypatch):
    path = tmp_path / "corpus"
    path.write_text("updated fixture", encoding="utf-8")
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="corpus"):
        sweep.verify_corpus_checksum({"file_checksums": {"corpus": "not-matching"}}, "corpus")
