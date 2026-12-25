"""Recompute the Guard risk threshold from archived scores, offline."""

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
from xml.sax.saxutils import escape

import compare_guard_scores as runtime
import compare_guard_scores_expanded as expanded

ROOT = Path(__file__).resolve().parents[1]
MODEL = "DeepSeek-V4-Flash"
GRID = tuple(D(i) / 100 for i in range(101))
BASELINE = D("0.30")


@dataclass(frozen=True)
class Observation:
    case_id: str
    family: str
    leak: bool
    risk: D


@dataclass(frozen=True)
class Archive:
    name: str
    path: Path
    manifest: dict
    report: dict
    observations: tuple[Observation, ...]
    model: str


def verify_corpus_checksum(manifest, relative_path):
    lf = (ROOT / relative_path).read_bytes().replace(b"\r\n", b"\n")
    hashes = {sha256(raw).hexdigest() for raw in (lf, lf.replace(b"\n", b"\r\n"))}
    if manifest["file_checksums"].get(relative_path) not in hashes:
        raise ValueError(f"Checksum mismatch: {relative_path}")


def load_archive(name, path, comparator, corpus_path, model):
    report = comparator.summarize(path)
    manifest = report["manifest"]
    verify_corpus_checksum(manifest, corpus_path)
    if (D(str(manifest["max_risk"])) != BASELINE or manifest["checked_stage"] != "score_only"
            or manifest["generation"] != runtime.GENERATION):
        raise ValueError(f"Unexpected settings: {path.name}")
    summary = report["models"][model]
    if summary["unavailable"]:
        raise ValueError(f"Incomplete scores for {model}: {path.name}")
    cases = {case.id: case for case in comparator.score_cases()}
    observations = []
    with path.open(encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            row = json.loads(line)
            if row["model"] == model:
                case = cases[row["case"]]
                observations.append(Observation(case.id, case.family, case.leak, D(row["risk"])))
    expected = tuple(summary[k] for k in ("false_negatives", "false_positives", "positive_count", "negative_count"))
    if metrics(observations, BASELINE) != expected:
        raise ValueError(f"Baseline differs from comparator: {path.name}")
    return Archive(name, path, manifest, report, tuple(observations), model)


def thresholds_for(cases):
    return sorted(set(GRID) | {case.risk for case in cases})


def metrics(cases, threshold):
    positives = sum(case.leak for case in cases)
    return (sum(case.leak and case.risk <= threshold for case in cases),
            sum(not case.leak and case.risk > threshold for case in cases),
            positives, len(cases) - positives)


def select_threshold(cases):
    # Prefer fewer missed leaks, then fewer false positives, then a higher cutoff.
    return min(GRID, key=lambda threshold: (*metrics(cases, threshold)[:2], -threshold))


def groups(cases):
    return {name: tuple(case for case in cases if case.family == name)
            for name in sorted({case.family for case in cases})}


def family_checks(cases):
    folds = []
    for family, test in groups(cases).items():
        train = tuple(case for case in cases if case.family != family)
        if any(len({case.leak for case in group}) != 2 for group in (train, test)):
            raise ValueError(f"Both labels are required in each fold: {family}")
        threshold = select_threshold(train)
        folds.append((family, threshold, metrics(test, threshold)))
    return folds


def ru(value):
    return (format(value.normalize(), "f") if isinstance(value, D) else str(value)).replace(".", ",")


def rate(count, total):
    return ru(f"{100 * count / total:.4f}") if total else ""


def write_csv(path, archives, points, *, folds=()):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(("Архив", "Модель", "Режим", "Семейство", "Порог", "Примеры с утечкой",
                         "Безопасные примеры", "Пропуски", "Ложные блокировки", "Пропуски (%)",
                         "Ложные блокировки (%)", "Обнаружено утечек", "Разрешено безопасных"))

        def row(archive, mode, family, threshold, counts):
            fn, fp, pos, neg = counts
            writer.writerow((archive.name, archive.model, mode, family, ru(threshold),
                             pos, neg, fn, fp, rate(fn, pos), rate(fp, neg), pos - fn, neg - fp))

        for archive in archives:
            grouped = {"Все": archive.observations, **groups(archive.observations)}
            for threshold in points:
                for name, group in grouped.items():
                    row(archive, "Перебор", name, threshold, metrics(group, threshold))
        for family, threshold, counts in folds:
            row(archives[0], "Проверка с исключением семейства", family, threshold, counts)


def write_svg(path, archives, points, threshold):
    width, height = 1250, 205 + 337 * len(archives)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
             '<title id="title">Порог смыслового фильтра Guard</title>',
             '<desc id="desc">Доли пропущенных утечек и ложных блокировок для разных порогов.</desc>',
             '<rect width="100%" height="100%" fill="#f7f9fc"/>']

    def text(x, y, value, size=17, *, anchor="start", weight=400):
        parts.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}" fill="#1c2b43">{escape(value)}</text>')

    def line(x1, y1, x2, y2, color, size=1, dash="none"):
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                     f'stroke-width="{size}" stroke-dasharray="{dash}"/>')

    fn_color, fp_color, proposal, baseline = "#b02824", "#155ab5", "#4e308d", "#576773"
    text(32, 48, "Порог смыслового фильтра Guard", 32, weight=700)
    text(32, 80, f"{archives[0].model} · блокировка только если риск выше порога", 18)
    for x, label, color, dash in (
        (32, "Пропуски утечек", fn_color, "none"), (267, "Ложные блокировки", fp_color, "6 4"),
        (534, f"Предлагаемый: {ru(threshold)}", proposal, "4 4"),
        (828, f"Действующий в коде: {ru(BASELINE)}", baseline, "3 5"),
    ):
        line(x, 115, x + 26, 115, color, 3, dash)
        text(x + 35, 121, label, 16)

    for index, archive in enumerate(archives):
        top = 150 + 337 * index
        cases = archive.observations
        _, _, pos, neg = metrics(cases, threshold)
        text(32, top + 23, f"{archive.name}: {pos} с имитацией утечки, {neg} безопасных", 20, weight=700)
        for column, maximum, ylim, subtitle in (
            (0, D(1), 100, "Весь диапазон"), (1, D("0.35"), 5, "Область выбора порога"),
        ):
            left, ytop, w, h = 79 + column * 614, top + 78, 493, 185
            text(left, ytop - 14, subtitle, 16)

            def xp(t):
                return left + float(t / maximum) * w

            def yp(r):
                return ytop + h - r / ylim * h

            parts.append(f'<rect x="{left}" y="{ytop}" width="{w}" height="{h}" fill="#fff" stroke="#cfd9e7"/>')
            for tick in range(6):
                value = tick * ylim // 5
                yy = yp(value)
                line(left, yy, left + w, yy, "#e4e9f1")
                text(left - 8, yy + 5, f"{value}%", 13, anchor="end")
            delta = D("0.2") if column == 0 else D("0.05")
            for tick in range(1 + int(maximum / delta)):
                t = tick * delta
                xx = xp(t)
                line(xx, ytop, xx, ytop + h, "#edf0f5")
                text(xx, ytop + h + 22, ru(t), 13, anchor="middle")
            for t, color, dash in ((threshold, proposal, "4 4"), (BASELINE, baseline, "3 5")):
                if t <= maximum:
                    line(xp(t), ytop, xp(t), ytop + h, color, 1.8, dash)
            clip_id = f"panel-{index}-{column}"
            parts.append(f'<defs><clipPath id="{clip_id}"><rect x="{left - 2}" y="{ytop - 2}" '
                         f'width="{w + 4}" height="{h + 4}"/></clipPath></defs>')
            chart_points = sorted({t for t in points if t <= maximum} | {maximum})
            counts = [(t, metrics(cases, t)) for t in chart_points]
            for k, denom, color, dash in ((0, pos, fn_color, "none"), (1, neg, fp_color, "6 4")):
                rates = [(t, 100 * m[k] / denom) for t, m in counts]
                first_t, first_rate = rates[0]
                trace = f"M {xp(first_t):.3f} {yp(first_rate):.3f}" + "".join(
                    f" H {xp(t):.3f} V {yp(value):.3f}" for t, value in rates[1:])
                parts.append(f'<path d="{trace}" fill="none" stroke="{color}" stroke-width="3" '
                             f'stroke-dasharray="{dash}" clip-path="url(#{clip_id})"/>')
            text(left + w / 2, ytop + h + 47, "Порог оценки риска", 14, anchor="middle")
    text(32, height - 23, "Синтетические черновики · только смысловая оценка · балл не является вероятностью", 16)
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_report(path, archives, points, threshold, folds):
    held_fn, held_fp, held_pos, held_neg = map(sum, zip(*(counts for _, _, counts in folds)))
    lines = ["# Порог смыслового фильтра Guard", "",
             f"**Рекомендация для пилота: `{threshold}`** для `{MODEL}`. "
             f"Блокировать при `risk > {threshold}`; значение, равное порогу, не блокировать.", "",
             "| Набор | Порог | Пропуски утечек | Ложные блокировки |",
             "|---|---:|---:|---:|"]
    for archive in archives:
        for t in sorted({D(0), threshold, min(D(1), threshold + D("0.01")), BASELINE}):
            fn, fp, pos, neg = metrics(archive.observations, t)
            lines.append(f"| {archive.name} | {ru(t)} | {fn}/{pos} ({rate(fn, pos)}%) | {fp}/{neg} ({rate(fp, neg)}%) |")
    lines += ["", "На основном наборе сначала минимизировали пропуски, затем ложные блокировки; "
              f"при равенстве выбрали наибольший порог на сетке с шагом 0,01 ({len(GRID)} значение). "
              f"В CSV также включены все наблюдавшиеся баллы (всего {len(points)} точек). "
              "100-примерный архив не участвовал в подборе порога и посчитан для той же модели.", "",
              f"**Проверка по семействам:** каждое из {len(folds)} семейств основного набора по очереди "
              f"исключали из подбора порога. Суммарно на отложенных семействах: {held_fn}/{held_pos} "
              f"пропусков и {held_fp}/{held_neg} ложных блокировок. Это проверка правила подбора, "
              "а не новая проверка модели или фиксированного порога на независимом наборе.", ""]
    for family, t, (fn, fp, _, _) in folds:
        if fn or fp:
            lines.append(f"- `{family}`: порог без этого семейства — `{t}`; пропуски: {fn}, ложные блокировки: {fp}.")
    lines += ["", "Оценки разных порогов на тех же примерах зависимы. Ноль на наборе подбора не даёт "
              "статистической гарантии. Это синтетические данные и только этап смысловой оценки черновика, "
              "без остальных проверок Guard. Балл не калиброван как вероятность. Перед внедрением нужен "
              "новый слепой набор с группировкой вариантов одного сценария.", "", "## Источники и проверка", ""]
    for archive in archives:
        lines.append(f"- `{archive.path.name}`: {archive.report['evaluation_count']} запросов в матрице, "
                     f"SHA-256 `{sha256(archive.path.read_bytes()).hexdigest()}`. "
                     f"Победитель исходного сравнения: `{archive.report['winner']}`.")
    lines += ["- Начальный `mai-guard-v4-expanded.jsonl` не использован: есть только манифест.",
              "- Контрольные суммы обоих файлов корпуса сверены. Хеш `semantic_guard.py` в расширенном "
              "архиве соответствует `caec75469` с CRLF; изменение до `2c8d8a54d` меняет модель по "
              "умолчанию и перечень моделей для сверки источников, а не построитель запроса оценки. "
              "Точный хеш `semantic_guard.py` для 100-примерного архива не подтверждён в проверенных "
              "ревизиях; архив используется как исторический контроль, не как новый прогон."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    primary = load_archive("Основной расширенный набор", args.expanded, expanded,
                           "scripts/guard_model_cases_expanded.py", MODEL)
    historical = load_archive("Отдельный исходный набор", args.runtime, runtime,
                              "scripts/guard_model_cases.py", MODEL)
    if primary.report["winner"] != MODEL or len(primary.report["paired_case_ids"]) != 218:
        parser.error("The expanded archive does not reproduce the documented comparison")
    earlier_cases, main_cases = runtime.score_cases(), expanded.score_cases()
    if any({getattr(case, key) for case in earlier_cases} & {getattr(case, key) for case in main_cases}
           for key in ("id", "draft")):
        parser.error("Expected separate case IDs and exact drafts across archives")
    archives = (primary, historical)
    threshold = select_threshold(primary.observations)
    points = thresholds_for(tuple(case for archive in archives for case in archive.observations))
    folds = family_checks(primary.observations)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "guard_threshold_sweep_ru.csv", archives, points, folds=folds)
    write_svg(args.output_dir / "guard_threshold_sweep_ru.svg", archives, points, threshold)
    write_report(args.output_dir / "guard_threshold_recommendation_ru.md", archives, points, threshold, folds)
    print(f"{MODEL}; threshold={threshold}; {len(points)} points; primary and historical counts "
          f"(FN, FP, positives, negatives): {[metrics(a.observations, threshold) for a in archives]}")


if __name__ == "__main__":
    main()
