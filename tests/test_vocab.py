import pytest

from orderparser import vocab
from orderparser.schema import ChangeAction, ChangePart, Garment, MeasurementName


@pytest.mark.parametrize(
    "table, enum, skip",
    [
        (vocab.GARMENTS, Garment, {Garment.OTHER}),
        (vocab.MEASUREMENTS, MeasurementName, set()),
        (vocab.PARTS, ChangePart, set()),
        (vocab.CHANGES, ChangeAction, set()),
    ],
)
def test_every_value_has_forms_in_every_language(table, enum, skip) -> None:
    for value in enum:
        if value in skip:
            continue
        assert value in table, value
        for lang in vocab.LANGS:
            assert table[value].get(lang), (value, lang)


def test_change_templates_only_use_known_slots() -> None:
    for by_lang in vocab.CHANGES.values():
        for forms in by_lang.values():
            for form in forms:
                form.format(part="sleeve", amount="1 inch")


def test_deadline_tables_cover_all_languages() -> None:
    for table in (vocab.RELATIVE_DAYS, vocab.WEEKDAYS):
        for by_lang in table.values():
            assert set(by_lang) == set(vocab.LANGS)
    assert len(vocab.WEEKDAYS) == 7
    assert len(vocab.MONTHS) == 12


def test_flatten_and_ambiguity() -> None:
    forms = vocab.all_forms(vocab.GARMENTS)
    assert forms["ravika"] == Garment.BLOUSE
    ambiguous = vocab.ambiguous_forms(vocab.GARMENTS)
    assert ambiguous == {"langa": {Garment.LEHENGA, Garment.PETTICOAT}}
