"""Surface forms used by the synthetic generator and the rule-based parser.

Each canonical value maps to the ways customers actually write it, grouped by language. Romanised
Hindi and Telugu are the common case in chat; native script shows up less often but does appear,
so a few forms are included for robustness.
"""

from __future__ import annotations

from typing import Literal

from orderparser.schema import ChangeAction, ChangePart, Garment, MeasurementName

Lang = Literal["en", "hi", "te"]
LANGS: tuple[Lang, ...] = ("en", "hi", "te")

SurfaceForms = dict[Lang, list[str]]

GARMENTS: dict[Garment, SurfaceForms] = {
    Garment.BLOUSE: {"en": ["blouse", "blous", "saree blouse"], "hi": ["blouse", "choli", "चोली"], "te": ["blouse", "ravika", "రవిక"]},
    Garment.KURTA: {"en": ["kurta", "kurti", "kurtha"], "hi": ["kurta", "kurti", "कुर्ता"], "te": ["kurta", "kurti"]},
    Garment.SALWAR: {"en": ["salwar", "salwar suit", "suit"], "hi": ["salwar", "salwar suit", "सलवार"], "te": ["salwar", "dress material"]},
    Garment.CHURIDAR: {"en": ["churidar", "churidar pant"], "hi": ["churidar", "chudidar"], "te": ["churidar", "chudidar"]},
    Garment.LEHENGA: {"en": ["lehenga", "lehnga", "lehenga choli"], "hi": ["lehenga", "lehnga", "लहंगा"], "te": ["lehenga", "langa", "langa voni", "లంగా"]},
    Garment.ANARKALI: {"en": ["anarkali", "anarkali dress"], "hi": ["anarkali"], "te": ["anarkali"]},
    Garment.SAREE_FALL: {"en": ["saree fall", "fall and pico", "fall pico"], "hi": ["saree fall", "fall pico"], "te": ["saree fall", "fall pico", "cheera fall"]},
    Garment.PETTICOAT: {"en": ["petticoat", "underskirt", "inskirt"], "hi": ["petticoat", "peticot"], "te": ["petticoat", "langa"]},
    Garment.SHIRT: {"en": ["shirt", "formal shirt"], "hi": ["shirt", "kameez", "कमीज़"], "te": ["shirt", "chokka", "చొక్కా"]},
    Garment.TROUSERS: {"en": ["pant", "pants", "trouser", "trousers"], "hi": ["pant", "patloon"], "te": ["pant", "pantu"]},
    Garment.SHERWANI: {"en": ["sherwani"], "hi": ["sherwani", "शेरवानी"], "te": ["sherwani"]},
    Garment.DRESS: {"en": ["dress", "frock", "gown"], "hi": ["frock", "dress"], "te": ["frock", "gown"]},
}

MEASUREMENTS: dict[MeasurementName, SurfaceForms] = {
    MeasurementName.BUST: {"en": ["bust", "chest", "upper chest"], "hi": ["chest", "chhati", "छाती"], "te": ["chest", "chaati", "ఛాతీ"]},
    MeasurementName.WAIST: {"en": ["waist", "wst"], "hi": ["kamar", "waist", "कमर"], "te": ["waist", "nadumu", "నడుము"]},
    MeasurementName.HIP: {"en": ["hip", "hips", "seat"], "hi": ["hip", "seat"], "te": ["hip", "seat"]},
    MeasurementName.SHOULDER: {"en": ["shoulder", "shldr", "sh"], "hi": ["shoulder", "kandha", "कंधा"], "te": ["shoulder", "bhujam", "భుజం"]},
    MeasurementName.LENGTH: {"en": ["length", "lenth", "full length"], "hi": ["length", "lambai", "लंबाई"], "te": ["length", "podavu", "పొడవు"]},
    MeasurementName.SLEEVE_LENGTH: {"en": ["sleeve length", "sleeve", "sleeves"], "hi": ["sleeve", "baju lambai", "bazu"], "te": ["sleeve", "chethulu podavu"]},
    MeasurementName.SLEEVE_ROUND: {"en": ["sleeve round", "arm round", "biceps"], "hi": ["baju round", "bazu gher"], "te": ["sleeve round", "chethi round"]},
    MeasurementName.ARMHOLE: {"en": ["armhole", "arm hole", "AH"], "hi": ["armhole", "mori"], "te": ["armhole"]},
    MeasurementName.FRONT_NECK: {"en": ["front neck", "front neck depth", "FN"], "hi": ["aage ka gala", "front gala"], "te": ["front neck", "mundu meda"]},
    MeasurementName.BACK_NECK: {"en": ["back neck", "back neck depth", "BN"], "hi": ["peeche ka gala", "back gala"], "te": ["back neck", "venaka meda"]},
    MeasurementName.NECK_ROUND: {"en": ["neck", "neck round", "collar"], "hi": ["gala", "collar", "गला"], "te": ["neck", "meda", "మెడ"]},
    MeasurementName.INSEAM: {"en": ["inseam", "inside length"], "hi": ["inseam", "andar ki lambai"], "te": ["inseam"]},
    MeasurementName.THIGH: {"en": ["thigh"], "hi": ["thigh", "jangh"], "te": ["thigh", "thoda"]},
}

# Words for the garment part a change applies to.
PARTS: dict[ChangePart, SurfaceForms] = {
    ChangePart.WHOLE: {"en": ["fitting", "overall"], "hi": ["fitting", "pura"], "te": ["fitting", "motham"]},
    ChangePart.SLEEVE: {"en": ["sleeve", "sleeves"], "hi": ["sleeve", "baju"], "te": ["sleeve", "chethulu"]},
    ChangePart.WAIST: {"en": ["waist"], "hi": ["kamar", "waist"], "te": ["waist", "nadumu"]},
    ChangePart.BUST: {"en": ["bust", "chest"], "hi": ["chest", "chhati"], "te": ["chest"]},
    ChangePart.HIP: {"en": ["hip", "seat"], "hi": ["hip"], "te": ["hip"]},
    ChangePart.LENGTH: {"en": ["length"], "hi": ["length", "lambai"], "te": ["length", "podavu"]},
    ChangePart.NECK: {"en": ["neck", "neckline"], "hi": ["gala", "neck"], "te": ["neck", "meda"]},
    ChangePart.SHOULDER: {"en": ["shoulder"], "hi": ["shoulder", "kandha"], "te": ["shoulder"]},
    ChangePart.ZIP: {"en": ["zip", "zipper", "chain"], "hi": ["zip", "chain"], "te": ["zip", "chain"]},
}

# Alteration phrases. "{part}" and "{amount}" are filled by the generator; phrases without
# "{amount}" are used when the customer gives no number.
CHANGES: dict[ChangeAction, SurfaceForms] = {
    ChangeAction.TAKE_IN: {
        "en": ["take in {part} by {amount}", "{part} tight by {amount}", "reduce {part} {amount}", "{part} is loose, take in"],
        "hi": ["{part} {amount} tight karo", "{part} thoda tight karna", "{part} {amount} kam karo", "{part} dheela hai tight kar do"],
        "te": ["{part} {amount} tight cheyandi", "{part} konchem tight cheyyali", "{part} {amount} thagginchandi", "{part} loose ga undi tight cheyandi"],
    },
    ChangeAction.LET_OUT: {
        "en": ["let out {part} by {amount}", "{part} loose by {amount}", "{part} too tight, loosen"],
        "hi": ["{part} {amount} loose karo", "{part} thoda dheela karna", "{part} {amount} badha do"],
        "te": ["{part} {amount} loose cheyandi", "{part} konchem loose cheyyali", "{part} {amount} penchandi"],
    },
    ChangeAction.SHORTEN: {
        "en": ["shorten {part} by {amount}", "cut {part} {amount}", "{part} {amount} shorter", "{part} too long, shorten"],
        "hi": ["{part} {amount} chhota karo", "{part} thoda short karo", "{part} {amount} kaat do"],
        "te": ["{part} {amount} short cheyandi", "{part} konchem thagginchandi", "{part} {amount} cut cheyandi"],
    },
    ChangeAction.LENGTHEN: {
        "en": ["lengthen {part} by {amount}", "{part} {amount} longer", "increase {part} {amount}"],
        "hi": ["{part} {amount} lamba karo", "{part} thoda lamba karna", "{part} {amount} badhao"],
        "te": ["{part} {amount} podavu cheyandi", "{part} konchem penchandi"],
    },
    ChangeAction.ADD_LINING: {"en": ["add lining", "with lining", "lining needed"], "hi": ["lining lagana", "astar lagao"], "te": ["lining veyyandi", "lining kavali"]},
    ChangeAction.CHANGE_NECK: {"en": ["change neck design", "new neck pattern", "make neck deeper"], "hi": ["gala ka design badlo", "gala gehra karo"], "te": ["neck design marchandi", "meda deep cheyandi"]},
    ChangeAction.ADD_SLEEVES: {"en": ["add sleeves", "put sleeves"], "hi": ["baju lagao", "sleeve lagana"], "te": ["sleeves pettandi", "chethulu veyyandi"]},
    ChangeAction.REMOVE_SLEEVES: {"en": ["sleeveless", "remove sleeves"], "hi": ["sleeveless karo", "baju hata do"], "te": ["sleeveless cheyandi", "chethulu teeseyandi"]},
    ChangeAction.ADD_PADS: {"en": ["add pads", "with cups", "padded"], "hi": ["pad lagao", "cups lagana"], "te": ["pads pettandi", "cups veyyandi"]},
    ChangeAction.REPAIR: {"en": ["fix the {part}", "repair {part}", "{part} is broken"], "hi": ["{part} theek karo", "{part} kharab hai"], "te": ["{part} repair cheyandi", "{part} paadayindi"]},
}

# Relative day words. Values are day offsets from the message date.
RELATIVE_DAYS: dict[int, SurfaceForms] = {
    0: {"en": ["today", "by tonight", "tdy"], "hi": ["aaj", "aaj hi", "आज"], "te": ["ivala", "ee roju"]},
    1: {"en": ["tomorrow", "tmrw", "tmr"], "hi": ["kal", "kal tak", "कल"], "te": ["repu", "repu lopala", "రేపు"]},
    2: {"en": ["day after tomorrow", "in 2 days"], "hi": ["parso", "parson tak"], "te": ["ellundi", "ఎల్లుండి"]},
    7: {"en": ["in a week", "within a week", "next week"], "hi": ["ek hafte me", "agle hafte"], "te": ["oka vaaram lo", "next week"]},
}

WEEKDAYS: dict[int, SurfaceForms] = {
    0: {"en": ["monday", "mon"], "hi": ["somvar", "monday"], "te": ["somavaram", "monday"]},
    1: {"en": ["tuesday", "tue"], "hi": ["mangalvar", "tuesday"], "te": ["mangalavaram", "tuesday"]},
    2: {"en": ["wednesday", "wed"], "hi": ["budhvar", "wednesday"], "te": ["budhavaram", "wednesday"]},
    3: {"en": ["thursday", "thu"], "hi": ["guruvar", "thursday"], "te": ["guruvaram", "thursday"]},
    4: {"en": ["friday", "fri"], "hi": ["shukravar", "friday"], "te": ["sukravaram", "friday"]},
    5: {"en": ["saturday", "sat"], "hi": ["shanivar", "saturday"], "te": ["shanivaram", "saturday"]},
    6: {"en": ["sunday", "sun"], "hi": ["ravivar", "sunday"], "te": ["aadivaram", "sunday"]},
}

# Wrappers around a deadline expression ("{d}" is the day phrase).
DEADLINE_TEMPLATES: SurfaceForms = {
    "en": ["need it by {d}", "by {d}", "before {d} pls", "deliver {d}", "{d} is the function"],
    "hi": ["{d} tak chahiye", "{d} tak de dena", "{d} ko function hai", "{d} se pehle"],
    "te": ["{d} lopala kavali", "{d} ki ivvandi", "{d} function undi", "{d} kalla ready cheyandi"],
}

MONTHS: list[list[str]] = [
    ["jan", "january"], ["feb", "february"], ["mar", "march"], ["apr", "april"], ["may"], ["jun", "june"],
    ["jul", "july"], ["aug", "august"], ["sep", "sept", "september"], ["oct", "october"], ["nov", "november"],
    ["dec", "december"],
]

REFERENCES: dict[str, SurfaceForms] = {
    "photo": {"en": ["sent the photo", "pic attached", "same as photo", "design in the pic"], "hi": ["photo bheja hai", "photo jaisa", "pic dekh lo"], "te": ["photo pampanu", "photo lo laaga", "pic chudandi"]},
    "link": {"en": ["link: {url}", "like this {url}", "design {url}"], "hi": ["ye dekho {url}", "{url} jaisa"], "te": ["idi chudandi {url}", "{url} laaga"]},
    "previous_order": {"en": ["same as last time", "same as previous order", "like the last blouse"], "hi": ["pichli baar jaisa", "pehle wala jaisa"], "te": ["last time laaga", "mundu order laaga"]},
}

GREETINGS: SurfaceForms = {
    "en": ["hi", "hello", "hii", "good morning", "hey"],
    "hi": ["namaste", "bhaiya", "didi", "ji", "hello bhaiya"],
    "te": ["namaskaram", "anna", "akka", "garu", "hello anna"],
}

ORDER_OPENERS: SurfaceForms = {
    "en": ["need a {g} stitched", "want to stitch {g}", "{g} stitching", "please make {g}", "alteration for my {g}"],
    "hi": ["{g} stitch karna hai", "{g} banana hai", "{g} silwana hai", "mera {g} alter karna hai"],
    "te": ["{g} kuttali", "{g} stitch cheyyali", "{g} kavali", "naa {g} alter cheyyali"],
}

FILLERS: SurfaceForms = {
    "en": ["pls", "please", "urgent", "thanks", "ok?"],
    "hi": ["jaldi", "please", "dhanyavad", "theek hai?", "zaroor"],
    "te": ["tondaraga", "please", "thanks andi", "sare na?", "kachitanga"],
}

EMOJIS: list[str] = ["🙏", "😊", "👍", "❤️", "🙂", "😅", "✨", "👗"]

MEASUREMENT_UNITS: dict[str, list[str]] = {
    "in": ["", " inch", " inches", "in", '"', " in"],
    "cm": [" cm", "cm", " cms"],
}


def all_forms(table: dict[object, SurfaceForms]) -> dict[str, object]:
    """Flatten a table into {lowercased surface form: canonical value}.

    When a form maps to more than one canonical value (e.g. "langa" for lehenga and petticoat)
    the first one wins; callers that care about ambiguity should check ``ambiguous_forms``.
    """
    out: dict[str, object] = {}
    for canonical, by_lang in table.items():
        for forms in by_lang.values():
            for form in forms:
                out.setdefault(form.lower(), canonical)
    return out


def ambiguous_forms(table: dict[object, SurfaceForms]) -> dict[str, set[object]]:
    """Surface forms that map to more than one canonical value."""
    seen: dict[str, set[object]] = {}
    for canonical, by_lang in table.items():
        for forms in by_lang.values():
            for form in forms:
                seen.setdefault(form.lower(), set()).add(canonical)
    return {form: values for form, values in seen.items() if len(values) > 1}
