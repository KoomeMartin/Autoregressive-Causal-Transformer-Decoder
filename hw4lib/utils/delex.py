"""Delexicalisation (placeholders for names) and candidate checks for WebNLG SFT (HW4P2).

The idea in one example
-----------------------
Input triples:   Aarhus_Airport | cityServed | "Aarhus, Denmark"
Reference:       Aarhus Airport serves the city of Aarhus, Denmark.

What the model is trained on (names replaced by numbered placeholders):
    triples:     ENT1 | city served | ENT2
    reference:   ENT1 serves the city of ENT2.
    mapping:     {"ENT1": "Aarhus Airport", "ENT2": "Aarhus, Denmark"}

At test time the same replacement is made on the input, the model writes
"ENT1 serves the city of ENT2.", and the names are pasted back from the mapping
("relexicalisation"). The model never sees or writes a real name, so it cannot
misspell one ("Sitearapur"), invent one ("Evanetus"), or recall a memorised one
("Agustin" for "Mara Stein"). It only has to learn sentence patterns per relation.

Rules
-----
- Only name-like values (containing a letter) become placeholders. Pure numbers and
  dates ("2702.0", "1734-01-01") stay as text, because references often reformat
  them ("1 January 1734"); set include_numbers=True to replace them too.
- Placeholders are numbered by first appearance in the triples, so the same input
  always gets the same numbering (training and test agree).
- The text pasted back is the name without quotes, underscores or a trailing
  disambiguator: "Echoes_(The_Winterlights_album)" -> "Echoes".
- Training: a name becomes a placeholder only if the reference writes it exactly
  that way. If the reference says "the U.S." for United_States, that entity stays
  as text in BOTH the triples and the reference, so the model is never asked to
  produce text it cannot see.
- Test: every name-like value becomes a placeholder (there is no reference to check).
"""
import re

PLACEHOLDER = "ENT{}"
_PLACEHOLDER_RE = re.compile(r"ENT(\d+)")
_LEFT, _RIGHT = r"(?<![^\W_])", r"(?![^\W_])"   # no letter/digit directly before/after


def _split_triple(triple):
    parts = [part.strip() for part in triple.split("|")]
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"Triple must be 'subject | relation | object': {triple!r}")
    return parts


def surface_form(value):
    """How a triple value is usually written in text.

    >>> surface_form('"Aarhus, Denmark"'), surface_form("Echoes_(The_Winterlights_album)")
    ('Aarhus, Denmark', 'Echoes')
    """
    text = re.sub(r"\s+", " ", value.strip().strip('"').replace("_", " ")).strip()
    without_note = re.sub(r"\s*\([^()]*\)$", "", text).strip()
    return without_note or text


MONTHS = ("January February March April May June July August September October "
          "November December").split()
_ISO_DATE = re.compile(r'"?(\d{4})-(\d{2})-(\d{2})"?')
_PLAIN_NUMBER = re.compile(r'"?[-+]?\d[\d,]*(?:\.\d+)?"?')
_NUM_LEFT, _NUM_RIGHT = r"(?<![\w.,])", r"(?![\w]|[.,]\d)"   # "98" must not match inside "98.5"


def _with_commas(integer):
    sign, digits = ("-", integer[1:]) if integer.startswith("-") else ("", integer)
    return sign + f"{int(digits):,}"


def value_info(value, include_numbers=False):
    """How one triple value is replaced: (key, text pasted back, [regex for mentions]).

    Returns None for a value that stays as text. Names match exactly; dates and numbers
    (only with include_numbers) match the ways references usually write them, and are
    always pasted back in one fixed form.

    >>> value_info("1945-04-27", include_numbers=True)[1]
    '27 April 1945'
    >>> value_info('"27400"', include_numbers=True)[1], value_info("2702.0", include_numbers=True)[1]
    ('27400', '2702.0')
    >>> value_info("1945-04-27") is None   # numbers off: stays text
    True
    """
    raw = value.strip()
    date = _ISO_DATE.fullmatch(raw)
    if date:
        year, month, day = date.groups()
        if not include_numbers or not 1 <= int(month) <= 12 or not 1 <= int(day) <= 31:
            return None
        name, d = MONTHS[int(month) - 1], int(day)
        day_re = rf"0?{d}(?:st|nd|rd|th)?"
        patterns = [rf"(?:the )?{day_re}(?: of)? {name},? {year}",     # 27 April 1945 / the 27th of April, 1945
                    rf"{name} (?:the )?{day_re},? {year}",              # April 27, 1945 / April 27th 1945
                    re.escape(f"{year}-{month}-{day}")]                 # 1945-04-27
        return (f"date:{year}-{month}-{day}", f"{d} {name} {year}",
                [rf"(?<!\w)(?:{p})(?!\w)" for p in patterns])
    if _PLAIN_NUMBER.fullmatch(raw):
        if not include_numbers:
            return None
        text = raw.strip('"')
        variants = {text, text.replace(",", "")}
        integer, _, fraction = text.replace(",", "").partition(".")
        if fraction and set(fraction) == {"0"}:      # "98.0" is often written "98"
            variants.add(integer)
        if integer.lstrip("-+").isdigit() and len(integer.lstrip("-+")) > 3:
            grouped = _with_commas(integer.lstrip("+"))
            variants.add(grouped + (f".{fraction}" if fraction and set(fraction) != {"0"} else ""))
        return (f"num:{text}", text,
                [f"{_NUM_LEFT}{re.escape(v)}{_NUM_RIGHT}" for v in sorted(variants, key=len, reverse=True)])
    if re.search(r"[^\W\d_]", raw):                  # a name (has a letter)
        surface = surface_form(value)
        return (surface, surface, [f"{_LEFT}{re.escape(surface)}{_RIGHT}"])
    if include_numbers and raw.strip('" '):          # other literals such as "08/26"
        text = raw.strip('"').strip()
        return (f"lit:{text}", text, [f"{_NUM_LEFT}{re.escape(text)}{_NUM_RIGHT}"])
    return None


class Delexicalizer:
    """Replace entity values with ENT1, ENT2, ... and paste them back afterwards."""

    def __init__(self, include_numbers=False):
        self.include_numbers = include_numbers

    def _info(self, value):
        return value_info(value, self.include_numbers)

    def _numbering(self, triples):
        """{key: (placeholder, text pasted back, patterns)} by first appearance."""
        numbering = {}
        for triple in triples:
            subject, _, obj = _split_triple(triple)
            for value in (subject, obj):
                info = self._info(value)
                if info and info[0] not in numbering:
                    numbering[info[0]] = (PLACEHOLDER.format(len(numbering) + 1), info[1], info[2])
        return numbering

    def _apply(self, triples, numbering):
        out = []
        for triple in triples:
            parts = _split_triple(triple)
            for i in (0, 2):
                info = self._info(parts[i])
                if info and info[0] in numbering:
                    parts[i] = numbering[info[0]][0]
            out.append(" | ".join(parts))
        return out

    def delex_triples(self, triples):
        """Test-time replacement: every name (and number, if enabled) becomes a placeholder.

        >>> Delexicalizer().delex_triples(["Alan_Bean | birth place | Wheeler,_Texas"])
        (['ENT1 | birth place | ENT2'], {'ENT1': 'Alan Bean', 'ENT2': 'Wheeler, Texas'})
        """
        numbering = self._numbering(triples)
        return self._apply(triples, numbering), {p: text for p, text, _ in numbering.values()}

    def delex_pair(self, triples, reference):
        """Training-time replacement for one (triples, reference) pair.

        Values the reference mentions are replaced on both sides; the rest stay as text
        on both sides. Returns (triples, reference, mapping of used placeholders).

        >>> Delexicalizer().delex_pair(
        ...     ["United States | capital | Washington, D.C."],
        ...     "The capital of the U.S. is Washington, D.C.")
        (['United States | capital | ENT2'], 'The capital of the U.S. is ENT2', {'ENT2': 'Washington, D.C.'})
        >>> Delexicalizer(include_numbers=True).delex_pair(
        ...     ["Ada | birth date | 1945-04-27"], "Ada was born on the 27th of April, 1945.")[1]
        'ENT1 was born on ENT2.'
        """
        numbering = self._numbering(triples)
        present = {key: entry for key, entry in numbering.items()
                   if any(re.search(p, reference) for p in entry[2])}
        # Mentions of values that stay text, written with different casing ("Aarhus airport"
        # for Aarhus_Airport): nothing inside them may become a placeholder, or the model
        # would learn to write "ENT2 airport" for a subject it was shown as text.
        protected = [m.span() for key, entry in numbering.items() if key not in present
                     for p in entry[2] for m in re.finditer(p, reference, re.IGNORECASE)]
        if present:
            # One pass over all mentions; dates first, then longer values before shorter
            # ones, so "Aarhus Airport" wins over "Aarhus" and a date over its year
            ordered = sorted(((p, entry[0], key) for key, entry in present.items() for p in entry[2]),
                             key=lambda item: (not item[2].startswith("date:"), -len(item[2])))
            groups = {f"g{i}": placeholder for i, (_, placeholder, _) in enumerate(ordered)}
            pattern = re.compile("|".join(f"(?P<g{i}>{p})" for i, (p, _, _) in enumerate(ordered)))
            def replace(match):
                inside = any(s <= match.start() and match.end() <= e and (s, e) != match.span()
                             for s, e in protected)
                return match.group(0) if inside else groups[match.lastgroup]
            reference = pattern.sub(replace, reference)
        # A value hidden inside a longer one ("Aarhus" inside "Aarhus Airport") may vanish
        # from the reference after replacement: keep only placeholders that survived.
        used = {key: entry for key, entry in present.items()
                if re.search(f"{_LEFT}{entry[0]}{_RIGHT}", reference)}
        # Values left as text keep the wording they had in the input triples
        return self._apply(triples, used), reference, {p: text for p, text, _ in used.values()}

    def delex_records(self, records, first_reference_only=False):
        """One delexicalised record per (triples, reference) pair, for SFTDataset.

        Each output record has a single reference, so use expand_references=True for
        training (one example per pair) - or first_reference_only=True for dev loss.
        """
        out = []
        for record in records:
            references = record["references"][:1] if first_reference_only else record["references"]
            for k, reference in enumerate(references):
                triples, new_reference, mapping = self.delex_pair(record["triples"], reference)
                out.append({"id": f"{record['id']}#{k}", "triples": triples,
                            "references": [new_reference], "mapping": mapping})
        return out

    @staticmethod
    def relex(text, mapping):
        """Paste names back; a placeholder the input did not have is dropped.

        >>> Delexicalizer.relex("ENT1 serves the city of ENT2.", {"ENT1": "Aarhus Airport", "ENT2": "Aarhus"})
        'Aarhus Airport serves the city of Aarhus.'
        """
        text = _PLACEHOLDER_RE.sub(lambda m: mapping.get(m.group(0), ""), text)
        text = re.sub(r"\s+([,.;:!?')])", r"\1", re.sub(r"\s{2,}", " ", text))
        return text.strip()


# ---------------------------------------------------------------------------------
# Candidate checks (used to pick among beam-search candidates; see SFTTrainer.generate)
# ---------------------------------------------------------------------------------

def required_mentions(triples, mapping=None):
    """What a good output should mention: the placeholders in these triples, or (without
    delex) the names."""
    if mapping:
        text = " ".join(triples)
        return [p for p in mapping if re.search(f"{_LEFT}{p}{_RIGHT}", text)]
    return [text for _, text, _ in Delexicalizer()._numbering(triples).values()]


_STOP_WORDS = frozenset("with from that this have been into than also name number type".split())


def relation_cues(triples, known_relations):
    """Word stems that should appear when a relation was never seen in training.

    For a relation the model has learned ("birth place"), it knows phrasings like "born
    in", so nothing is required. For an unseen one ("cinematography"), the safest
    phrasing reuses the relation's own words, so a candidate that never mentions them
    probably mistranslated it ("published by" for cinematography).

    Stems are the first 4 letters, so "written" counts for "writer" and "produced" for
    "producer".

    >>> relation_cues(["ENT1 | cinematography | ENT2", "ENT1 | birth place | ENT3"], {"birth place"})
    [('cinematography', ['cine'])]
    """
    if not known_relations:
        return []
    cues, seen = [], set()
    for triple in triples:
        relation = _split_triple(triple)[1]
        if relation in known_relations or relation in seen:
            continue
        seen.add(relation)
        stems = [w[:4] for w in re.findall(r"[a-z]+", relation.lower())
                 if len(w) >= 4 and w not in _STOP_WORDS]
        if stems:
            cues.append((relation, stems))
    return cues


def candidate_problems(text, required, mapping=None, cues=()):
    """Count problems in one candidate text (before names are pasted back).

    missing:   required placeholders/names that never appear
    invalid:   placeholders the input does not have (e.g. ENT7 for a 2-entity input)
    relation:  unseen relations whose own words never appear (see relation_cues)
    repeats:   word 4-grams that occur more than once, plus character loops ("OOOOOO")
    empty:     nothing was written

    >>> candidate_problems("ENT1 is in ENT3.", ["ENT1", "ENT2"], {"ENT1": "A", "ENT2": "B"})
    {'missing': 1, 'invalid': 1, 'relation': 0, 'repeats': 0, 'empty': 0}
    >>> candidate_problems("ENT1 was published by ENT2.", ["ENT1", "ENT2"], {}, [("cinematography", ["cine"])])["relation"]
    1
    """
    lowered = text.lower()
    missing = sum(not re.search(f"{_LEFT}{re.escape(r.lower())}{_RIGHT}", lowered) for r in required)
    invalid = 0
    if mapping is not None:
        invalid = sum(1 for p in _PLACEHOLDER_RE.findall(text) if f"ENT{p}" not in mapping)
    relation = sum(not any(stem in lowered for stem in stems) for _, stems in cues)
    words = re.findall(r"\w+", lowered)
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    repeats = len(grams) - len(set(grams)) + len(re.findall(r"(.)\1{5,}", text))
    return {"missing": missing, "invalid": invalid, "relation": relation, "repeats": repeats,
            "empty": int(not text.strip())}


def rank_key(problems, model_score):
    """Sort key: fewest problems first, the model's own score breaks ties.

    Order of importance: empty text, missing or invented values, unseen relations not
    put into words, repetition; the model score only decides between equally clean ones.
    """
    return (problems["empty"], problems["missing"] + problems["invalid"], problems.get("relation", 0),
            problems["repeats"], -model_score)


_PREPOSITIONS = ("by", "of", "in", "to", "for", "from", "with", "as", "at", "on")


def fact_sentence(subject, relation, obj):
    """A plain sentence for one triple, phrased from the relation label.

    >>> fact_sentence("X", "spouse", "Y"), fact_sentence("X", "preceded by", "Y"), fact_sentence("X", "is part of", "Y")
    ('The spouse of X is Y.', 'X is preceded by Y.', 'X is part of Y.')
    """
    words = relation.split()
    if words and words[0] in ("is", "has", "was"):
        return f"{subject} {relation} {obj}."
    if words and words[-1] in _PREPOSITIONS:
        return f"{subject} is {relation} {obj}."
    return f"The {relation} of {subject} is {obj}."


def fill_missing_facts(text, prompt_triples, required):
    """Append a plain sentence for each fact whose value the text left out.

    Works on the placeholder text (before pasting back). Only triples with a missing
    required value are added, each value once (see fact_sentence for the wording).

    >>> fill_missing_facts("ENT1 was born in ENT2.", ["ENT1 | birth place | ENT2", "ENT1 | spouse | ENT3"],
    ...                    ["ENT1", "ENT2", "ENT3"])
    'ENT1 was born in ENT2. The spouse of ENT1 is ENT3.'
    """
    lowered = text.lower()
    missing = {r for r in required if not re.search(f"{_LEFT}{re.escape(r.lower())}{_RIGHT}", lowered)}
    added = []
    for triple in prompt_triples:
        subject, relation, obj = _split_triple(triple)
        target = obj if obj in missing else subject if subject in missing else None
        if target is None:
            continue
        added.append(fact_sentence(subject, relation, obj))
        missing.discard(target)
    if not added:
        return text
    text = text.rstrip()
    if text and text[-1] not in ".!?":
        text += "."
    return (text + " " + " ".join(added)).strip()


def split_unseen_relations(triples, known_relations):
    """Split triples into (relations the model learned, relations it never saw).

    With generation.unseen_relations: template, the model only writes about the first
    group and each triple of the second group becomes one plain sentence (fact_sentence).
    On the test, the model reworded unseen relations wrongly 70% of the time
    ("Tom Simon is the former name of ..." for producer); the template keeps the
    relation's own words: "The producer of X is Tom Simon."

    >>> split_unseen_relations(["ENT1 | birth place | ENT2", "ENT1 | producer | ENT3"], {"birth place"})
    (['ENT1 | birth place | ENT2'], ['ENT1 | producer | ENT3'])
    """
    learned, unseen = [], []
    for triple in triples:
        (learned if _split_triple(triple)[1] in known_relations else unseen).append(triple)
    return learned, unseen


def template_sentences(triples):
    """One plain sentence per triple, in input order.

    >>> template_sentences(["ENT1 | producer | ENT2", "ENT1 | runtime | ENT3"])
    'The producer of ENT1 is ENT2. The runtime of ENT1 is ENT3.'
    """
    return " ".join(fact_sentence(*_split_triple(triple)) for triple in triples)


def load_known_relations(train_file, normalize=True):
    """Set of relation labels in the training data, written as the prompts write them."""
    import json
    from pathlib import Path
    from .augment import normalize_triples
    relations = set()
    with Path(train_file).open(encoding="utf-8") as file:
        for line in file:
            triples = json.loads(line)["triples"]
            for triple in (normalize_triples(triples) if normalize else triples):
                relations.add(_split_triple(triple)[1])
    return relations


def fallback_sentence(triples):
    """Last resort when every candidate is empty: one plain sentence per triple.

    >>> fallback_sentence(["Alan Bean | birth place | Wheeler, Texas"])
    'The birth place of Alan Bean is Wheeler, Texas.'
    """
    sentences = []
    for triple in triples:
        subject, relation, obj = _split_triple(triple)
        sentences.append(fact_sentence(surface_form(subject), relation.replace("_", " "), surface_form(obj)))
    return " ".join(sentences)
