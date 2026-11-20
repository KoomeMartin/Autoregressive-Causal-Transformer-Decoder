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


def _mention_pattern(surfaces):
    alternation = "|".join(re.escape(s) for s in sorted(surfaces, key=len, reverse=True))
    return re.compile(f"{_LEFT}(?:{alternation}){_RIGHT}")


class Delexicalizer:
    """Replace entity values with ENT1, ENT2, ... and paste them back afterwards."""

    def __init__(self, include_numbers=False):
        self.include_numbers = include_numbers

    def _replaceable(self, value):
        return bool(re.search(r"[^\W\d_]", value)) or (self.include_numbers and bool(value.strip('" ')))

    def _numbering(self, triples):
        """{surface: placeholder} for every replaceable value, by first appearance."""
        numbering = {}
        for triple in triples:
            subject, _, obj = _split_triple(triple)
            for value in (subject, obj):
                surface = surface_form(value)
                if self._replaceable(value) and surface and surface not in numbering:
                    numbering[surface] = PLACEHOLDER.format(len(numbering) + 1)
        return numbering

    @staticmethod
    def _apply(triples, numbering):
        out = []
        for triple in triples:
            subject, relation, obj = _split_triple(triple)
            subject = numbering.get(surface_form(subject), subject)
            obj = numbering.get(surface_form(obj), obj)
            out.append(f"{subject} | {relation} | {obj}")
        return out

    def delex_triples(self, triples):
        """Test-time replacement: every name-like value becomes a placeholder.

        >>> Delexicalizer().delex_triples(["Alan_Bean | birth place | Wheeler,_Texas"])
        (['ENT1 | birth place | ENT2'], {'ENT1': 'Alan Bean', 'ENT2': 'Wheeler, Texas'})
        """
        numbering = self._numbering(triples)
        return self._apply(triples, numbering), {p: s for s, p in numbering.items()}

    def delex_pair(self, triples, reference):
        """Training-time replacement for one (triples, reference) pair.

        Names the reference writes exactly are replaced on both sides; the rest stay
        as text on both sides. Returns (triples, reference, mapping of used placeholders).

        >>> Delexicalizer().delex_pair(
        ...     ["United States | capital | Washington, D.C."],
        ...     "The capital of the U.S. is Washington, D.C.")
        (['United States | capital | ENT2'], 'The capital of the U.S. is ENT2', {'ENT2': 'Washington, D.C.'})
        """
        numbering = self._numbering(triples)
        present = {s: p for s, p in numbering.items()
                   if re.search(f"{_LEFT}{re.escape(s)}{_RIGHT}", reference)}
        if present:
            pattern = _mention_pattern(present)
            reference = pattern.sub(lambda m: present[m.group(0)], reference)
        # A name hidden inside a longer one ("Aarhus" inside "Aarhus Airport") may vanish
        # from the reference after replacement: keep only placeholders that survived.
        used = {s: p for s, p in present.items()
                if re.search(f"{_LEFT}{p}{_RIGHT}", reference)}
        # Entities left as text keep the wording they had in the input triples
        return self._apply(triples, used), reference, {p: s for s, p in used.items()}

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
    """What a good output should mention: the placeholders, or (without delex) the names."""
    if mapping:
        return list(mapping)
    return list(Delexicalizer()._numbering(triples))


def candidate_problems(text, required, mapping=None):
    """Count problems in one candidate text (before names are pasted back).

    missing:  required placeholders/names that never appear
    invalid:  placeholders the input does not have (e.g. ENT7 for a 2-entity input)
    repeats:  word 4-grams that occur more than once, plus character loops ("OOOOOO")
    empty:    nothing was written

    >>> candidate_problems("ENT1 is in ENT3.", ["ENT1", "ENT2"], {"ENT1": "A", "ENT2": "B"})
    {'missing': 1, 'invalid': 1, 'repeats': 0, 'empty': 0}
    """
    lowered = text.lower()
    missing = sum(not re.search(f"{_LEFT}{re.escape(r.lower())}{_RIGHT}", lowered) for r in required)
    invalid = 0
    if mapping is not None:
        invalid = sum(1 for p in _PLACEHOLDER_RE.findall(text) if f"ENT{p}" not in mapping)
    words = re.findall(r"\w+", lowered)
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    repeats = len(grams) - len(set(grams)) + len(re.findall(r"(.)\1{5,}", text))
    return {"missing": missing, "invalid": invalid, "repeats": repeats, "empty": int(not text.strip())}


def rank_key(problems, model_score):
    """Sort key: fewest problems first, the model's own score breaks ties.

    An empty text always ranks last; missing or invented entities count more than
    repetition, and the model score only decides between equally clean candidates.
    """
    return (problems["empty"], problems["missing"] + problems["invalid"], problems["repeats"], -model_score)


def fallback_sentence(triples):
    """Last resort when every candidate is empty: one plain clause per triple.

    >>> fallback_sentence(["Alan Bean | birth place | Wheeler, Texas"])
    'Alan Bean birth place Wheeler, Texas.'
    """
    clauses = []
    for triple in triples:
        subject, relation, obj = _split_triple(triple)
        clauses.append(f"{surface_form(subject)} {relation.replace('_', ' ')} {surface_form(obj)}")
    return ". ".join(clauses) + "."
