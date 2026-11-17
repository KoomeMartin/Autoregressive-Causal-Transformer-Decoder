"""Triple normalisation and seeded entity-name swapping for WebNLG SFT (HW4P2).

Why: the Kaggle test set is mostly WebNLG 2020 test graphs with the entities renamed
to invented names (about 90% of test entities never occur in training). A model trained
only on real names learns to recall names it has seen instead of copying the ones in
the input. Two remedies, both used in WebNLG work on unseen entities (delexicalisation
and mention replacement):

1. normalize_triples: "Alan_Bean | birthPlace | Wheeler,_Texas" becomes
   "Alan Bean | birth place | Wheeler, Texas", so input names use the same GPT-2 tokens
   as the words the model must write. Applied to train, dev and test prompts alike.
2. EntitySwapper: replaces name words in the triples AND in the reference with invented
   or rare names, consistently, so the only way to get the reference right is to copy.

Everything is deterministic: the replacement for a training pair depends only on
(seed, epoch, pair index), never on worker scheduling or Python's hash seed.
"""
import random
import re

# Words that describe what an entity is rather than which one it is. They are kept
# so swapped names look like the test names ("Westhaven International Airport",
# "University of Cedral", "Federated States of Arden").
KEEP_WORDS = frozenset("""
Aerodrome Air Airport Airlines Airways Base Force Army Navy Corps Regiment Division
University College Institute School Academy Technology Science Sciences Research Library
County City Town Township Village District Province State States Region Territory Kingdom
Republic Federation Federated Union United National International Regional Municipal Central
North South East West Northern Southern Eastern Western Upper Lower Greater New Old Saint
Mount Lake River Island Islands Bay Sea Ocean Valley Hill Hills Park Bridge Street Road Avenue
Square Station Railway Tower Hall Stadium Arena Ground Church Cathedral Museum Hospital Center
Centre Theatre Theater Club Football Soccer League Cup Championship Team Party Records Band
Group Company Corporation Incorporated Inc Ltd Limited Bank Department Ministry Council
Assembly Senate House Court Supreme Royal General Prime Minister President Governor Mayor
Battle War Award Prize Medal Order Cross Album Film Song Novel Book Series Language People
January February March April May June July August September October November December
The And For With From
""".split())

# Invented names in the style of the test set ("Veloria", "Maviri", "Valdora", "Seravela")
_ONSETS = "b c d f g h k l m n p r s t v z br dr gr tr st th ch sh v l m n r s t".split()
_VOWELS = "a e i o u a e i o a ia io".split()
_CODAS = ("", "", "", "", "n", "r", "l", "s", "nd")
_LETTERS = r"[^\W\d_]+"                 # a run of letters; "_" and digits split words
_LEFT, _RIGHT = r"(?<![^\W_])", r"(?![^\W_])"   # letter/digit boundaries; "_" counts as a gap


def _split_triple(triple):
    parts = [part.strip() for part in triple.split("|")]
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"Triple must be 'subject | relation | object': {triple!r}")
    return parts


def _normalize_entity(text):
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip()


def _normalize_relation(text):
    text = text.replace("_", " ")
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)        # camelCase -> camel Case
    words = [w.lower() if w[:1].isupper() and not w.isupper() else w for w in text.split()]
    return " ".join(words)


def normalize_triples(triples):
    """Underscores to spaces in names; split camelCase relations. Idempotent."""
    out = []
    for triple in triples:
        subject, relation, obj = _split_triple(triple)
        out.append(" | ".join((_normalize_entity(subject), _normalize_relation(relation),
                               _normalize_entity(obj))))
    return out


def normalize_records(records):
    """Copies of records with normalised triples; references are untouched."""
    return [{**record, "triples": normalize_triples(record["triples"])} for record in records]


def _word_pattern(words):
    alternation = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(f"{_LEFT}(?:{alternation}){_RIGHT}")


class EntitySwapper:
    """Consistently replace name words in triples and references.

    A word is swapped only when it can be swapped everywhere: for every reference it
    either appears with the same capitalisation, or does not appear at all (in any case).
    So "Alan_Bean ... Bean was a test pilot" swaps "Bean" in both places, while
    "Healthcare" (written "healthcare" in the text) is left alone.

    Args:
        name_words: Rare capitalised words from training entities (real-looking names).
        pseudo_word_prob: Probability that a replacement is an invented word instead.
        keep_words: Descriptive words never swapped (Airport, University, of, ...).
    """

    def __init__(self, name_words, pseudo_word_prob=0.5, keep_words=KEEP_WORDS):
        if not 0.0 <= pseudo_word_prob <= 1.0:
            raise ValueError("pseudo_word_prob must be in [0, 1]")
        self.name_words = sorted(set(name_words))
        if not self.name_words and pseudo_word_prob < 1.0:
            raise ValueError("No name words available; use pseudo_word_prob=1.0")
        self.pseudo_word_prob = pseudo_word_prob
        self.keep_words = frozenset(keep_words)

    @classmethod
    def from_records(cls, records, pseudo_word_prob=0.5, max_entities_per_word=3,
                     keep_words=KEEP_WORDS):
        """Build the name pool from training triples (sorted, so the pool is reproducible).

        Pool words are rare words from entity names that never appear in lower case in
        the references, so ordinary nouns ("Merit", "Officer", "Zone") are left out.
        """
        counts, lowercase_text = {}, set()
        for record in records:
            for triple in record["triples"]:
                subject, _, obj = _split_triple(triple)
                for entity in {subject, obj}:
                    for word in set(re.findall(_LETTERS, entity)):
                        counts[word] = counts.get(word, 0) + 1
            for reference in record.get("references", []):
                lowercase_text.update(w for w in re.findall(_LETTERS, reference) if w.islower())
        words = [w for w, c in counts.items()
                 if c <= max_entities_per_word and cls._is_name_word(w, keep_words)
                 and w.lower() not in lowercase_text]
        return cls(words, pseudo_word_prob, keep_words)

    @staticmethod
    def _is_name_word(word, keep_words):
        return (len(word) >= 3 and word[0].isupper() and not word.isupper()
                and word not in keep_words)

    def _candidates(self, triples):
        seen, ordered = set(), []
        for triple in triples:
            subject, _, obj = _split_triple(triple)
            for entity in (subject, obj):
                for word in re.findall(_LETTERS, entity):
                    if word not in seen and self._is_name_word(word, self.keep_words):
                        seen.add(word)
                        ordered.append(word)
        return ordered

    @staticmethod
    def _consistent(word, references):
        exact = re.compile(f"{_LEFT}{re.escape(word)}{_RIGHT}")
        loose = re.compile(f"{_LEFT}{re.escape(word)}{_RIGHT}", re.IGNORECASE)
        return all(exact.search(ref) or not loose.search(ref) for ref in references)

    def _pseudo_word(self, rng):
        syllables = rng.choice((2, 2, 3, 3, 4))
        word = "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(syllables))
        return (word + rng.choice(_CODAS)).capitalize()

    def _new_word(self, rng, taken):
        for _ in range(100):
            if rng.random() < self.pseudo_word_prob:
                word = self._pseudo_word(rng)
            else:
                word = rng.choice(self.name_words)
            if word not in taken and word.lower() not in taken:
                return word
        raise RuntimeError("Could not find an unused replacement word")

    def swap(self, triples, references, rng):
        """Return (new_triples, new_references, mapping); mapping is {} if nothing changed."""
        candidates = [w for w in self._candidates(triples) if self._consistent(w, references)]
        if not candidates:
            return list(triples), list(references), {}
        text = " ".join(list(triples) + list(references))
        taken = set(re.findall(_LETTERS, text)) | {w.lower() for w in re.findall(_LETTERS, text)}
        mapping = {}
        for word in candidates:
            new = self._new_word(rng, taken)
            mapping[word] = new
            taken.update((new, new.lower()))
        pattern = _word_pattern(mapping)
        replace = lambda match: mapping[match.group(0)]

        new_triples = []
        for triple in triples:
            subject, relation, obj = _split_triple(triple)
            new_triples.append(" | ".join((pattern.sub(replace, subject), relation,
                                           pattern.sub(replace, obj))))
        new_references = [pattern.sub(replace, ref) for ref in references]
        return new_triples, new_references, mapping

    def fictionalize(self, records, seed, namespace="fictional"):
        """Deterministic renamed copies of labelled records (all references swapped together).

        Used as the checkpoint-selection set: it behaves like the Kaggle test, where names
        cannot be recalled from training. Records with nothing swappable stay unchanged.
        """
        out = []
        for record in records:
            rng = random.Random(f"{seed}:{namespace}:{record['id']}")
            triples, references, mapping = self.swap(record["triples"], record["references"], rng)
            out.append({**record, "triples": triples, "references": references,
                        "swapped_words": mapping})
        return out
