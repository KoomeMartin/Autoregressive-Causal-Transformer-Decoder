"""Delexicalisation, candidate checks, and the decoding safeguards in SFTTrainer.generate."""
import torch
from torch import nn

from hw4lib.utils.delex import (Delexicalizer, candidate_problems, fallback_sentence, rank_key,
                                required_mentions, surface_form)
from tests.test_sft_dataset import TinyTokenizer


def test_surface_form_strips_quotes_underscores_and_disambiguator():
    assert surface_form('"Aarhus, Denmark"') == "Aarhus, Denmark"
    assert surface_form("Echoes_(The_Winterlights_album)") == "Echoes"
    assert surface_form("(1)") == "(1)"            # never reduced to nothing


def test_delex_pair_replaces_both_sides_longest_name_first():
    d = Delexicalizer()
    triples, ref, mapping = d.delex_pair(
        ["Aarhus Airport | city served | Aarhus", "Aarhus Airport | runway length | 2702.0"],
        "Aarhus Airport serves Aarhus and its runway is 2702.0 long.")
    assert triples == ["ENT1 | city served | ENT2", "ENT1 | runway length | 2702.0"]
    assert ref == "ENT1 serves ENT2 and its runway is 2702.0 long."   # numbers stay text
    assert mapping == {"ENT1": "Aarhus Airport", "ENT2": "Aarhus"}
    assert d.relex(ref, mapping) == "Aarhus Airport serves Aarhus and its runway is 2702.0 long."


def test_delex_pair_keeps_names_the_reference_writes_differently():
    d = Delexicalizer()
    triples, ref, mapping = d.delex_pair(["Alan Bean | occupation | Test pilot"],
                                         "Alan Bean was a test pilot.")
    # "Test pilot" is written "test pilot": it stays text on BOTH sides, keeps no placeholder
    assert triples == ["ENT1 | occupation | Test pilot"] and mapping == {"ENT1": "Alan Bean"}
    assert ref == "ENT1 was a test pilot."
    # A name hidden inside a longer one is not left as a dangling placeholder
    triples, ref, mapping = d.delex_pair(["Aarhus Airport | city served | Aarhus"],
                                         "Aarhus Airport is an airport.")
    assert triples == ["ENT1 | city served | Aarhus"] and mapping == {"ENT1": "Aarhus Airport"}


def test_test_time_delex_numbers_every_name_in_order_and_matches_training():
    d = Delexicalizer()
    triples = ["Lady Clara Fenwick | birth place | Northmere",
               "Lady Clara Fenwick | birth date | 1734-01-01",
               "Lady Clara Fenwick | spouse | George Fenwick"]
    delexed, mapping = d.delex_triples(triples)
    assert delexed == ["ENT1 | birth place | ENT2", "ENT1 | birth date | 1734-01-01",
                       "ENT1 | spouse | ENT3"]
    assert mapping == {"ENT1": "Lady Clara Fenwick", "ENT2": "Northmere", "ENT3": "George Fenwick"}
    # Same numbering as training when the reference names everything
    train_triples, _, _ = d.delex_pair(triples, "Lady Clara Fenwick, born in Northmere, married George Fenwick.")
    assert train_triples == delexed
    assert Delexicalizer(include_numbers=True).delex_triples(triples)[1]["ENT3"] == "1734-01-01"


def test_delex_records_one_record_per_reference():
    records = [{"id": "a", "triples": ["A Town | country | B Land"],
                "references": ["A Town is in B Land.", "B Land has A Town."]}]
    out = Delexicalizer().delex_records(records)
    assert [r["references"] for r in out] == [["ENT1 is in ENT2."], ["ENT2 has ENT1."]]
    assert [r["id"] for r in out] == ["a#0", "a#1"]
    assert len(Delexicalizer().delex_records(records, first_reference_only=True)) == 1


def test_relex_drops_unknown_placeholders_and_tidies_spaces():
    assert Delexicalizer.relex("ENT1 is in ENT7 .", {"ENT1": "Paris"}) == "Paris is in."


def test_candidate_checks_and_ranking():
    mapping = {"ENT1": "A", "ENT2": "B"}
    required = required_mentions(["ENT1 | x | ENT2"], mapping)
    good = candidate_problems("ENT1 is the x of ENT2.", required, mapping)
    missing = candidate_problems("ENT1 is the x.", required, mapping)
    loop = candidate_problems("ENT1 and ENT2 OOOOOOOO", required, mapping)
    assert good == {"missing": 0, "invalid": 0, "repeats": 0, "empty": 0}
    assert missing["missing"] == 1 and loop["repeats"] == 1
    assert candidate_problems("", required, mapping)["empty"] == 1
    # A clean candidate beats a more probable one that drops a name; empty always loses
    ranked = sorted([(missing, -0.1), (good, -0.9), (candidate_problems("", required, mapping), 0.0)],
                    key=lambda item: rank_key(*item))
    assert ranked[0][0] == good and ranked[-1][0]["empty"] == 1
    # Without delex, the names themselves are required
    assert required_mentions(["Alan Bean | birth place | Wheeler"]) == ["Alan Bean", "Wheeler"]


def test_fallback_sentence():
    assert fallback_sentence(["Alan_Bean | birth place | Wheeler,_Texas", "Alan_Bean | occupation | Test_pilot"]) \
        == "Alan Bean birth place Wheeler, Texas. Alan Bean occupation Test pilot."


def test_banned_tokens_for_no_repeat_ngram():
    from hw4lib.trainers.sft_trainer import SFTTrainer
    assert SFTTrainer._banned_tokens([5, 6, 7, 5, 6], 3) == [7]
    assert SFTTrainer._banned_tokens([5, 6], 3) == []
    assert SFTTrainer._banned_tokens([5, 6], 0) == []


class TableLM(nn.Module):
    """Next-token logits depend only on the last token: table[last] (16 x 16)."""
    max_len = 32
    use_rope = False

    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(16, 16))

    def score(self, ids):
        return self.table[ids[:, -1]]


def predictor(model, generation, delex=None):
    from hw4lib.trainers.sft_trainer import SFTTrainer
    p = object.__new__(SFTTrainer)
    p.model, p.tokenizer, p.device = model, TinyTokenizer(), "cpu"
    p.config = {"generation": {"max_new_tokens": 6, **generation}, **({"delex": delex} if delex else {})}
    return p


RECORDS = [{"id": "a", "triples": ["A | p | B"]}]


def test_min_new_tokens_and_fallback_prevent_empty_outputs():
    model = TableLM()
    with torch.no_grad():
        model.table[3, 1] = 20          # after the prompt [2, 3], EOS (id 1) is by far the best
        model.table[3, 7] = 5
        model.table[7, 1] = 20
    assert predictor(model, {}).generate(RECORDS) == [""]
    assert predictor(model, {"min_new_tokens": 1}).generate(RECORDS) == ["7"]
    assert predictor(model, {"fallback_on_empty": True}).generate(RECORDS) == ["A p B."]


def test_no_repeat_ngram_breaks_loops():
    model = TableLM()
    with torch.no_grad():
        model.table[3, 4] = 10
        model.table[4, 4] = 10          # greedy loops: 4 4 4 4 ...
        model.table[4, 5] = 5
        model.table[5, 4] = 5
    assert predictor(model, {}).generate(RECORDS) == ["4 4 4 4 4 4"]
    out = predictor(model, {"no_repeat_ngram_size": 2}).generate(RECORDS)[0].split()
    bigrams = list(zip(out, out[1:]))
    assert len(bigrams) == len(set(bigrams))


def test_delex_generation_pastes_names_back(monkeypatch):
    import hw4lib.trainers.sft_trainer as module
    seen = []
    model = TableLM()

    class NameTokenizer(TinyTokenizer):
        def decode(self, ids, **kwargs):
            return "ENT1 is ENT2 ENT3" if ids else ""

    real_format = module.format_webnlg_prompt
    monkeypatch.setattr(module, "format_webnlg_prompt", lambda t: seen.append(t) or real_format(t))
    p = predictor(model, {"beam_width": 2, "min_new_tokens": 1}, delex={"enabled": True})
    p.tokenizer = NameTokenizer()
    out = p.generate([{"id": "a", "triples": ["Lady_Clara | spouse | George_Fenwick"]}])
    assert seen[-1] == ["ENT1 | spouse | ENT2"]
    assert out == ["Lady Clara is George Fenwick"]   # unknown ENT3 is dropped
