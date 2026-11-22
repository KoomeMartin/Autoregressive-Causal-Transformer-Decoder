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
    # With numbers on, the date gets a placeholder and is pasted back in one fixed form
    assert Delexicalizer(include_numbers=True).delex_triples(triples)[1]["ENT3"] == "1 January 1734"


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
    assert good == {"missing": 0, "invalid": 0, "relation": 0, "repeats": 0, "empty": 0}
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
        == "The birth place of Alan Bean is Wheeler, Texas. The occupation of Alan Bean is Test pilot."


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
    assert predictor(model, {"fallback_on_empty": True}).generate(RECORDS) == ["The p of A is B."]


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


# ---- dates, numbers, unseen relations, missing facts ---------------------------------

def test_dates_match_common_reference_formats_and_paste_back_fixed_form():
    d = Delexicalizer(include_numbers=True)
    triples = ["Ada | birth date | 1945-04-27"]
    for ref in ["Ada was born on 27 April 1945.", "Ada was born on the 27th of April, 1945.",
                "Ada was born on April 27, 1945.", "Ada was born on 1945-04-27."]:
        t, out, mapping = d.delex_pair(triples, ref)
        assert t == ["ENT1 | birth date | ENT2"] and out == "Ada was born on ENT2.".replace("Ada", "ENT1"), (ref, out)
        assert mapping["ENT2"] == "27 April 1945"
    # Only the year in the text: the date is not replaced (stays text on both sides)
    t, out, mapping = d.delex_pair(triples, "Ada was born in 1945.")
    assert t == ["ENT1 | birth date | 1945-04-27"] and "ENT2" not in mapping


def test_numbers_match_with_or_without_commas_and_trailing_zero():
    d = Delexicalizer(include_numbers=True)
    assert d.delex_pair(["X | students | 27400"], "X has 27,400 students.")[1] == "ENT1 has ENT2 students."
    assert d.delex_pair(["X | runtime | 98.0"], "X runs for 98 minutes.")[1] == "ENT1 runs for ENT2 minutes."
    assert d.delex_pair(["X | runtime | 98.0"], "X runs for 98.0 minutes.")[1] == "ENT1 runs for ENT2 minutes."
    # "98" must not match inside a different number
    assert d.delex_pair(["X | runtime | 98"], "X runs for 98.5 minutes.")[1] == "ENT1 runs for 98.5 minutes."
    # Without include_numbers numbers stay text, exactly as before
    assert Delexicalizer().delex_triples(["X | runtime | 98.0"])[0] == ["ENT1 | runtime | 98.0"]


def test_relation_cues_and_ranking_prefer_putting_unseen_relations_into_words():
    from hw4lib.utils.delex import relation_cues
    known = {"birth place"}
    cues = relation_cues(["ENT1 | cinematography | ENT2", "ENT1 | birth place | ENT3"], known)
    assert cues == [("cinematography", ["cine"])]
    assert relation_cues(["ENT1 | birth place | ENT2"], known) == []
    assert relation_cues(["ENT1 | cinematography | ENT2"], None) == []
    required, mapping = ["ENT1", "ENT2"], {"ENT1": "A", "ENT2": "B"}
    wrong = candidate_problems("ENT1 was published by ENT2.", required, mapping, cues)
    right = candidate_problems("The cinematography of ENT1 was by ENT2.", required, mapping, cues)
    assert (wrong["relation"], right["relation"]) == (1, 0)
    assert min([(wrong, -0.1), (right, -0.5)], key=lambda item: rank_key(*item))[0] is right


def test_fill_missing_facts_adds_only_what_is_missing():
    from hw4lib.utils.delex import fill_missing_facts
    triples = ["ENT1 | birth place | ENT2", "ENT1 | spouse | ENT3"]
    assert fill_missing_facts("ENT1 was born in ENT2 and married ENT3.", triples, ["ENT1", "ENT2", "ENT3"]) \
        == "ENT1 was born in ENT2 and married ENT3."
    assert fill_missing_facts("ENT1 was born in ENT2", triples, ["ENT1", "ENT2", "ENT3"]) \
        == "ENT1 was born in ENT2. The spouse of ENT1 is ENT3."


def test_generate_reads_known_relations_and_fills_missing_facts(tmp_path):
    import json as _json
    from hw4lib.utils.delex import load_known_relations
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(_json.dumps({"id": "t", "triples": ["A | birthPlace | B"], "references": ["x"]}) + "\n")
    assert load_known_relations(train_file) == {"birth place"}

    class OneSentence(TinyTokenizer):
        def decode(self, ids, **kwargs):
            return "ENT1 was born in ENT2." if ids else ""

    p = predictor(TableLM(), {"beam_width": 2, "min_new_tokens": 1, "rerank": True,
                              "relation_check": True, "fill_missing_facts": True}, delex={"enabled": True})
    p.config["data"] = {"prepared_dir": str(tmp_path), "normalize_triples": True}
    p.tokenizer = OneSentence()
    out = p.generate([{"id": "a", "triples": ["Lady_Clara | birthPlace | Northmere",
                                              "Lady_Clara | spouse | George_Fenwick"]}])
    assert out == ["Lady Clara was born in Northmere. The spouse of Lady Clara is George Fenwick."]
    assert p._known_relations_cache == {"birth place"}


def test_no_placeholder_inside_a_name_that_stays_text():
    d = Delexicalizer()
    # "Aarhus Airport" is written "Aarhus airport": it stays text, and its "Aarhus" must not
    # turn into the city's placeholder ("ENT2 airport")
    t, out, mapping = d.delex_pair(["Aarhus Airport | city served | Aarhus"],
                                   "Aarhus airport serves the city of Aarhus.")
    assert t == ["Aarhus Airport | city served | ENT2"] and mapping == {"ENT2": "Aarhus"}
    assert out == "Aarhus airport serves the city of ENT2."


def test_fact_sentence_wording():
    from hw4lib.utils.delex import fact_sentence
    assert fact_sentence("X", "spouse", "Y") == "The spouse of X is Y."
    assert fact_sentence("X", "preceded by", "Y") == "X is preceded by Y."
    assert fact_sentence("X", "is part of", "Y") == "X is part of Y."

def test_unseen_relations_split_and_template():
    from hw4lib.utils.delex import split_unseen_relations, template_sentences
    learned, unseen = split_unseen_relations(
        ["ENT1 | birth place | ENT2", "ENT1 | producer | ENT3", "ENT1 | runtime | ENT4"], {"birth place"})
    assert learned == ["ENT1 | birth place | ENT2"]
    assert template_sentences(unseen) == "The producer of ENT1 is ENT3. The runtime of ENT1 is ENT4."
    # The reranker now only requires placeholders that are in the model's own triples
    assert required_mentions(learned, {"ENT1": "a", "ENT2": "b", "ENT3": "c", "ENT4": "d"}) == ["ENT1", "ENT2"]
    # 4-letter stems: "written" counts as putting "writer" into words
    from hw4lib.utils.delex import relation_cues
    cues = relation_cues(["ENT1 | writer | ENT2"], {"birth place"})
    assert candidate_problems("ENT1 was written by ENT2.", ["ENT1", "ENT2"], {}, cues)["relation"] == 0


def test_generate_templates_unseen_relations(tmp_path):
    import json as _json
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(_json.dumps({"id": "t", "triples": ["A | birthPlace | B"], "references": ["x"]}))
    seen_prompts = []

    class Sentence(TinyTokenizer):
        def decode(self, ids, **kwargs):
            return "ENT1 was born in ENT2" if ids else ""

    import hw4lib.trainers.sft_trainer as module
    real_format = module.format_webnlg_prompt
    module.format_webnlg_prompt = lambda t: seen_prompts.append(list(t)) or real_format(t)
    try:
        p = predictor(TableLM(), {"beam_width": 2, "min_new_tokens": 1, "unseen_relations": "template"},
                      delex={"enabled": True, "include_numbers": True})
        p.config["data"] = {"prepared_dir": str(tmp_path), "normalize_triples": True}
        p.tokenizer = Sentence()
        mixed, unseen_only = p.generate([
            {"id": "a", "triples": ["Mara_Stein | birthPlace | Birkenfeld", "Mara_Stein | producer | Tom_Simon"]},
            {"id": "b", "triples": ["Harbor_Signals | runtime | 98.0"]}])
    finally:
        module.format_webnlg_prompt = real_format
    # The model only saw the learned relation; the unseen one became a plain sentence
    assert seen_prompts == [["ENT1 | birth place | ENT2"]]
    assert mixed == "Mara Stein was born in Birkenfeld. The producer of Mara Stein is Tom Simon."
    assert unseen_only == "The runtime of Harbor Signals is 98.0."    # no model call at all
