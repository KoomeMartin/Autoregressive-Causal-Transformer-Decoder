"""Triple normalisation, entity swapping, and the seeded swap dataset/sampler."""
import random

import pytest
import torch
from torch.utils.data import DataLoader

from hw4lib.utils.augment import EntitySwapper, normalize_records, normalize_triples


class CharTokenizer:
    """One token per character, so token lengths follow text lengths."""
    eos_id = 0

    def encode(self, text):
        return [ord(c) % 250 + 1 for c in text]


RECORDS = [
    {"id": "a", "triples": ["Alan_Bean | birthPlace | Wheeler,_Texas", "Alan_Bean | occupation | Test_pilot"],
     "references": ["Alan Bean was born in Wheeler, Texas. Bean was a test pilot.",
                    "Test pilot Alan Bean comes from Wheeler, Texas."]},
    {"id": "b", "triples": ["Aarhus_Airport | cityServed | Aarhus"],
     "references": ["Aarhus Airport serves the city of Aarhus."]},
]


def test_normalize_triples_format_and_idempotence():
    out = normalize_triples(["Alan_Bean | birthPlace | Wheeler,_Texas",
                             "Book | ISBN_number | \"0-7653-0633-6\"",
                             "X | elevationAboveTheSeaLevel_(in_metres) | 12"])
    assert out == ["Alan Bean | birth place | Wheeler, Texas",
                   "Book | ISBN number | \"0-7653-0633-6\"",
                   "X | elevation above the sea level (in metres) | 12"]
    assert normalize_triples(out) == out
    records = normalize_records(RECORDS)
    assert records[0]["references"] == RECORDS[0]["references"]
    assert RECORDS[0]["triples"][0] == "Alan_Bean | birthPlace | Wheeler,_Texas"  # input untouched


def test_swap_is_consistent_between_triples_and_references():
    swapper = EntitySwapper(["Corvallis", "Raleigh", "Zwickau"], pseudo_word_prob=0.5)
    record = normalize_records(RECORDS)[0]
    triples, refs, mapping = swapper.swap(record["triples"], record["references"], random.Random(0))
    assert set(mapping) == {"Alan", "Bean", "Wheeler", "Texas"}
    # "Test" is written "test" in the first reference, so it must stay
    assert "Test" not in mapping and triples[1].endswith("| Test pilot")
    for old, new in mapping.items():
        assert old not in " ".join(triples + refs) and new in " ".join(triples)
    assert refs[0].endswith(f"{mapping['Bean']} was a test pilot.")
    assert triples[0].split(" | ")[1] == "birth place"           # relations never change


def test_swap_is_reproducible_and_from_records_filters_common_nouns():
    swapper = EntitySwapper.from_records(normalize_records(RECORDS) + [
        {"id": "c", "triples": ["Order of Merit | x | Y"], "references": ["It is an award of merit."]}])
    assert "Merit" not in swapper.name_words and "Bean" in swapper.name_words
    a = swapper.fictionalize(RECORDS, seed=7)
    assert a == swapper.fictionalize(RECORDS, seed=7)
    assert a != swapper.fictionalize(RECORDS, seed=8)
    assert a[1]["references"][0].endswith(" serves the city of " +
                                          a[1]["triples"][0].split(" | ")[2] + ".")


def test_swap_dataset_and_sampler_are_seeded_by_epoch_and_index():
    from hw4lib.data.entity_swap import EntitySwapSFTDataset, EpochKeySampler
    from hw4lib.data.sft_dataset import SFTDataset
    from hw4lib.data.window_sampler import EpochWindowSampler

    records = normalize_records(RECORDS)
    swapper = EntitySwapper(["Corvallis", "Raleigh"], pseudo_word_prob=0.5)
    plain = SFTDataset(records, CharTokenizer(), 400)
    data = EntitySwapSFTDataset(records, CharTokenizer(), 400, swapper=swapper, swap_prob=1.0, seed=3)
    assert len(data) == len(plain) == 3
    for i in range(len(plain)):   # int indexing is the unswapped pair
        assert torch.equal(data[i]["labels"], plain[i]["labels"])
    assert torch.equal(data[(2, 1)]["input_ids"], data[(2, 1)]["input_ids"])      # same key, same swap
    assert not torch.equal(data[(2, 1)]["input_ids"], data[(3, 1)]["input_ids"])  # new epoch, new names
    assert not torch.equal(data[(2, 1)]["input_ids"], plain[1]["input_ids"])

    off = EntitySwapSFTDataset(records, CharTokenizer(), 400, swapper=swapper, swap_prob=0.0)
    assert torch.equal(off[(5, 0)]["input_ids"], plain[0]["input_ids"])

    sampler = EpochKeySampler(EpochWindowSampler(data, seed=1))
    sampler.set_epoch(4)
    assert sampler.sampler.epoch == 4 and len(sampler) == 3
    keys = list(sampler)
    assert {k[0] for k in keys} == {4} and sorted(k[1] for k in keys) == [0, 1, 2]
    loader = DataLoader(data, batch_size=2, sampler=sampler, collate_fn=data.collate_fn)
    batches = [b["input_ids"] for b in loader]
    assert [b.shape[0] for b in batches] == [2, 1]
    assert all(torch.equal(x, y) for x, y in zip(batches, [b["input_ids"] for b in loader]))


def test_swapped_pair_over_context_falls_back_to_original():
    from hw4lib.data.entity_swap import EntitySwapSFTDataset
    records = normalize_records(RECORDS[1:])
    longest = max(len(CharTokenizer().encode(r)) for r in records[0]["references"])
    prompt = len(CharTokenizer().encode(
        "Write an English description of the following RDF triples.\nTriples:\n"
        + records[0]["triples"][0] + "\nDescription:"))
    swapper = EntitySwapper(["Averyveryverylongreplacementname"], pseudo_word_prob=0.0)
    data = EntitySwapSFTDataset(records, CharTokenizer(), prompt + longest, swapper=swapper, swap_prob=1.0)
    assert torch.equal(data[(0, 0)]["input_ids"], data[0]["input_ids"])


def test_generate_normalizes_prompts_when_configured(monkeypatch):
    import hw4lib.trainers.sft_trainer as module

    seen = []

    def capture(triples):
        seen.append(list(triples))
        raise StopIteration

    monkeypatch.setattr(module, "format_webnlg_prompt", capture)
    predictor = object.__new__(module.SFTTrainer)
    predictor.model = torch.nn.Linear(1, 1)
    predictor.model.max_len = 64
    predictor.tokenizer, predictor.device = CharTokenizer(), "cpu"
    for flag, expected in [(True, "Alan Bean | birth place | Wheeler, Texas"),
                           (False, "Alan_Bean | birthPlace | Wheeler,_Texas")]:
        predictor.config = {"data": {"normalize_triples": flag}, "generation": {"max_new_tokens": 4}}
        with pytest.raises(StopIteration):
            predictor.generate(RECORDS[:1])
        assert seen[-1][0] == expected
