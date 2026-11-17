"""SFT training data with per-epoch, seeded entity-name swapping (see hw4lib/utils/augment.py)."""
import random

from torch.utils.data import Sampler

from .sft_dataset import SFTDataset
from ..utils.webnlg import format_webnlg_prompt


class EntitySwapSFTDataset(SFTDataset):
    """SFTDataset whose training pairs get new entity names with probability swap_prob.

    Indexing with an int returns the original pair (as SFTDataset does). Indexing with
    (epoch, index), which EpochKeySampler yields, draws the swap from
    random.Random(f"{seed}:{epoch}:{index}"), so every epoch sees different names, and a
    rerun or a resumed run sees exactly the same ones, whatever the number of workers.
    """

    def __init__(self, records, tokenizer, max_length, *, swapper, swap_prob=0.5, seed=11785):
        if not 0.0 <= swap_prob <= 1.0:
            raise ValueError("swap_prob must be in [0, 1]")
        # Builds and validates the unswapped examples (also the fallback for every pair)
        super().__init__(records, tokenizer, max_length, expand_references=True)
        self.pairs = [(record["triples"], reference)
                      for record in records for reference in record["references"]]
        if len(self.pairs) != len(self.examples):
            raise RuntimeError("Pair bookkeeping does not match SFTDataset examples")
        self.swapper = swapper
        self.swap_prob = swap_prob
        self.seed = seed

    def swapped_text(self, index, epoch):
        """(triples, reference, mapping) for one pair in one epoch; mapping {} = unchanged."""
        rng = random.Random(f"{self.seed}:{epoch}:{index}")
        triples, reference = self.pairs[index]
        if rng.random() >= self.swap_prob:
            return list(triples), reference, {}
        new_triples, (new_reference,), mapping = self.swapper.swap(triples, [reference], rng)
        return new_triples, new_reference, mapping

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return super().__getitem__(key)
        epoch, index = key
        triples, reference, mapping = self.swapped_text(index, epoch)
        if not mapping:
            return super().__getitem__(index)
        prompt = self.tokenizer.encode(format_webnlg_prompt(triples))
        answer = self.tokenizer.encode(reference)
        if not answer or len(prompt) + len(answer) > self.max_length:
            return super().__getitem__(index)   # never truncate; fall back to the original
        return self._make_example(prompt, answer)


class EpochKeySampler(Sampler):
    """Wrap a sampler so it yields (epoch, index); set_epoch is forwarded to the wrapped one.

    SFTTrainer.train calls set_epoch(epoch) on the loader's sampler before every epoch
    (including after a resume), which is what ties the swaps to the epoch number.
    """

    def __init__(self, sampler):
        self.sampler = sampler
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        epoch = self.epoch
        return ((epoch, index) for index in self.sampler)
