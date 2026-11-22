"""Response-only supervised fine-tuning for the P1 decoder."""
import json
import math
import yaml
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from .base_trainer import BaseTrainer
from ..decoding.sequence_generator import SequenceGenerator
from ..utils.webnlg import format_webnlg_prompt, score_webnlg
from ..utils.augment import normalize_triples
from ..utils.delex import (Delexicalizer, candidate_problems, fallback_sentence, fill_missing_facts,
                           load_known_relations, rank_key, relation_cues, required_mentions,
                           split_unseen_relations, template_sentences)


class SFTTrainer(BaseTrainer):
    """Train a decoder on prompt/response pairs.

    Complete the marked training, validation, and generation methods.
    Reuse your P1 model and decoding implementation.
    """
    def __init__(self, model, tokenizer, config, run_name, config_file, device=None):
        super().__init__(model, tokenizer, config, run_name, config_file, device)
        self.best_metric = -float("inf")  # Higher Kaggle score is better.
        self.amp_enabled = bool(config["training"].get("amp", True)) and torch.device(self.device).type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        # Summed over supervised response tokens; prompt/padding labels are -100
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    def _init_experiment(self, run_name, config_file):
        """Provided: use a new output directory, or explicitly resume an existing run."""
        from time import time_ns
        root = (
            Path(self.config.get("output_dir", "expts"))
            .expanduser()
            .resolve()
            / run_name
        )
        resume = self.config["training"].get("resume", False)
        if resume:
            last_checkpoint = root / "checkpoints" / "last.pth"
            if not last_checkpoint.is_file():
                raise FileNotFoundError(
                    f"Cannot resume: {last_checkpoint} was not found. "
                    "If training stopped before the first checkpoint, set this run's resume flag to false and rerun."
                )
        else:
            if root.exists():
                # Preserve any experiment containing saved model weights.
                has_checkpoint = any(
                    path.is_file()
                    and path.suffix.lower() in {".pth", ".pt", ".ckpt"}
                    for path in root.rglob("*")
                )
                if has_checkpoint:
                    raise FileExistsError(
                        f"Experiment {run_name!r} already contains saved model weights. "
                        "Set resume to true to continue from last.pth, or choose a new run name."
                    )
                # Finish the notebook's previous W&B session before
                # moving its files.
                if self.use_wandb:
                    import wandb
                    if wandb.run is not None:
                        wandb.finish()
                archived_root = root.with_name(
                    f"{root.name}-before-first-checkpoint-{time_ns()}"
                )
                root.rename(archived_root)
                print(
                    "Note: The previous attempt has no saved checkpoint. "
                    f"Its files were preserved at {archived_root}. "
                    "Starting this experiment again from the P1 checkpoint."
                )
            root.mkdir(parents=True, exist_ok=False)
            (root / "config.yaml").write_text(yaml.safe_dump(self.config))
            (root / "model.txt").write_text(str(self.model) + "\n")
        checkpoint, attn, text = (root / part for part in ("checkpoints", "attn", "text"))
        for directory in (checkpoint, attn, text):
            directory.mkdir(exist_ok=True)
        if self.use_wandb:
            import wandb
            if wandb.run is not None:
                wandb.finish()
            self.wandb_run = wandb.init(
                project=self.config["training"].get("wandb_project", "hw4p2"),
                entity=self.config["training"].get("wandb_entity") or None,
                name=run_name, config=self.config,
                id=self.config["training"].get("wandb_run_id") or None,
                resume="must" if resume else None, dir=str(root))
        return root, checkpoint, attn, text, checkpoint / "best.pth", checkpoint / "last.pth"


    def save_checkpoint(self, filename):
        """Save locally, then optionally upload to W&B as a versioned model artifact.

        training.wandb_checkpoints:
          "best" - on each improvement, upload best weights (model + W&B provenance,
                   no optimizer state; loadable with load_base_weights)
          "all"  - also upload the full last.pth every epoch, for resuming elsewhere
          "none" - local files only (default)
        """
        super().save_checkpoint(filename)
        mode = self._wandb_checkpoint_mode()
        if mode == "none" or not self.use_wandb or self.wandb_run is None:
            return
        path = self.checkpoint_dir / filename
        kind = path.stem  # "best" or "last"
        if kind == "best":
            weights_path = self._weights_only(path, self.checkpoint_dir / "best_weights.pth")
            self._upload_artifact(weights_path, "best", "best.pth")
        elif kind == "last" and mode == "all":
            self._upload_artifact(path, "last", "last.pth")

    @staticmethod
    def _weights_only(source, destination):
        """Weights-only copy of a checkpoint (about a third of the size): model weights,
        epoch/step, config and W&B provenance; loadable with load_base_weights."""
        payload = torch.load(source, map_location="cpu", weights_only=False)
        torch.save({key: payload[key] for key in (
            "format_version", "epoch", "global_optimizer_step", "model_state_dict",
            "best_metric", "config", "submission_tracking") if key in payload}, destination)
        return Path(destination)

    def promote_last_to_best(self):
        """Use the LAST epoch as best.pth (for runs that train on train + dev).

        With dev in the training data there is no held-out set to pick an epoch, so the
        epoch count is fixed in advance and the final weights are used. They replace
        best.pth (weights only), so evaluation, inference and the submission tracking all
        read them as usual, and they are uploaded to W&B as the artifact <run>-final.
        """
        last = self.checkpoint_dir / "last.pth"
        if not last.is_file():
            raise FileNotFoundError(f"{last} not found: train the run first")
        best = self._weights_only(last, self.checkpoint_dir / "best.pth")
        if self._wandb_checkpoint_mode() != "none" and self.use_wandb and self.wandb_run is not None:
            self._upload_artifact(best, "final", "best.pth")
        print(f"best.pth now holds the final epoch ({self.current_epoch})")
        return best

    def _wandb_checkpoint_mode(self):
        value = self.config["training"].get("wandb_checkpoints", "none")
        if value is True:
            value = "best"
        if value in (False, None):
            value = "none"
        if value not in ("none", "best", "all"):
            raise ValueError('training.wandb_checkpoints must be "none", "best" or "all"')
        return value

    def _upload_artifact(self, path, kind, stored_name):
        """Log one checkpoint file as artifact <run>-<kind>; a failed upload never stops training."""
        import wandb
        try:
            artifact = wandb.Artifact(
                f"{self.expt_root.name}-{kind}", type="model",
                metadata={"epoch": self.current_epoch, "best_metric": self.best_metric,
                          "global_optimizer_step": self.global_optimizer_step},
            )
            # Staged copy, so overwriting the local file later cannot corrupt the upload
            artifact.add_file(str(path), name=stored_name)
            self.wandb_run.log_artifact(artifact, aliases=["latest", f"epoch-{self.current_epoch}"])
        except Exception as error:  # network or quota problems
            print(f"Warning: W&B upload of {stored_name} failed ({error}). The local file is saved.")

    @staticmethod
    def _metrics(loss_sum, token_count):
        """Provided: perplexity here is response-token PPL, not character PPL."""
        if token_count <= 0:
            raise ValueError("No supervised response tokens")
        ce = loss_sum / token_count
        if not math.isfinite(ce):
            raise FloatingPointError("Non-finite response loss")
        return {"response_ce": ce, "response_ppl": math.exp(ce), "response_tokens": token_count}

    def _batch(self, batch):
        """Provided: move tensors and reject a batch without supervised targets."""
        inputs, labels = batch["input_ids"].to(self.device), batch["labels"].to(self.device)
        if inputs.ndim != 2 or inputs.shape != labels.shape:
            raise ValueError("input_ids and labels must have matching (B, T) shapes")
        count = int((labels != -100).sum())
        if count == 0:
            raise ValueError("Batch has no supervised response tokens")
        return inputs, labels, count

    def _train_epoch(self, dataloader):
        """Accumulate summed losses; normalize gradients by the cycle's token count.

        Handle a partial final accumulation cycle. Unscale before clipping.
        Advance the scheduler only when the optimizer step ran.
        """
        # Provided: keep this call when implementing the training loop.
        self._bind_model_to_active_wandb()
        if self.optimizer is None:
            raise ValueError("Optimizer is not initialized")
        num_batches = len(dataloader)
        if num_batches == 0:
            raise ValueError("Training dataloader must contain at least one batch")
        training_config = self.config["training"]
        accumulation = training_config.get("gradient_accumulation_steps", 1)
        if isinstance(accumulation, bool) or not isinstance(accumulation, int) or accumulation <= 0:
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        clip = float(training_config.get("gradient_clip", 1.0))
        if not math.isfinite(clip) or clip <= 0:
            raise ValueError("gradient_clip must be a positive finite number")

        self.model.train()
        self.optimizer.zero_grad()
        device_type = torch.device(self.device).type
        total_loss, total_tokens, cycle_tokens = 0.0, 0, 0
        bar = tqdm(total=num_batches, dynamic_ncols=True, leave=False, desc="[SFT train]")

        for index, batch in enumerate(dataloader):
            inputs, labels, count = self._batch(batch)
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=self.amp_enabled):
                logits, _ = self.model(inputs)
                # Summed loss over supervised response tokens only
                loss = self.criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")

            # Backpropagate the summed batch loss; normalized once per cycle below
            self.scaler.scale(loss).backward()
            total_loss += loss.item()
            total_tokens += count
            cycle_tokens += count

            # Step at every accumulation boundary and after the final (possibly
            # partial) cycle
            if (index + 1) % accumulation == 0 or index + 1 == num_batches:
                # Unscale first so normalization and clipping see true gradients
                self.scaler.unscale_(self.optimizer)
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(cycle_tokens)  # mean per supervised token
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.grad is not None], clip
                )
                old_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                # An AMP overflow lowers the scale and skips the step
                optimizer_step_ran = self.scaler.get_scale() >= old_scale
                if optimizer_step_ran:
                    self.global_optimizer_step += 1
                    if self.scheduler is not None and not isinstance(
                        self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                    ):
                        self.scheduler.step()
                self.optimizer.zero_grad()
                cycle_tokens = 0

            bar.set_postfix(response_ce=f"{total_loss / total_tokens:.4f}")
            bar.update()
        bar.close()
        return self._metrics(total_loss, total_tokens), {}

    @torch.inference_mode()
    def _validate_epoch(self, dataloader):
        """Compute response CE from total NLL / total supervised tokens."""
        self.model.eval()
        total_loss, total_tokens = 0.0, 0
        for batch in dataloader:
            inputs, labels, count = self._batch(batch)
            logits, _ = self.model(inputs)
            # Teacher-forced loss over response and EOS targets only
            loss = self.criterion(
                logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1)
            )
            total_loss += loss.item()
            total_tokens += count
        return self._metrics(total_loss, total_tokens)

    @torch.inference_mode()
    def generate(self, records):
        """Generate from the triples alone, using your P1 greedy decoder.

        Do not append references to prompts. Decode one unpadded prompt at a time.
        Limit total context and stop at generated EOS, excluding prompt text.
        """
        # Uses only model, tokenizer, config and device, so it also works on the
        # notebook's inference-only predictor (built without __init__)
        self.model.eval()
        generation = self.config.get("generation") or {}
        budget = generation.get("max_new_tokens", 128)
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError("generation.max_new_tokens must be a positive integer")
        # beam_width 1 (the default) is the original greedy decoder
        beam_width = generation.get("beam_width", 1)
        if isinstance(beam_width, bool) or not isinstance(beam_width, int) or beam_width < 1:
            raise ValueError("generation.beam_width must be a positive integer")
        length_penalty = float(generation.get("length_penalty", 1.0))
        # Decoding safeguards (all off by default, so the plain greedy decoder is unchanged):
        #   min_new_tokens       EOS is blocked for the first k tokens -> no empty outputs
        #   no_repeat_ngram_size a token that would repeat an n-gram is blocked -> no loops
        #   rerank               pick among beam candidates by missing/invented names,
        #                        repetition, then model score (see utils/delex.py)
        #   fallback_on_empty    plain sentence from the triples if the output is still empty
        min_new_tokens = int(generation.get("min_new_tokens", 0))
        no_repeat = int(generation.get("no_repeat_ngram_size", 0))
        rerank = bool(generation.get("rerank", False))
        fallback = bool(generation.get("fallback_on_empty", False))
        #   relation_check       rerank also penalises unseen relations not put into words
        #   fill_missing_facts   append "The <relation> of X is Y." for values still missing
        relation_check = bool(generation.get("relation_check", False))
        fill_missing = bool(generation.get("fill_missing_facts", False))
        #   unseen_relations     "model": the model writes every triple (default);
        #                        "template": triples whose relation never occurred in training
        #                        become plain sentences ("The producer of X is Y.") and the
        #                        model writes only the rest (see utils/delex.py)
        unseen_mode = generation.get("unseen_relations", "model")
        if unseen_mode not in ("model", "template"):
            raise ValueError('generation.unseen_relations must be "model" or "template"')
        delexer = (Delexicalizer(include_numbers=bool(self.config["delex"].get("include_numbers", False)))
                   if (self.config.get("delex") or {}).get("enabled") else None)
        searched = (beam_width > 1 or min_new_tokens > 0 or no_repeat > 0 or rerank
                    or delexer is not None or unseen_mode == "template")
        max_len = self.model.max_len
        cache_score_fn = self.model.score_cached if getattr(self.model, "use_rope", False) else None
        # Same triple normalisation as training (data.normalize_triples); idempotent, so
        # records the notebook already normalised are unchanged, and raw test.csv rows
        # get the format the model was trained on.
        normalize = bool((self.config.get("data") or {}).get("normalize_triples", False))
        needs_known = (rerank and relation_check) or unseen_mode == "template"
        known_relations = self._known_relations(normalize) if needs_known else None

        predictions = []
        for record in tqdm(records, dynamic_ncols=True, leave=False, desc="[SFT generate]"):
            # Prompt from the triples only; never append references
            triples = normalize_triples(record["triples"]) if normalize else record["triples"]
            # Delex: names -> ENT1, ENT2, ...; mapping pastes them back after decoding
            prompt_triples, mapping = delexer.delex_triples(triples) if delexer else (triples, None)
            templated = []
            if unseen_mode == "template" and known_relations:
                prompt_triples, templated = split_unseen_relations(prompt_triples, known_relations)
                if not prompt_triples:  # every relation is unseen: plain sentences only
                    text = template_sentences(templated)
                    predictions.append(Delexicalizer.relex(text, mapping) if mapping is not None else text)
                    continue
            prompt_ids = self.tokenizer.encode(format_webnlg_prompt(prompt_triples))
            if not prompt_ids or len(prompt_ids) >= max_len:
                raise ValueError(f"Prompt for {record.get('id')!r} does not fit the context window")
            prompt = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            new_tokens = min(max_len, len(prompt_ids) + budget) - len(prompt_ids)

            if searched:
                candidates = self._beam_candidates(prompt, beam_width, new_tokens, length_penalty,
                                                   min_new_tokens=min_new_tokens, no_repeat_ngram=no_repeat)
                texts = [(score, self.tokenizer.decode(tokens, skip_special_tokens=True).strip())
                         for score, tokens in candidates]
                required = required_mentions(prompt_triples, mapping)
                if rerank:
                    cues = relation_cues(prompt_triples, known_relations)
                    score, text = min(texts, key=lambda item: rank_key(
                        candidate_problems(item[1], required, mapping, cues), item[0]))
                else:
                    score, text = max(texts, key=lambda item: item[0])
                if fill_missing and mapping is not None:
                    text = fill_missing_facts(text, prompt_triples, required)
                if templated:
                    text = text.rstrip()
                    if text and text[-1] not in ".!?":
                        text += "."
                    text = f"{text} {template_sentences(templated)}".strip()
                if mapping is not None:
                    text = Delexicalizer.relex(text, mapping)
                if fallback and not text:
                    text = fallback_sentence(triples)
                predictions.append(text)
                continue

            decoder = SequenceGenerator(
                score_fn=self.model.score,
                tokenizer=self.tokenizer,
                max_length=min(max_len, len(prompt_ids) + budget),
                device=self.device,
                cache_score_fn=cache_score_fn,
            )
            sequences, _ = decoder.generate_greedy(prompt)
            # Cut at the first generated EOS, then keep only the new tokens
            sequence = decoder.post_process_sequence(
                sequences[0], self.tokenizer, start_index=len(prompt_ids)
            )
            generated = sequence[len(prompt_ids):].tolist()
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            if fallback and not text:
                text = fallback_sentence(triples)
            predictions.append(text)
        return predictions

    def _known_relations(self, normalize):
        """Relation labels seen in training, read once from data.prepared_dir/train.jsonl."""
        cached = getattr(self, "_known_relations_cache", None)
        if cached is None:
            path = Path((self.config.get("data") or {}).get("prepared_dir", "")) / "train.jsonl"
            if path.is_file():
                cached = load_known_relations(path, normalize)
            else:
                print(f"relation_check: {path} not found, so unseen relations are not checked")
                cached = set()
            self._known_relations_cache = cached
        return cached

    @torch.inference_mode()
    def _beam_search(self, prompt, beam_width, budget, length_penalty=1.0):
        """Beam search for one prompt; returns the new token ids of the best hypothesis."""
        candidates = self._beam_candidates(prompt, beam_width, budget, length_penalty)
        return max(candidates, key=lambda item: item[0])[1]

    @staticmethod
    def _banned_tokens(tokens, n):
        """Tokens that would complete an n-gram already in `tokens` (no-repeat-ngram).

        tokens = [5, 6, 7, 5, 6], n = 3 -> the last two tokens (5, 6) were followed
        by 7 before, so 7 is banned: writing it would repeat the trigram (5, 6, 7).
        """
        if n <= 0 or len(tokens) < n - 1:
            return []
        if n == 1:
            return list(set(tokens))
        prefix = tuple(tokens[len(tokens) - n + 1:])
        return [tokens[i + n - 1] for i in range(len(tokens) - n + 1)
                if tuple(tokens[i:i + n - 1]) == prefix]

    @torch.inference_mode()
    def _beam_candidates(self, prompt, beam_width, budget, length_penalty=1.0,
                         min_new_tokens=0, no_repeat_ngram=0):
        """Beam search for one prompt; returns [(normalised score, new token ids), ...].

        Finished hypotheses (ended by EOS) leave the beam and go to a pool, ranked by
        log-probability / generated_length ** length_penalty, so short outputs are not
        favoured just for having fewer negative terms. With a RoPE model the KV cache
        is reused and reordered each step, so a step costs one token per beam.
        beam_width 1 is greedy decoding (with the same safeguards).

        Safeguards: EOS is blocked until min_new_tokens tokens exist (empty or one-word
        outputs cannot win), and any token that would repeat an n-gram of size
        no_repeat_ngram is blocked (no "OOOOOO" or "that Live at the same time" loops).
        """
        eos_id = self.tokenizer.eos_id
        use_cache = getattr(self.model, "use_rope", False)

        def constrain(log_probs, histories):
            """Apply the safeguards to (alive, vocab) log-probs in place."""
            if len(histories[0]) < min_new_tokens:
                log_probs[:, eos_id] = float("-inf")
            if no_repeat_ngram > 0:
                for row, history in enumerate(histories):
                    banned = self._banned_tokens(history, no_repeat_ngram)
                    if banned:
                        log_probs[row, banned] = float("-inf")
            return log_probs

        def normalised(score, length):
            return score / (max(length, 1) ** length_penalty)

        def reorder(cache, index):
            if torch.is_tensor(cache):
                return cache.index_select(0, index)
            return type(cache)(reorder(item, index) for item in cache)

        # Prefill once with the prompt
        if use_cache:
            logits, cache = self.model.score_cached(prompt)
        else:
            logits, cache = self.model.score(prompt), None
        log_probs = torch.log_softmax(logits.float(), dim=-1)[0]  # (vocab,)

        finished = []  # (normalised score, token list)
        alive_tokens = torch.empty(1, 0, dtype=torch.long, device=prompt.device)
        alive_scores = torch.zeros(1, device=prompt.device)
        candidate_log_probs = constrain(log_probs.unsqueeze(0), [[]])  # (alive, vocab)

        for step in range(budget):
            vocab = candidate_log_probs.size(-1)
            totals = (alive_scores.unsqueeze(-1) + candidate_log_probs).view(-1)
            # 2W candidates guarantee W survivors that did not end with EOS
            top_scores, top_index = totals.topk(min(2 * beam_width, totals.numel()))
            parents, tokens, scores = [], [], []
            for score, index in zip(top_scores.tolist(), top_index.tolist()):
                if score == float("-inf"):  # only blocked tokens are left
                    break
                parent, token = divmod(index, vocab)
                if token == eos_id:
                    hypothesis = alive_tokens[parent].tolist()
                    finished.append((normalised(score, len(hypothesis) + 1), hypothesis))
                else:
                    parents.append(parent)
                    tokens.append(token)
                    scores.append(score)
                if len(parents) == beam_width:
                    break
            if not parents:  # only possible with a vocabulary smaller than the beam
                break

            parent_index = torch.tensor(parents, device=prompt.device)
            next_tokens = torch.tensor(tokens, device=prompt.device)
            alive_tokens = torch.cat([alive_tokens[parent_index], next_tokens.unsqueeze(1)], dim=1)
            alive_scores = torch.tensor(scores, device=prompt.device)

            # Stop once no alive beam can still beat the worst kept hypothesis
            if len(finished) >= beam_width:
                finished = sorted(finished, key=lambda item: item[0], reverse=True)[:beam_width]
                best_alive = normalised(alive_scores.max().item(), alive_tokens.size(1))
                if best_alive < finished[-1][0]:
                    break
            if step == budget - 1:
                break

            if use_cache:
                cache = reorder(cache, parent_index)
                logits, cache = self.model.score_cached(next_tokens.unsqueeze(1), cache)
            else:
                prefix = torch.cat([prompt.expand(alive_tokens.size(0), -1), alive_tokens], dim=1)
                logits = self.model.score(prefix)
            candidate_log_probs = constrain(torch.log_softmax(logits.float(), dim=-1),
                                            alive_tokens.tolist())

        # Beams still alive (out of budget, or stopped early) compete without an EOS
        finished += [(normalised(score, alive_tokens.size(1)), tokens)
                     for score, tokens in zip(alive_scores.tolist(), alive_tokens.tolist())]
        return sorted(finished, key=lambda item: item[0], reverse=True)

    def evaluate(self, dataloader, records=None):
        """Provided: combine teacher-forced response loss with generated-text metrics."""
        metrics = self._validate_epoch(dataloader)
        if records is not None:
            predictions = self.generate(records)
            scores = score_webnlg(predictions, [row["references"] for row in records])
            metrics.update(bleu=scores["bleu"], rouge_l=scores["rouge_l"],
                           kaggle_score=scores["kaggle_score"], examples=len(records))
        return metrics

    def train(self, train_dataloader, val_dataloader, dev_records):
        """Run epochs and select the best generated dev Kaggle-score checkpoint.

        Save last.pth for resuming the next epoch and best.pth for prediction.
        Log token loss and generation scores as different quantities.
        """
        if not dev_records:
            raise ValueError("dev_records must contain at least one input")
        epochs = self.config["training"]["epochs"]
        for epoch in range(self.current_epoch, epochs):
            sampler = getattr(train_dataloader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            train_metrics, _ = self._train_epoch(train_dataloader)
            dev_metrics = self.evaluate(val_dataloader, dev_records)

            # Select on the generated dev score, mean(BLEU, ROUGE-L), not on CE
            improved = dev_metrics["kaggle_score"] > self.best_metric
            if improved:
                self.best_metric = dev_metrics["kaggle_score"]

            self._log_metrics({"train": train_metrics, "dev": dev_metrics}, epoch + 1)
            self.current_epoch = epoch + 1
            if improved:
                self.save_checkpoint("best.pth")
            self.save_checkpoint("last.pth")
            # Written every epoch so the record survives an interrupted run
            (self.expt_root / "history.json").write_text(
                json.dumps(self.training_history, indent=2) + "\n"
            )
