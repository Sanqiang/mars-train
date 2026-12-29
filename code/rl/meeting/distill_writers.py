"""Who writes the summaries in distillation, when it is not the student alone.

  Together        several models write one text: their tables are mixed before every token (skd, minillm, tropd), or added up with weights (a teacher
                  that is made of several models)
  OldSummaries    summaries of earlier steps, of this run (distillm) or of a finished one (lightning)"""
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch


class Together:
    """Several models with the same words that write one text, in the place of a language model in train_rl's samplers.
    mix(table of the first, table of the second, ..., place) -> the table from which the next token is drawn, all [texts, V]; place: how many tokens of its
    answer every text has. longest: how many tokens an answer can get, the end included."""

    def __init__(self, models, mix, longest):
        self.models, self.mix, self.longest = models, mix, longest
        self.config, self.generation_config, self.training = models[0].config, models[0].generation_config, False

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def __call__(self, input_ids, cache=None, **more):
        """As train_rl.fast_sample calls a model: once with the prompt, then token by token. The first model uses the cache it is given."""
        if input_ids.size(1) > 1:
            from transformers import StaticCache
            self.start = input_ids.size(1)
            self.caches = [cache, *(StaticCache(config=m.config, max_cache_len=self.start + self.longest) for m in self.models[1:])]
        tables = [m(input_ids=input_ids, cache=c, **more).logits[:, -1].float().log_softmax(-1) for m, c in zip(self.models, self.caches)]
        # The cache counts in a tensor. A number of Python's would be written into the graph that is replayed for every later token.
        place = torch.zeros_like(input_ids[:, 0]) + self.caches[0].get_seq_length() - self.start
        return SimpleNamespace(logits=self.mix(*tables, place)[:, None])

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, num_return_sequences=1, max_new_tokens=None, eos_token_id=(), do_sample=False, pad_token_id=0, **_):
        """What the samplers call for prompts of different lengths. Without a graphics card every text is read again for each token."""
        if input_ids.is_cuda:
            import train_rl as base
            rows = input_ids.repeat_interleave(num_return_sequences, 0)
            mask = attention_mask if attention_mask is None else attention_mask.repeat_interleave(num_return_sequences, 0)
            return base.fast_sample(self, rows, len(rows), max_new_tokens, eos_token_id, test=not do_sample, prompt_mask=mask)
        out = []
        for i, row in enumerate(input_ids):
            ids = (row if attention_mask is None else row[attention_mask[i].bool()]).expand(num_return_sequences, -1)
            new, done = [], torch.zeros(num_return_sequences, dtype=torch.bool)
            for n in range(max_new_tokens):
                tables = [m.lm_head(m.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]).float().log_softmax(-1) for m in self.models]
                chance = self.mix(*tables, torch.full((len(ids),), n)).softmax(-1)
                token = torch.multinomial(chance, 1)[:, 0] if do_sample else chance.argmax(-1)
                token = torch.where(done, pad_token_id, token)
                new.append(token)
                ids, done = torch.cat((ids, token[:, None]), 1), done | torch.isin(token, torch.tensor(eos_token_id))
                if done.all():
                    break
            out.append(torch.nn.functional.pad(torch.stack(new, 1), (0, max_new_tokens - len(new)), value=pad_token_id))
        return torch.cat((input_ids.repeat_interleave(num_return_sequences, 0), torch.cat(out)), 1)


def added_up(weights):
    """The mix of a teacher that is made of several models: the weighted sum of their logarithms. 1.25 of a trained model and -0.25 of the one it was made from
    go beyond the first (G-OPD); 1 of a large model, 1 of a trained small one and -1 of that one's base add to the large one what the training has
    taught the small one."""
    return lambda *tables: sum(w * x for w, x in zip(weights, tables)).log_softmax(-1)


class OldSummaries:
    """The summaries in a rollout file, by the step for which they were written. The file may still be growing."""

    def __init__(self, path):
        self.path, self.places, self.seen = Path(path), defaultdict(dict), 0

    def update(self):
        """Reads the lines that have been added since the last time. A line that is not complete yet is left for the next time."""
        if self.path.is_file():
            with open(self.path, 'rb') as f:
                f.seek(self.seen)
                for line in f:
                    if not line.endswith(b'\n'):
                        break
                    place, self.seen = self.seen, self.seen + len(line)
                    try:
                        record = json.loads(line)
                    except ValueError:  # the machine stopped while this line was written, and the next start closed it: see close()
                        continue
                    self.places[record['global_step']][record['data_idx']] = place  # a step that was made twice counts as it was made last
        return self

    def steps(self, below=None):
        return sorted(step for step in self.places if step and (below is None or step < below))

    def of(self, step):
        """[(transcript, its place in the data, [(summary, whether it came to its end)])] of one step."""
        out = []
        with open(self.path, 'rb') as f:
            for index, place in self.places[step].items():
                f.seek(place)
                record = json.loads(f.readline())
                # An empty summary, and one with thinking marks, did come to its end: it is a token at least.
                ended = lambda x: (x.get('unfinished') or (x.get('judgement') or {}).get('unfinished')) != 'truncated'
                out.append((record['transcript'], index, [(x['summary'], ended(x)) for x in record['rollouts']]))
        return out


def close(path):
    """Ends a line at which the machine stopped, so that the next record begins a line of its own."""
    path = Path(path)
    if path.is_file() and path.stat().st_size:
        with open(path, 'rb+') as f:
            f.seek(-1, 2)
            if f.read(1) != b'\n':
                f.write(b'\n')


def as_written(tokenizer, prompt, text, ended):
    """The token ids of an old summary behind its prompt, closed with the end token as the sampler does. So is one that ran to the limit without a letter."""
    ids = tokenizer(text, add_special_tokens=False, return_tensors='pt')['input_ids'].to(prompt)
    return torch.cat((prompt, ids, *([prompt.new_full((1, 1), tokenizer.eos_token_id)] if ended or not ids.numel() else [])), 1)
