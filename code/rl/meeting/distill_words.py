"""A teacher with another tokenizer (gold, alm): its prompt, its tokens for the student's summary, and the pieces of the text that both see as whole tokens.

Both tokenizers have to cut texts into bytes in the way of GPT-2, as those of Qwen, Llama 3, DeepSeek, GLM and gpt-oss do: there the name of a token has one
letter per byte, so the place in the text at which a token ends is known without turning anything into text."""
import torch

import mixed_keyfacts as keyfacts
from rl_algos.opd_words import align

PROBE = '会议 meeting 2026年12月，3.5% 😀\n'


def names(tokenizer, ids):
    """The name of every token. The output layer has a few rows more than there are words; the sampler can draw one of them, which has no name."""
    return [w or '' for w in tokenizer.convert_ids_to_tokens([int(i) for i in ids])]


def check(tokenizer, whose):
    ids = tokenizer(PROBE, add_special_tokens=False)['input_ids']
    if sum(map(len, names(tokenizer, ids))) != len(PROBE.encode()):
        raise SystemExit(f'The tokenizer of the {whose} does not cut texts into bytes in the way of GPT-2. gold and alm cannot line it up.')


def shared_words(mine, theirs):
    """(numbers in the student's vocabulary, numbers in the teacher's) of the words both have, and of the two tokens that end an answer."""
    others, own = theirs.get_vocab(), mine.get_vocab()
    special = {*mine.all_special_tokens, *theirs.all_special_tokens}
    pairs = [(own[w], others[w]) for w in sorted(own.keys() & others.keys()) if w not in special] + [(mine.eos_token_id, theirs.eos_token_id)]
    return tuple(torch.tensor(x) for x in zip(*pairs))


def prompt_of(tokenizer, transcript, extra=None):
    """The student's conversation in the teacher's own chat format, as token ids [1, n]."""
    messages = [{'role': 'system', 'content': keyfacts.STUDENT_SYSTEM_PROMPT},
                {'role': 'user', 'content': keyfacts.student_request(transcript) + ('\n\n' + extra if extra else '')}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=keyfacts.ENABLE_THINKING)
    return tokenizer(text, add_special_tokens=False, return_tensors='pt')['input_ids']


def line_up(mine, theirs, ids, text, ended):
    """The teacher's tokens for a summary, and the pieces: a dict with their_tokens, pieces, their_pieces and single as rl_algos.opd_words wants them. ids: the
    student's tokens, the end token included if the summary came to its end. The two end tokens are a piece of their own."""
    own = ids[:-1] if ended else ids
    other = torch.tensor(theirs(text, add_special_tokens=False)['input_ids'], dtype=torch.long)
    a, b = names(mine, own), names(theirs, other)
    ends = lambda words: torch.tensor([len(w) for w in words]).cumsum(0).tolist()
    # Of a letter that was broken inside the summary or at its end the text has another sign with another length: only pieces with the same bytes count.
    pairs = [(p, q) for p, q in align(ends(a), ends(b)) if ''.join(a[i] for i in p) == ''.join(b[j] for j in q)] if a and b else []
    if ended:
        pairs.append(([len(own)], [len(other)]))
        other = torch.cat((other, torch.tensor([theirs.eos_token_id])))
    return dict(their_tokens=other, pieces=[p for p, _ in pairs], their_pieces=[q for _, q in pairs],
                single=torch.tensor([len(p) == len(q) == 1 for p, q in pairs], dtype=torch.bool))
