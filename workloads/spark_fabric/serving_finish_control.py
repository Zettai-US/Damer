"""Device stop/continuation decisions for ordinary greedy DSpark requests."""
import json
import os
from pathlib import Path
import torch
import triton
import triton.language as tl

ENABLED = os.environ.get('DAMER_GPU_FINISH', '0') == '1'
COUNTERS = {}


@triton.jit
def _finish_kernel(tokens, accepted, seq_lens, metadata, decisions,
                   STRIDE: tl.constexpr, BLOCK: tl.constexpr, EOS: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    n = tl.load(accepted + row)
    ids = tl.load(tokens + row * STRIDE + j, j < STRIDE, other=-1)
    meta = metadata + row * (5 + EOS)
    prompt = tl.load(meta)
    cap = tl.load(meta + 1)
    vocab = tl.load(meta + 2)
    eos_n = tl.load(meta + 3)
    eligible = tl.load(meta + 4)
    k = tl.arange(0, EOS)
    stop_ids = tl.load(meta + 5 + k)
    used = (j < n) & (j < STRIDE)
    invalid = tl.sum((used & ((ids < 0) | ((vocab > 0) & (ids >= vocab)))).to(tl.int32), 0) > 0
    matches = tl.sum(((ids[:, None] == stop_ids[None, :]) & (k[None, :] < eos_n)).to(tl.int32), 1) > 0
    first = tl.min(tl.where(used & matches, j, BLOCK), 0)
    after = tl.load(seq_lens + row) - prompt + 1
    position = after - n + first + 1
    matched = tl.sum(tl.where(j == first, ids, 0), 0)
    has_eos = first < BLOCK
    is_length = (has_eos & (position > cap)) | ((~has_eos) & (after >= cap))
    reason = tl.where(has_eos, 1, 0)
    reason = tl.where(is_length, 2, reason)
    reason = tl.where(invalid, 3, reason)
    valid_shape = (n > 0) & (n <= STRIDE) & (after >= n) & (cap > 0)
    reason = tl.where((eligible == 0) | (~valid_shape), 4, reason)
    length = tl.where(is_length, cap, position)
    out = decisions + row * 5
    tl.store(out, reason)
    tl.store(out + 1, length)
    tl.store(out + 2, matched)
    tl.store(out + 3, after)
    tl.store(out + 4, n)


def _metadata(req):
    cached = getattr(req, '_damer_finish_metadata', None)
    if cached is not None:
        return cached
    params = req.sampling_params
    eligible = not any((getattr(req, 'grammar', None) is not None,
                        getattr(req, 'beam_group', None) is not None,
                        bool(getattr(req, 'return_sampling_mask', False)),
                        bool(getattr(params, 'stop_strs', None)),
                        bool(getattr(params, 'stop_regex_strs', None)),
                        not (getattr(params, 'temperature', None) == 0 or getattr(params, 'top_k', None) == 1),
                        getattr(req, 'input_embeds', None) is not None,
                        getattr(req, 'multimodal_inputs', None) is not None,
                        getattr(req, 'mrope_positions', None) is not None))
    eos = set()
    if not params.ignore_eos:
        eos.update(params.stop_token_ids or ())
        eos.update(req.eos_token_ids or ())
        tokenizer = req.tokenizer
        if tokenizer is not None:
            if tokenizer.eos_token_id is not None:
                eos.add(tokenizer.eos_token_id)
            eos.update(tokenizer.additional_stop_token_ids or ())
    eos = sorted(int(x) for x in eos if x is not None)
    if len(eos) > 32:
        eligible = False
    eos = eos[:32]
    cached = [len(req.origin_input_ids), int(params.max_new_tokens),
              int(req.vocab_size or 0), len(eos), int(eligible)] + eos + [-1] * (32 - len(eos))
    req._damer_finish_metadata = cached
    return cached


def decide_finish(batch, accepted):
    if not ENABLED:
        return None
    tokens = accepted.out_tokens
    rows = [_metadata(req) for req in batch.reqs]
    if tokens.ndim != 2 or tokens.shape[0] != len(rows) or not tokens.is_contiguous():
        raise RuntimeError('Unexpected DSpark finish-control tensor layout')
    metadata = torch.tensor(rows, dtype=torch.int64, device=tokens.device)
    decisions = torch.empty((len(rows), 5), dtype=torch.int64, device=tokens.device)
    _finish_kernel[(len(rows),)](tokens, accepted.commit_lens, accepted.new_seq_lens,
                                metadata, decisions, tokens.shape[1],
                                triton.next_power_of_2(tokens.shape[1]), 32)
    return decisions


def _count(name, flush=False):
    COUNTERS[name] = COUNTERS.get(name, 0) + 1
    total = sum(COUNTERS.values())
    if flush or total % 128 == 0:
        root = Path('/out/finish-control');root.mkdir(exist_ok=True)
        target = root / f'worker-{os.getpid()}.json'
        temp = target.with_suffix('.tmp')
        temp.write_text(json.dumps(COUNTERS, sort_keys=True) + '\n')
        temp.replace(target)


def apply_finish_decision(req, result, index, new_accept_len):
    decisions = getattr(result, 'damer_finish_decisions', None)
    if decisions is None:
        return False
    if req.finished() or req.to_finish or new_accept_len < 1:
        _count('host_priority');return False
    reason, length, token, generated, accepted = map(int, decisions[index].tolist())
    if generated != len(req.output_ids) or accepted != new_accept_len:
        _count('count_mismatch', True);return False
    if reason in (3, 4):
        _count('invalid_token' if reason == 3 else 'ineligible');return False
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH, FINISH_MATCHED_TOKEN
    if reason == 1:
        req.finished_reason = FINISH_MATCHED_TOKEN(matched=token)
        req.finished_len = length
        _count('gpu_eos', True)
    elif reason == 2:
        req.finished_reason = FINISH_LENGTH(length=length)
        req.finished_len = length
        _count('gpu_length', True)
    elif reason == 0:
        _count('gpu_continue')
    else:
        _count('unknown_decision', True);return False
    return True
