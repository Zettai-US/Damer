"""Compare device decisions with the installed request-finish implementation."""
import copy
import json
from types import SimpleNamespace
import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.damer_finish_control import apply_finish_decision, decide_finish

cases = [
    ('continue', 1, [10, 11], False),
    ('early-eos', 1, [2, 10], False),
    ('eos-after-cap', 255, [10, 11, 2], False),
    ('eos-at-cap', 255, [2], False),
    ('cap-overshoot', 254, [10, 11, 12], False),
    ('padding-eos', 1, [10], False),
    ('ignore-eos', 1, [2, 10], True),
    ('invalid-after-eos', 1, [2, -1], False),
    ('invalid-vocab', 1, [128, 10], False),
    ('additional-stop', 1, [4, 10], False),
    ('request-stop', 1, [5, 10], False),
]
reqs = []
for name, before, tokens, ignore in cases:
    req = Req.__new__(Req)
    req.origin_input_ids = [20, 21, 22]
    req.output_ids = [10] * before + tokens
    req.finished_reason = None
    req.finished_len = None
    req.to_finish = None
    req.sampling_params = SimpleNamespace(ignore_eos=ignore, stop_token_ids={5},
        stop_strs=[], stop_regex_strs=[], max_new_tokens=256, temperature=1, top_k=1)
    req.eos_token_ids = {2, 3}
    req.tokenizer = SimpleNamespace(eos_token_id=2, additional_stop_token_ids={4})
    req.vocab_size = 128
    req.grammar = None
    req.beam_group = None
    req.return_sampling_mask = False
    req.input_embeds = None
    req.multimodal_inputs = None
    req.mrope_positions = None
    reqs.append(req)
rows = [tokens + [2] * (6 - len(tokens)) for _, _, tokens, _ in cases]
accepted = SimpleNamespace(
    out_tokens=torch.tensor(rows, dtype=torch.int64, device='cuda'),
    commit_lens=torch.tensor([len(t) for _, _, t, _ in cases], dtype=torch.int32, device='cuda'),
    new_seq_lens=torch.tensor([before + len(t) + 2 for _, before, t, _ in cases], dtype=torch.int64, device='cuda'))
decisions = decide_finish(SimpleNamespace(reqs=reqs), accepted)
torch.cuda.synchronize()
assert decisions is not None
result = SimpleNamespace(damer_finish_decisions=decisions.cpu())
report = []
for i, ((name, _, tokens, _), req) in enumerate(zip(cases, reqs)):
    oracle = copy.deepcopy(req)
    oracle.update_finish_state(len(tokens))
    engaged = apply_finish_decision(req, result, i, len(tokens))
    if not engaged:
        req.update_finish_state(len(tokens))
    def state(r):
        reason = None if r.finished_reason is None else r.finished_reason.to_json()
        return dict(reason=reason, length=r.finished_len, output_ids=r.output_ids)
    assert state(req) == state(oracle), (name, state(req), state(oracle))
    report.append(dict(case=name, gpu_engaged=engaged, state=state(req)))
print(json.dumps(dict(passed=len(report), cases=report), indent=2))
