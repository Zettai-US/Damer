"""Apply checked edits to a private copy of the installed serving source."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
root = Path(importlib.util.find_spec('sglang').origin).parent
records = []

def change(relative, old, new):
    path = root / relative
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f'Unexpected patch anchor: {relative}: {source.count(old)}')
    records.append(dict(path=relative, original_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    path.write_text(source.replace(old, new))

change('srt/managers/utils.py',
       '    cap_lens: Optional[torch.Tensor] = None',
       '    cap_lens: Optional[torch.Tensor] = None\n    damer_finish_decisions: Optional[torch.Tensor] = None')
change('srt/managers/utils.py',
       '        if self.cap_lens is not None:\n            self.cap_lens = _async_d2h(self.cap_lens)',
       '        if self.cap_lens is not None:\n            self.cap_lens = _async_d2h(self.cap_lens)\n        if self.damer_finish_decisions is not None:\n            self.damer_finish_decisions = _async_d2h(self.damer_finish_decisions)')
old = '        return GenerationBatchResult(\n            logits_output=logits_output,\n            next_token_ids=accept.out_tokens.reshape(-1),'
new = '        from sglang.damer_finish_control import decide_finish\n        finish_decisions = decide_finish(batch, accept)\n        return GenerationBatchResult(\n            damer_finish_decisions=finish_decisions,\n            logits_output=logits_output,\n            next_token_ids=accept.out_tokens.reshape(-1),'
change('srt/speculative/dspark_components/dspark_worker_v2.py', old, new)
change('srt/managers/scheduler_components/batch_result_processor.py',
       '            req.update_finish_state(new_accept_len)',
       '            from sglang.damer_finish_control import apply_finish_decision\n            if not apply_finish_decision(req, result, i, new_accept_len):\n                req.update_finish_state(new_accept_len)')
shutil.copyfile('/opt/damer/serving_finish_control.py', root / 'damer_finish_control.py')
print(json.dumps(records, indent=2))
