# Operator record

## 2026-11-30 19:05 UTC, Damer phase 2

> 能不能都做掉? ... 我们的新的东西都更新进去,
> 然后 commit push; 去把接下来的都做掉, 也要求真实模型

The phase-2 brief explicitly authorizes edits to the paper in /workspaces/paper,
including its abstract, introduction, implementation, evaluation and citations.
Pull before each edit; commit small steps and push each commit to Overleaf.
Keep the existing voice and a body of at most 12 pages. The earlier instruction
to leave the paper unchanged is superseded for these specified phase-2 edits.
The full dated brief is retained in the Workspace lane/prompt.md.

Use the one existing checkout and build output. Do not create a branch, stash,
worktree, clone or source copy. Preserve raw evidence. E3 is removed. GPU-visible
NIC MMIO is closed after the P0 host resets. Only the four Sparks execute work.
No host installation or networking, driver, service or kernel changes.

## 2026-11-30, paper handoff

The coordinator relayed a new operator decision in lane/resume-msg.md:

> the paper is written by the coordinator from now on. Do not edit, commit to or push /workspaces/paper any more, and do not build it. Stop PAPER work now; continue only with the CODE and experiment items

This ends the earlier phase-2 permission to edit or build the separate paper.
The last paper commit before receipt is 96a9956. Further results and figures
are delivered only through this repository. Code and experiment work continues.

## 2026-11-30 20:25 UTC, production serving scope

The coordinator relayed the operator's production-only serving decision and
his words:

> 必须确保跑起来

Use the fleet's DeepSeek-V4.1-Flash SGLang TP4 deployment on the four Sparks
for both real-serving tiers. The earlier Qwen tiers are cancelled. Do not
submit further Qwen downloads, copies or serving jobs. Tier 1 uses the
`damer-deepseek` gateway alias, unique prompt prefixes and fresh connections,
with raw streaming evidence at concurrency 1/4/16/32, approximately
1k/8k/32k input tokens and 256 output tokens, at least 20 requests per point.
Measure clean, shared-host-core stress and stress excluding the production
process CPU affinities. Read server configuration before and after. Tier 2
starts with a design note derived from the installed SGLang source; any
experimental implementation belongs to a replacement test image/container,
never the production deployment. Request a four-host window only after a
short clean alias test succeeds. The full coordinator instruction remains
in the Workspace's lane/resume-msg.md.

At 20:30 UTC the coordinator reports stopping request 023's CPU build
containers before restoring DeepSeek, because they reduce available KV
memory. NCCL build launch remains evidence of launch only. Resume its
bounded effort in a freed GPU window, without competing with production
serving memory. The released two-host window remains closed.

## 2026-11-30 21:00 UTC, consolidated lane ownership

The current phase assigns all Damer experiments, analysis and manuscript updates to this lane through the submission deadline. The coordinator schedules serving/freed-GPU windows, operates production inference and gateway routing, and reviews pushed work. This supersedes the earlier manuscript handoff above. Code and manuscript edits, builds, commits and pushes use the existing Workspace checkouts and configured identities. An experimental copy of the serving image is authorized for GPU-control work; the production deployment remains unchanged.
