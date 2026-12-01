#!/usr/bin/env python3
"""Report 1 MiB read costs per source from the sealed hardware campaigns.

The block set is the one the paper's simulator comparison uses: the size suite
at a 1 MiB object, host consumer, bulk policy (`host`). Inside that set the
script reports the read cost three ways, because a campaign stores one read
measurement per served request and the trio in the text is a summary of them:

  campaign   median of each campaign's median request read, then the median
             over campaigns of that source
  pooled     median over all served requests of that source
  quantile   median over campaigns of each campaign's 10th percentile read

Each value is microseconds. `--json` prints the same numbers as a record.
"""

import argparse
import gzip
import json
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCES = ("simulator", "cxl-node1", "dram-node0")
TAGS = (("remote", "remote-20261128"), ("local", "rtx5090-cxl-20261128"))


def load():
    campaigns = []
    for tag, directory in TAGS:
        path = RESULTS / directory / "campaigns.jsonl.gz"
        with gzip.open(path, "rt") as handle:
            for line in handle:
                record = json.loads(line)
                record["_tag"] = tag
                campaigns.append(record)
    return campaigns


def reads(campaign):
    values = [r["read_ns"] for r in campaign["requests"] if isinstance(r, dict)]
    if not values:
        raise ValueError(f"campaign without request reads: {campaign['plan_sha256']}")
    return values


def block(campaigns, size=1 << 20):
    return [c for c in campaigns if c["size"] == size
            and c["suite"] == "size" and c["endpoint"] == "host"
            and c["policy"] == "host"]


def summarize(campaigns):
    out = {}
    for source in SOURCES:
        group = [c for c in campaigns if c["source"] == source]
        if not group:
            raise ValueError(f"no campaigns for source {source}")
        per_campaign = [statistics.median(reads(c)) for c in group]
        per_campaign_p10 = [sorted(reads(c))[max(0, round(0.1 * (len(reads(c)) - 1)))]
                            for c in group]
        pooled = [v for c in group for v in reads(c)]
        out[source] = {
            "campaigns": len(group),
            "requests": len(pooled),
            "campaign_us": statistics.median(per_campaign) / 1e3,
            "pooled_us": statistics.median(pooled) / 1e3,
            "quantile_us": statistics.median(per_campaign_p10) / 1e3,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--campaigns", action="append", default=None,
                        help="campaigns.jsonl.gz to read; default both sealed runs")
    args = parser.parse_args()

    if args.campaigns:
        campaigns = []
        for path in args.campaigns:
            with gzip.open(path, "rt") as handle:
                campaigns.extend(json.loads(line) for line in handle)
    else:
        campaigns = load()
    summaries = summarize(block(campaigns))
    if args.json:
        print(json.dumps(summaries, indent=1))
        return
    print(f"{'source':<12}{'campaigns':>10}{'requests':>10}"
          f"{'campaign':>12}{'pooled':>10}{'p10':>10}  (us)")
    for source in SOURCES:
        s = summaries[source]
        print(f"{source:<12}{s['campaigns']:>10}{s['requests']:>10}"
              f"{s['campaign_us']:>12.2f}{s['pooled_us']:>10.2f}"
              f"{s['quantile_us']:>10.2f}")


if __name__ == "__main__":
    main()