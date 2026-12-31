"""Opt-in balanced, independent noise blocks for comparing a fixed pair of finalists."""
from collections import Counter
from src.planning.selection import risk_key

def balanced_panel(castles, seeds, offset=0):
    """Each seed sees two distinct castles. Each three-seed block covers all six."""
    castles, seeds = tuple(castles), tuple(seeds)
    if len(set(castles))!=6 or len(castles)!=6 or not seeds or len(seeds)%3 or len(set(seeds))!=len(seeds):
        raise ValueError("Expected six castles and unique seeds in blocks of three")
    ring=list(castles[1:])
    jobs=[]
    for b in range(len(seeds)//3):
        shift=(offset+b)%5
        a=[castles[0]]+ring[shift:]+ring[:shift]
        for i in range(3):
            jobs.extend((cc,seeds[3*b+i]) for cc in (a[i],a[-1-i]))
    return jobs

def paired_choice(pair, summarize, *, mode="risk", cap=.125):
    """Never rank a partial command log. No verification samples are accepted as input."""
    if len(pair)!=2 or mode not in ("risk","strict"):
        raise ValueError("Require two finalists and a known selection mode")
    def cells(rows):
        keys={(x['castle'],x['seed'])for x in rows}
        if len(keys)!=18 or len(rows)!=18 or sorted(Counter(x['castle']for x in rows).values())!=[3]*6:
            raise ValueError("Unbalanced 18-scenario panel")
        if any(not (x['is_final_score'] and x['is_valid_label']) or x['extra'] for x in rows):
            raise ValueError("Invalid runoff evidence")
        return keys
    if cells(pair[0])!=cells(pair[1]):
        raise ValueError("Different scenarios")
    scores=list(map(summarize,pair))
    def rank(i):
        # Optional tighter safety rule. Never let a secondary rule see held-out scores.
        return risk_key(scores[i],cap if mode=="risk" else 1/18)
    return max(range(2), key=rank)
