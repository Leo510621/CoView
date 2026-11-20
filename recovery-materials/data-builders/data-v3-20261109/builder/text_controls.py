"""Count outcome-changing controls with identical observable nonpixel inputs."""
from collections import Counter,defaultdict
from pathlib import Path
import json

def evaluate(root):
    output={}
    for part in ('train','val'):
        rows=list(map(json.loads,(root/f'{part}.jsonl').open()))
        groups=defaultdict(list)
        for r in rows:
            # Use the full ordered option list. A label-position change alone never puts two rows in the same group.
            key=(r['question'],r['annotations']['local_view_id'],tuple((c['id'],c['description']) for c in r['collaborators']),
                 tuple(r['options'].items()))
            groups[key].append(r)
        contrast=[g for g in groups.values() if len({r['answer'] for r in g})>1]
        partner=[g for g in groups.values() if len({r['annotations']['official_partner'] for r in g})>1]
        def summary(groups):
            return {'groups':len(groups),'rows':sum(map(len,groups)),'ids':[[r['episode_id'] for r in g] for g in groups]}
        ns=sum(map(len,contrast));n_best=sum(max(Counter(r['answer'] for r in g).values()) for g in contrast)
        output[part]={'answer_changes':dict(**summary(contrast),max_possible_identical_text_correct=n_best,
                      denominator=ns),'route_changes':summary(partner)}
    return {'interpretation':'Same question, local view ID, ordered offered IDs/descriptions and ordered options. For groups with different correct choices an image-free deterministic model using those fields must miss some rows. This is a combinatorial bound only on the reported repeated-input subset, not measured model accuracy or an upper bound for the full split.',**output}
