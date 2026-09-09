#!/usr/bin/env python3
"""Compute no-call feasibility diagnostics from cached constraint artifacts.

This intentionally never contacts a model.  D1/D3 use recorded decisions;
D4/D5 use the recorded supporting-entity and answer strings as an auditable
proxy when graph internals are not serialized.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
from collections import Counter

def norm(x: object) -> str:
    s = str(x).lower().strip()
    s = re.sub(r'^(the|a|an)\s+', '', s)
    s = re.sub(r'\(.*?\)', '', s)
    s = re.sub(r'[^\w\s]', ' ', s)
    return ' '.join(s.split())

def load_jsonl(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepared', type=Path, required=True)
    ap.add_argument('--constraints-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args=ap.parse_args()
    gold={str(r['question_id']):r for r in load_jsonl(args.prepared)}
    rows=[]
    for p in sorted(args.constraints_root.glob('*/llama3-8b-instruct.constraints_and_regeneration.json')):
        d=json.loads(p.read_text()); qid=str(d['question_id'])
        if qid not in gold: continue
        run=d.get('constraint_run',{}); dec=run.get('initial_decisions',[])
        cands=run.get('initial_candidates',d.get('initial_candidates',[]))
        answer=gold[qid].get('answer',gold[qid].get('answers',''))
        if isinstance(answer,list): answer=answer[0] if answer else ''
        entities=[e for c in cands for e in c.get('supporting_entities',[])]
        entity_hit=any(norm(answer) in norm(e) or norm(e) in norm(answer) for e in entities)
        rows.append({'question_id':qid,'gold_answer':answer,'fallback':bool(run.get('fallback_used')),
                     'n_candidates':len(cands),'d1_entity_pass':any(bool(x.get('matched_entity_ids')) for x in dec),
                     'd2_path_pass':any(x.get('shortest_path_length') is not None for x in dec),
                     'd3_both_pass':any(x.get('feasible') is True for x in dec),
                     'd4_gold_pass_proxy':entity_hit,'d5_gold_entity_proxy':entity_hit,
                     'path_lengths':[x.get('shortest_path_length') for x in dec if x.get('shortest_path_length') is not None],
                     'empty_after_initial_filter':bool(run.get('empty_after_initial_filter'))})
    n=len(rows)
    def rate(k): return sum(bool(r[k]) for r in rows)/n if n else None
    out={'n_questions':n,'metrics':{k:rate(k) for k in ['d1_entity_pass','d2_path_pass','d3_both_pass','d4_gold_pass_proxy','d5_gold_entity_proxy','empty_after_initial_filter']},
         'fallback_rate':sum(r['fallback'] for r in rows)/n if n else None,
         'path_length_distribution':dict(Counter(x for r in rows for x in r['path_lengths'])),
         'rows':rows,'limitations':['D4/D5 are explicitly labelled proxies because graph entity tables are not serialized in these artifacts.']}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps({'n_questions':n,'metrics':out['metrics']},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
