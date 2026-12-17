#!/usr/bin/env python3
"""Export the historical sarcasm cohorts from original external audit records."""
import argparse
import os
import json,pathlib,hashlib,re,random


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=pathlib.Path,required=True,
                        help='Original audit-work directory containing the manifest and paired audit')
    parser.add_argument('--output',type=pathlib.Path,
                        help='External legacy reference directory; defaults to AMBIGUITY_DATA_ROOT/legacy')
    args=parser.parse_args()
    if args.output is None:
        if not os.environ.get('AMBIGUITY_DATA_ROOT'):
            parser.error('Provide --output or set AMBIGUITY_DATA_ROOT; generated reference data stays external.')
        args.output=pathlib.Path(os.environ['AMBIGUITY_DATA_ROOT'])/'legacy'
    b=args.source_root.expanduser().resolve();o=args.output.expanduser().resolve()
    o.mkdir(parents=True,exist_ok=True)
    raw=(b/'human-validation-manifest-2026-10-07-75/manifest.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='93fd6ad1e15511c22c530f62cfbc5967fe51c5fb5eb614cb59f9ddc033ed3968'
    m=json.loads(raw); by={x['id']:x for x in m['recordings']}
    p=json.loads((b/'blind-audit-analysis-2026-10-14/paired-contrast.json').read_text())
    src=(b/'analyze-blind-audit-2026-10-14.mjs').read_text()
    historical=dict(re.findall(r"'([^']+)':'(genuine|sarcastic)'",src))
    def semantic(r):
     t=r['interpretation_1' if r['intended_interpretation']=='r1' else 'interpretation_2']
     if t.startswith('The speaker genuinely '):return 'genuine'
     if t.startswith('The speaker sarcastically '):return 'sarcastic'
     assert re.fullmatch('sar_00[1-9]',r['pair_id']) and t in historical,t
     return historical[t]
    rows=[]; gold=[]; pairs=[]
    for x in p['details']:
     if x['category']!='sarcasm' or x['result']!='intended_contrast':continue
     uid=hashlib.sha256((x['speaker_id']+x['pair_id']).encode()).hexdigest()[:16]
     unanimous=all(v==x['consensus_r1'] for v in x['votes_r1']) and all(v==x['consensus_r2'] for v in x['votes_r2'])
     split='primary' if unanimous else 'secondary'; pairs.append((uid,split,x['pair_id']))
     for k in ['recording_r1','recording_r2']:
      r=by[x[k]]; rid=hashlib.sha256(r['id'].encode()).hexdigest()[:20]
      rows.append(dict(id=rid,hf_path=r['hf_path'],sha256=r['audio_sha256']))
      gold.append(dict(id=rid,pair=uid,sentence=x['pair_id'],speaker_group=hashlib.sha256(x['speaker_id'].encode()).hexdigest()[:16],split=split,label=semantic(r)))
    assert len(rows)==388 and sum(x['split']=='primary' for x in gold)==168
    # Four pairs per agreement group, distinct sentences within each group.
    rng=random.Random(20261015); pilot=[]
    for split in ['primary','secondary']:
     pool=[x for x in pairs if x[1]==split];rng.shuffle(pool);seen=set()
     for uid,_,sentence in pool:
      if sentence in seen:continue
      pilot.append(uid);seen.add(sentence)
      if len(seen)==4:break
    pilot_ids=[x['id'] for x in gold if x['pair'] in pilot]
    for name,obj in [('inputs.json',rows),('gold.json',gold),('pilot.json',pilot_ids),('provenance.json',dict(snapshot=p['snapshot_at'],manifest_sha256=hashlib.sha256(raw).hexdigest(),audio_revision=m['data_revision'],dataset=m['repository'],selection_seed=20261015,primary_pairs=84,secondary_pairs=110,pilot_pairs=8,semantic_mapping='Version-specific interpretation wording; historical mapping copied from saved October 14 analysis.',source_paired_sha256=hashlib.sha256((b/'blind-audit-analysis-2026-10-14/paired-contrast.json').read_bytes()).hexdigest()))]:
     (o/name).write_text(json.dumps(obj,indent=2)+'\n')
    print('Exported 388 inputs, 168 primary recordings, 16 pilot recordings. No audio copied.')


if __name__=='__main__':
    main()
