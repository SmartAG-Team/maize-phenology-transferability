"""Enriched exclusion provenance and current preweather audit metadata."""

from data_paths import release_directory

from data_paths import dataset_file

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

import pandas as pd

from .calendar_qc import EXCLUDED_IDS, PARENT

from .data import ROOT, BASE, sha, dump

def build(base=BASE):
    base=release_directory(base);destination=base/'provenance/calendar_quality_control'
    destination.mkdir(parents=True,exist_ok=True)
    raw_path=ROOT/'data/raw/c2d2/c2d2_maize_processed_native.csv.gz'
    proof_path=destination/'verification.json'
    if proof_path.exists():
        previous=json.loads(proof_path.read_text())
        if (verify_recorded_hash(__file__, previous.get('implementation_sha256'))
                and all(verify_recorded_hash(p, v) for p,v in previous['input_sha256'].items())
                and all(verify_recorded_hash(destination / p, v) for p,v in previous['output_sha256'].items())
                and all(verify_recorded_hash(base / p, v) for p,v in previous.get('template_sha256',{}).items())):
            return previous
    columns=['ID','RecordGroupID','RecordType','TrialYearRaw','CountryFinal','PlantingDateRaw',
        'PlantDateFormattedRaw','PlantDateFinal','QualPlantDateChange','AppDateRaw','EvalDateRaw',
        'GSDateFinal','CropStageMajorEvalFinal','CropStageMeanEvalRaw','CropStageMaxEvalFinal']
    header=pd.read_csv(raw_path,nrows=0);columns=[c for c in columns if c in header]
    rows=[]
    for frame in pd.read_csv(raw_path,usecols=columns,chunksize=50000,low_memory=False):
        rows.append(frame[frame.ID.isin(EXCLUDED_IDS)].copy())
    raw=pd.concat(rows,ignore_index=True)
    exclusions=pd.read_csv((dataset_file(base, 'excluded_calendar_records.csv')),low_memory=False)
    exclusions['ID']=exclusions.source_locator.str.extract(r'^ID=(\d+);')[0].astype(int)
    raw=raw.merge(exclusions[['ID','label_id','stage','elapsed_days','source_locator','calendar_exclusion_reason']],
        on='ID',validate='one_to_one').sort_values('ID')
    assert len(raw)==14 and set(raw.ID)==EXCLUDED_IDS
    original=pd.to_datetime(raw.PlantDateFormattedRaw,errors='coerce')
    assessment=pd.to_datetime(raw.GSDateFinal,errors='coerce')
    raw['days_after_original_sowing']=(assessment-original).dt.days
    raw.to_csv(destination/'excluded_original_source_records.csv',index=False)
    with pd.ExcelWriter(destination/'calendar_exclusion_audit.xlsx',engine='openpyxl') as writer:
        raw.to_excel(writer,sheet_name='excluded_source_records',index=False)
        writer.book.worksheets[0].freeze_panes='A2'
    pre_path=base/'input_audit/preweather_verification.json'
    parent_record=json.loads((PARENT/'input_audit/preweather_verification.json').read_text())
    parent_copy=base/'input_audit/parent_preweather_verification.json'
    dump(parent_copy,parent_record)
    pre=pd.read_csv(base/'input_audit/labels_preweather.csv.gz',low_memory=False)
    record=dict(parent_record,source_rows=231954,admitted_preweather=len(pre),units=pre.unit.nunique(),
        counts_by_source=pre.source.value_counts().to_dict(),calendar_exclusions=14,
        parent_audit_sha256=sha(parent_copy),
        acquisition_provenance='Weather requests and acquisition manifests retain their original parent provenance; model inputs contain only retained planting sequences.')
    dump(pre_path,record)
    # The manuscript adapters expect the original eight-result-section skeleton.
    # Author metadata, references and declarations retain their latest version.
    template_root=ROOT/'paper'
    provenance=base/'provenance/previous_paper'
    provenance.mkdir(parents=True,exist_ok=True)
    template_hashes={}
    for name in ['article_content.json','supplementary_content.json']:
        template=json.loads((template_root/name).read_text())
        latest=json.loads((PARENT/'paper'/name).read_text())
        for field in ['author','author_details','affiliation','affiliations','email','references']:
            if field in latest: template[field]=latest[field]
        current_backmatter={h:p for h,p in latest['sections'] if not h[:1].isdigit() and not h.startswith('S')}
        template['sections']=[(h,current_backmatter.get(h,p)) for h,p in template['sections']]
        dump(provenance/name,template)
        template_hashes[str((provenance/name).relative_to(base))]=sha(provenance/name)
    for name in ['journal_preparation.json','author_affiliations.json','references.csl.json']:
        source=PARENT/'paper'/name
        (provenance/name).write_bytes(source.read_bytes())
    proof=dict(complete=True,implementation_sha256=sha(__file__),excluded_source_records=14,excluded_R5=9,excluded_linked_vegetative=5,
        input_sha256={str(raw_path):sha(raw_path),str((dataset_file(base, 'excluded_calendar_records.csv'))):sha((dataset_file(base, 'excluded_calendar_records.csv')))},
        template_sha256=template_hashes,
        output_sha256={p.name:sha(p) for p in destination.iterdir() if p.is_file() and p.name!='verification.json'})
    dump(destination/'verification.json',proof)
    return proof

if __name__=='__main__':
    print(json.dumps(build()))
