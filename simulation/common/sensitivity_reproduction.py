"""Compatibility export for the paper's combined sensitivity-analysis tables.

New simulations use the model-wise sensitivity entrypoints. This adapter retains
only the combined scenario-file layout consumed by the existing post-fit analysis.
"""

from simulation.common.weather_store import open_native_inputs
from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from model.common.schema import STAGES, FAMILIES, VERSION
from simulation.provenance import verify_recorded_hash
from .data import BASE, ROOT, sha, checkpoint_path
from .sensitivity import SCENARIOS, simulate
from .workflows import output_directory

OUT = ROOT / 'data/simulation_results/iowa_large_area_20261030'

def fit_scenarios(base=BASE,out=OUT):
 base,out=release_directory(base),resolve_legacy_path(out)
 if base.resolve()!=BASE.resolve():
  raise ValueError('This adapter requires the original paper release; use model-wise sensitivity for other experiments')
 if out.resolve()==OUT.resolve():
  proof=json.loads((out/'scenario_verification.json').read_text())
  if not proof.get('complete'):raise ValueError('Incomplete archived sensitivity results')
  for case in proof['cases']:
   if not verify_recorded_hash(out/'scenarios'/(case['case']+'.npz'),case['sha256']):raise ValueError('Changed archived sensitivity results')
  return proof
 output_directory('T','sensitivity',VERSION,output=out)
 folder_out=out/'scenarios';folder_out.mkdir(exist_ok=True)
 torch.set_num_threads(1)
 units=pd.read_csv((dataset_file(base, 'units.csv.gz')),low_memory=False)
 with open_native_inputs(dataset_file(base, 'native_inputs.npz')) as z:raw,context,lengths=z['raw'],z['context'],z['lengths']
 receipts=[];covered=[]
 for folder in sorted((base/'fits').glob('spatial_*')):
  mem=pd.read_csv(folder/'memberships.csv.gz');ids=mem[mem.role.eq('test')].u.to_numpy(int);covered.extend(ids.tolist())
  completion=json.loads((folder/'complete.json').read_text())
  for name in ['bundle.pkl','stage_schedules.npz','memberships.csv.gz']:
   if not verify_recorded_hash(folder / name, completion['files'][name]):raise ValueError('Frozen input changed: '+str(folder/name))
  signature={'bundle_sha256':sha(folder/'bundle.pkl'),'native_sha256':sha((dataset_file(base, 'native_inputs.npz'))),
   'memberships_sha256':sha(folder/'memberships.csv.gz'),'module_sha256':sha(__file__),'scenarios':SCENARIOS,
   'model_indexes_sha256':{f:sha(checkpoint_path(f,folder.name)) for f in FAMILIES}}
  target=folder_out/(folder.name+'.npz');receipt_path=folder_out/(folder.name+'.json')
  reusable=False
  if target.exists() and receipt_path.exists():
   prior=json.loads(receipt_path.read_text());reusable=prior['signature']==json.loads(json.dumps(signature)) and verify_recorded_hash(target, prior['sha256'])
  if reusable:
   with np.load(target) as a:
    if not np.array_equal(a['u'],ids):raise ValueError('Scenario unit identity differs')
    predictions={f:a[f] for f in FAMILIES}
  else:
   local=units.set_index('u').loc[ids].reset_index();local['original_u']=ids;local['u']=np.arange(len(ids))
   predictions={}
   for f in FAMILIES:
    result=simulate(f,raw[ids],lengths[ids],context[ids],local,case=folder.name)
    predictions[f]=np.stack([result[name] for name in SCENARIOS])
    print(folder.name,f,len(ids),flush=True)
   np.savez_compressed(target,u=ids,scenarios=np.array(list(SCENARIOS)),stage_order=STAGES,**predictions)
  maximum=0.
  with np.load(folder/'stage_schedules.npz') as archive:
   index=pd.Index(archive['u']).get_indexer(ids);assert (index>=0).all()
   for f in FAMILIES:
    np.testing.assert_allclose(predictions[f][0],archive[f][index],rtol=0,atol=3e-4,equal_nan=True)
    maximum=max(maximum,float(np.nanmax(abs(predictions[f][0]-archive[f][index]))))
    for values in predictions[f]:
     ordered=np.where(np.isfinite(values),values,np.inf)
     assert not (np.diff(ordered,axis=1)<0).any()
  receipt=dict(complete=True,case=folder.name,sequences=len(ids),signature=signature,sha256=sha(target),baseline_replay_max_abs=maximum)
  receipt_path.write_text(json.dumps(receipt,indent=2)+'\n');receipts.append(receipt)
 assert len(covered)==len(units) and len(set(covered))==len(units)
 (out/'scenario_verification.json').write_text(json.dumps(dict(complete=True,sequences=len(covered),cases=receipts),indent=2)+'\n')

