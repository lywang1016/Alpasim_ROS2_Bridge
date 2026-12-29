"""Serial per-scene gate. Stop on a technical error, retain actual driving failures."""
from pathlib import Path
import json
import os
import sys
import subprocess
import time

ROOT=Path(os.environ['P'])
OUT=Path(os.environ['T'])
MODE=['shadow-S2','C-S2','C-S4','C-S5','C-S1c','C-S3']

def run_step(stage,label):
    name=stage+'-'+label
    cmd=[sys.executable,'-B','-u','-m','step_C.online_c02.'+stage,label]
    print(time.strftime('%F %T'),stage,label,flush=True)
    with (OUT/(name+'.log')).open('x') as out:
        subprocess.run(['/usr/bin/time','-v','-o',str(OUT/(name+'.time')),*cmd],check=True,
                       stdout=out,stderr=subprocess.STDOUT)

def current(label):
    check=json.loads((ROOT/'reviews'/label/'gate.json').read_text())
    if check['status']!='PASS' or check['label']!=label:
        raise RuntimeError(label)
    return check

def run(labels):
    if not labels or labels!=MODE[MODE.index(labels[0]):MODE.index(labels[0])+len(labels)]:
        raise ValueError('Requires a consecutive subset in protocol order')
    for label in labels:
        if MODE.index(label)>=2:
            gate=current('C-S2')
            if gate['issued']==0 or gate['max_rig_A_m']<=.001 or gate['max_ref_m']>.001:
                raise RuntimeError('No actual C intervention demonstrated on S2')
        run_step('launch',label)
        run_step('validate',label)
        proof=current(label)
        print('Readback',label,proof['nodes'],proof['issued'],proof['max_ref_m'],flush=True)
        if label=='shadow-S2' and proof['issued']:
            raise RuntimeError('shadow changed driving')

if __name__=='__main__':run(sys.argv[1:])
