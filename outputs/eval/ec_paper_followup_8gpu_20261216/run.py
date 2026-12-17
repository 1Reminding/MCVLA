"""Launch once using the original eight-GPU jobs, isolating only the new control log."""
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts/eval'))
import ec_paper_followup as ctl

if __name__ == '__main__':
    ctl.OUT = Path(__file__).resolve().parent
    check = ctl.read(ctl.OUT/'preflight_inputs.json')
    ctl.require(check['accepted'] and check['verified_all_request_seeds']
                and check['physical_gpus']==list(range(8)), 'Bad acceptance record')
    ctl.require(ctl.digest(Path(ctl.__file__)) == check['controller_sha256'],'Controller drift')
    ctl.require([(name,n) for name,_,_,_,n in ctl.JOBS]==[('mini',900),('all_e4L',2394)],'Queue changed')
    for rel,digest in check['prior_pins'].items():
        ctl.require(ctl.digest(ctl.ROOT/rel)==digest,'Input drift '+rel)
    if sys.argv[1:]==['test']:
        ctl.test()
        ctl.require(ctl.unlocked() and not (ctl.OUT/'process.json').exists(), 'Controller busy')
    elif sys.argv[1:]==['queue']:
        ctl.run()
    else:
        raise SystemExit('test|queue')

