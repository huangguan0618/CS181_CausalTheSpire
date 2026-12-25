"""Close the idle formal queue only after the authorized recovery passes audit."""
from datetime import datetime,timezone
import os,json
from pathlib import Path
from scripts.course import formal_report as report
from scripts.course.formal_queue import Queue
from scripts.course.formal_recover_840148 import ARM,OMIT

def main():
    root=Path(os.environ['NEXT_RUN'])
    q=Queue(root,Path(os.environ['W']))
    cohorts,arms=q.refresh()
    if not all(c['ready'] for c in cohorts.values()) or not all(
           s['checkpoint'] and 'error' not in s and s['groups_committed']==32 for s in arms.values()):
        raise RuntimeError('incomplete queue')
    report.main()
    result=json.loads((root/'paired.json').read_bytes())
    status=json.loads((root/'before-exclusion.json').read_bytes())
    for arm, info in status['evaluation'].items():
        if info['checkpoint_sha256']!=arms[arm]['checkpoint'][1]:
            raise ValueError('checkpoint changed')
        info.update(groups_committed=32,missing_groups=[],scored=result['n_by_arm'][arm])
    status.update(finished=True,updated_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  games_scored_per_arm={a:v['scored'] for a,v in status['evaluation'].items()},
                  excluded={ARM:[OMIT]},summary_error=None,active={})
    t=root/'.closed.tmp'
    t.write_text(json.dumps(status,indent=2)+'\n')
    t.replace(root/'status.json')
    print('finished',result['wins'])
if __name__=='__main__':
    main()
