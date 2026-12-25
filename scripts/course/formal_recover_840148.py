"""One approved omission for the 2026-12-24 R3PositiveOnly panel."""
from scripts.course import next_play as play
import os,sys
from pathlib import Path

ARM='R3PositiveOnly'
OMIT=840148

def included(arm,seeds):
    return [s for s in seeds if not (arm==ARM and s==OMIT)]

if __name__=='__main__':
    root=Path(os.environ['NEXT_RUN'])
    if root.name!='course-formal-1224' or len(sys.argv)!=1:
        raise ValueError('wrong panel')
    ck=root/'train'/ARM
    play.GROUPS=list(play.GROUPS)
    play.GROUPS[9]=included(ARM,play.GROUPS[9])
    if len(play.GROUPS[9])!=15:
        raise ValueError('wrong shard')
    sys.argv += ['run','--workspace',os.environ['W'],'--out',str(root/'play'),
                 '--previous',str(root.parent/'course-r2-tune-20261222/play/results/confirm'),
                 '--arm',ARM,'--checkpoint',str(ck/(ARM+'.pt')),
                 '--expected-sha',play.read_json(ck/'checkpoint.json')['sha256'],
                 '--shard-index','9','--shard-count','32']
    play.main()
