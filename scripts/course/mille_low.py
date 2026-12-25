"""Longer IPC deadlines for starved low-priority jobs. Game limits remain fixed."""
from dataclasses import replace
import os
from scripts.course import mille_play

DEADLINES = dict(start_timeout=1200., reset_timeout=300., step_timeout=120.)


def patient_loader(load):
    def create(*args, **kwargs):
        rt = load(*args, **kwargs)
        rt.host_config = replace(rt.host_config, **DEADLINES)
        return rt
    return create


def main():
    import sys
    # The cluster owns groups 0..18. Also protect already-running dispatchers.
    if '--shard-index' in sys.argv and int(sys.argv[sys.argv.index('--shard-index')+1])>=19:
        print('Quick-only remote boundary reached',flush=True)
        raise SystemExit(75)
    import torch
    if os.getenv('MILLE_SHARED') == '1':
        torch.cuda.set_per_process_memory_fraction(.07, 0)
    prior = mille_play.cf_audit.prior
    prior.load_runtime = patient_loader(prior.load_runtime)
    print('IPC deadlines', DEADLINES, 'pid',os.getpid(), 'CUDA stream priority',
          torch.cuda.current_stream().priority,'priority range',torch.cuda.Stream.priority_range(), flush=True)
    mille_play.main()


if __name__ == '__main__':
    main()
