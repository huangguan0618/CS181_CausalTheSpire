"""Acquire an idle 3090 once. Keep existing dispatch locks and PID across exec."""
import fcntl,os,sys,time
from pathlib import Path
from scripts.course.ours_launch_guard import smi

def main(index, command):
    if index not in ('0','1','2','3') or 'CUDA_VISIBLE_DEVICES' in os.environ:
        raise SystemExit('invalid physical device')
    if command[:3]!=[sys.executable,'-u','-m'] or command[3] not in ('scripts.course.r4_fit','scripts.course.p1_fit','scripts.course.next_play'):
        raise SystemExit('unexpected R4 job')
    uuid=smi('-i',index,'--query-gpu=uuid')
    with (Path.home()/f'.counterspire-{uuid}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i in range(2):
            if i:time.sleep(1)
            id_,model,used,util=map(str.strip,smi('-i',index,'--query-gpu=uuid,name,memory.used,utilization.gpu').split(','))
            if (id_!=uuid or model!='NVIDIA GeForce RTX 3090' or int(used)>768 or int(util)>5
                    or smi('-i',index,'--query-compute-apps=pid')):
                raise SystemExit(f'GPU {index} occupied or unavailable')
        os.set_inheritable(lock.fileno(),True)
        print('GPU',index,uuid,'pid',os.getpid(),'start on idle device, finish active job',flush=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
                 CUBLAS_WORKSPACE_CONFIG=':4096:8')
        os.execve(command[0],command,env)

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
