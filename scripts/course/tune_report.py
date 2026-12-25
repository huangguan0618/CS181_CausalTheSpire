"""Recount terminal outcomes without importing the simulator or training code."""
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/course-tune'
OLD=ROOT/'results/course-expand'
TIE=('W','H','T','N')
DEV=list(range(820001,820065))
NEW=list(range(830001,830129))
OLD_SEEDS=list(range(820001,820129))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def chosen(counts):
    return max(TIE,key=lambda k:counts[k])


def win_data(root,arms,seeds):
    m=read(root/'manifest.json')
    assert m['seeds'][:len(seeds)]==seeds and m['width']==16
    assert m['character']=='IRONCLAD' and m['backend']=='SpireHost' and m['ascension']==10
    summary=read(root/'summary.json')
    data={}
    for arm in arms:
        a=root/arm
        h=read(a/'manifest.json')['sha256']
        if arm in ('R2','U','S'):
            assert h==digest(OLD/f'models/{arm}.pt')
        else:
            phase='p2' if arm=='F' else 'p1'
            receipt=read(OUT/phase/f'{arm}-checkpoint.json')
            assert receipt['sha256']==h and receipt['parent_sha256']==digest(OLD/'models/R2.pt')
        assert h==summary['checkpoints_sha256'][arm]
        rr={}
        for start in range(0,len(seeds),16):
            group=seeds[start:start+16]
            batch=read(a/f'{group[0]}.json')
            assert sorted(map(int,batch))==group
            for i in group:
                rec=batch[str(i)]
                assert str(rec['seed'])==str(i) and rec['cap_timeout'] is False
                assert type(rec['win']) is bool and i not in rr
                rr[i]=int(rec['win'])
        data[arm]=np.array([rr[i] for i in seeds])
        assert int(data[arm].sum())==summary['arms'][arm]['wins']
    return data


def pair(a,b):
    d=np.asarray(a,dtype=int)-np.asarray(b,dtype=int)
    if len(d)==0 or not np.isin(d,[-1,0,1]).all():
        raise ValueError('Invalid paired outcomes')
    w=int((d>0).sum())
    l=int((d<0).sum())
    n=w+l
    p=min(1.,sum(math.comb(n,i) for i in range(min(w,l)+1))*2/(2**n))
    vals,counts=np.unique(d,return_counts=True)
    samples=np.random.default_rng(42).multinomial(len(d),counts/len(d),size=10000)@vals
    ci=None if len(vals)==1 else (np.percentile(samples,[2.5,97.5])*100/len(d)).tolist()
    return dict(gained=w,lost=l,net=w-l,pp=float(100*d.mean()),ci95_pp=ci,p=p)


def holm(ps):
    value=0.
    adj={}
    for i,k in enumerate(sorted(ps,key=ps.get)):
        value=max(value,min(1.,(len(ps)-i)*ps[k]))
        adj[k]=value
    return adj


def table(root,arms,seeds,label):
    data=win_data(root,arms,seeds)
    report=read(root/'summary.json')
    with (OUT/f'{label}-games.csv').open('w') as h:
        w=csv.writer(h)
        w.writerow(['seed',*arms])
        w.writerows(zip(seeds,*data.values(),strict=True))
    cs={}
    for k,r in report['paired'].items():
        a,b=k.split('-')
        c=pair(data[a],data[b])
        assert (c['gained'],c['lost'])==(r['primary_only_wins'],r['control_only_wins'])
        assert abs(c['p']-r['mcnemar_exact_two_sided_p'])<1e-10
        if c['ci95_pp'] is not None:
            np.testing.assert_allclose(c['ci95_pp'],100*np.array(r['win_rate_difference_ci_95_percentile']))
        cs[k]=c
    return data,dict(n=len(seeds),wins={k:int(v.sum()) for k,v in data.items()},contrasts=cs)


def verify():
    dev=OUT/'play/dev'
    confirm=OUT/'play/confirm'
    d,first=table(dev,['S',*TIE],DEV,'dev')
    old=win_data(OLD/'play',['R2','U','S'],OLD_SEEDS)
    assert np.array_equal(old['S'][:64],d['S'])
    finalist=chosen(first['wins'])
    pick=read(dev/'selection.json')
    assert pick['selected']==finalist
    test,final=table(confirm,['R2','U','S',finalist,'F'],NEW,'confirm')
    assert pick['selected_sha256']==read(confirm/finalist/'manifest.json')['sha256']
    assert len(final['contrasts'])==10
    main=[f'{finalist}-S','F-S']
    final['holm_primary']=holm({k:final['contrasts'][k]['p'] for k in main})
    combined={k:np.r_[old[k],test[k]] for k in old}
    pooled=dict(n=256,wins={k:int(v.sum()) for k,v in combined.items()},
                contrasts={'S-'+k:pair(combined['S'],combined[k]) for k in ('R2','U')})
    result=dict(development=first,selected=finalist,confirmation=final,context_only=pooled)
    (OUT/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    r=verify()
    print(r['selected'],r['development']['wins'],r['confirmation']['wins'],r['context_only'])
