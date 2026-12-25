"""Replay verified action prefixes on isolated hosts, then batch student suffixes."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from counterspire.distill import stages, vector
from scripts.course.branch_batch import Branch, rollout


def paired_batch(rt, nodes, natural, *, student_sha, teacher_sha, out, limit=10000,
                 verify_scalar=True, capture=None, control=False, replay=None):
    """Inputs come from one frozen policy's verified collection, never FP16 guesses.

    Natural outcomes are indexed by intervention ID and bound to that policy.
    Replay hashes check observation parity, not equality of hidden states.
    """
    nodes = tuple(nodes)
    if not 1 <= len(nodes) <= 64 or len({n['id'] for n in nodes}) != len(nodes):
        raise ValueError('invalid branch group')
    if rt.provenance['student_sha256'] != student_sha or rt.provenance['teacher_sha256'] != teacher_sha:
        raise ValueError('wrong runtime checkpoints')
    for n in nodes:
        r = natural[n['id']]
        if (r['student_sha256'] != student_sha or str(r['seed']) != str(n['seed'])
                or r.get('id') != n['id'] or r.get('provenance') != rt.provenance
                or r.get('character') != rt.character or r.get('ascension') != rt.ascension
                or r['win'] is not n.get('student_win')
                or r['cap_timeout'] is not False or type(r['win']) is not bool
                or len(n['prefix']) != n['step'] or n['student_action'] == n['teacher_action']):
            raise ValueError('unverified natural branch')
    replay_nodes = nodes + nodes[:1] if control else nodes
    with vector.lanes(rt, len(replay_nodes), out) as workers, ExitStack() as stack:
        contexts = [stages.replay(worker, node) for worker,node in zip(workers,replay_nodes,strict=True)]
        # Independent stacks avoid concurrent mutation of ExitStack.
        owners = [stack.enter_context(ExitStack()) for _ in replay_nodes]
        with ThreadPoolExecutor(max_workers=len(nodes)) as executor:
            games = list(executor.map(lambda x: x[0].enter_context(x[1]), zip(owners,contexts)))
        branches = []
        for i,(n,game) in enumerate(zip(replay_nodes,games,strict=True)):
            s,t = (stages._score(game,p) for p in (rt.student,rt.teacher))
            if ([x is None for x in s] != [x is None for x in t]
                    or stages._greedy(s) != n['student_action']
                    or stages._greedy(t) != n['teacher_action']):
                raise ValueError('intervention action/support mismatch')
            if i == len(nodes):
                branches.append(Branch('control',game,n['student_action'],n['replay_hashes'][-1]))
            else:
                if capture is not None:
                    capture(n,game.sample(rt.student))
                branches.append(Branch(n['id'],game,n['teacher_action'],n['replay_hashes'][-1]))
        results = rollout(branches,rt.student,limit=limit,verify_scalar=verify_scalar,replay=replay,
                          control_prefix=nodes[0]['prefix'] if control else None)
        if control:
            check = results.pop('control')
            ref = natural[nodes[0]['id']]
            if ('action_hash' in ref and (ref['action_hash'] != check['action_hash']
                    or ref['terminal_hash'] != check['fingerprint'])):
                raise RuntimeError('student action trace or terminal drift')
            if (check['win'] is not ref['win'] or check['floor'] != ref['floor']
                    or check['decisions'] + nodes[0]['step'] != ref['decisions']):
                raise RuntimeError('student control drift')
    for n in nodes:
        row = results[n['id']]
        win = natural[n['id']]['win']
        row.update(student_sha256=student_sha,teacher_sha256=teacher_sha,step=n['step'],
                   student_action=n['student_action'],natural_win=win,
                   delta=None if row['win'] is None else int(row['win'])-int(win))
    return results
