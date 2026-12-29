"""Independent dispatch and state-machine repair controls."""

_ASSIGN = '''def dsp_assign(workers, jobs, now):
    left = [w[2] for w in workers]
    result = []
    for job in sorted(jobs, key=lambda j: (-j[3], j[4])):
        ident, skill, units, priority, deadline = job
        choices = [i for i in range(len(workers)) if workers[i][1] == skill and left[i] >= units]
        if deadline >= now and choices:
            i = min(choices, key=lambda k: (left[k] - units, k))
            left[i] -= units
            result.append([ident, workers[i][0]])
    return result
'''

_LEASES = '''def dsp_leases(events, now):
    leases = {}
    for time, action, key, owner, ttl in events:
        leases = {k: v for k, v in leases.items() if v[1] > time}
        if action == 'acquire' and key not in leases and ttl > 0:
            leases[key] = (owner, time + ttl)
        elif action == 'renew' and key in leases and leases[key][0] == owner and ttl > 0:
            leases[key] = (owner, time + ttl)
        elif action == 'release' and key in leases and leases[key][0] == owner:
            leases = {k: v for k, v in leases.items() if k != key}
    return [[k, leases[k][0], leases[k][1]] for k in sorted(leases) if leases[k][1] > now]
'''

_ROUTES = '''def dsp_routes(routes, requests):
    left = [r[3] for r in routes]
    result = []
    for ident, zone, units, max_cost in requests:
        choices = [i for i in range(len(routes)) if routes[i][4] and routes[i][1] == zone and routes[i][2] <= max_cost and left[i] >= units]
        if choices:
            i = min(choices, key=lambda k: (routes[k][2], -left[k], k))
            left[i] -= units
            result.append([ident, routes[i][0]])
    return result
'''

_RETRY = '''def dsp_retry(tasks, now, limit):
    ready = []
    for ident, attempts, last, base, deadline, cancelled in tasks:
        due = last + base * 2 ** attempts
        if not cancelled and attempts < limit and due <= now and due <= deadline:
            ready.append((due, deadline, ident))
    ready.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in ready]
'''

_BATCHES = '''def dsp_batches(items, capacity, max_count):
    batches = []
    current = []
    total = 0
    group = None
    for ident, item_group, size in items:
        if size > capacity:
            continue
        if current and (item_group != group or total + size > capacity or len(current) >= max_count):
            batches.append(current)
            current = []
            total = 0
        current.append(ident)
        total += size
        group = item_group
    if current:
        batches.append(current)
    return batches
'''

_PREEMPT = '''def dsp_preempt(running, arrivals, capacity):
    active = [list(job) for job in running]
    removed = []
    rejected = []
    for job in arrivals:
        free = capacity - sum(x[2] for x in active)
        choices = sorted((i for i in range(len(active)) if active[i][1] < job[1]), key=lambda i: (active[i][1], -i))
        if free + sum(active[i][2] for i in choices) < job[2]:
            rejected.append(job[0])
            continue
        victims = []
        for i in choices:
            if free >= job[2]:
                break
            free += active[i][2]
            victims.append(i)
            removed.append(active[i][0])
        active = [x for i, x in enumerate(active) if i not in victims]
        active.append(list(job))
    return [[x[0] for x in active], removed, rejected]
'''

PROBLEMS = (
    ('dsp_assign',
     'dsp_assign(workers, jobs, now): workers are [id, skill, capacity], jobs are [id, skill, units, priority, deadline]. Process jobs by descending priority then ascending deadline then original order. A job is eligible when deadline >= now; assign it wholly to a matching worker with enough remaining capacity, choosing least remaining capacity after assignment then worker input order. Return [job id, worker id] pairs in processing order; skip unassigned jobs. IDs are unique, units positive, capacities nonnegative. Do not modify inputs.',
     _ASSIGN, _ASSIGN.replace('-j[3], j[4]', 'j[3], j[4]'),
     (([[['a','x',5],['b','x',3],['c','y',4]],[['j','x',2,4,8],['k','x',3,4,7],['z','y',4,2,9],['late','x',1,9,2]],3], [['k','b'],['j','a'],['z','c']]),
      ([[['a','x',2]],[['p','x',3,2,9],['q','x',2,1,9]],0], [['q','a']]),
      ([[['a','x',4]],[['p','y',1,2,3],['q','x',1,1,3]],3], [['q','a']]),
      ([[],[['p','x',1,1,3]],0], [])),
     (([[['a','x',4],['b','x',4]],[['p','x',2,1,5],['q','x',2,1,5],['r','x',2,1,5]],5], [['p','a'],['q','a'],['r','b']]),
      ([[['a','x',2]],[['p','x',2,1,2]],2], [['p','a']]),
      ([[['a','y',3]],[['p','y',1,1,1],['q','y',2,2,2]],1], [['q','a'],['p','a']])),
     _ASSIGN.replace('left[k] - units, k', 'left[k] - units, -k')),
    ('dsp_leases',
     'dsp_leases(events, now): events [time, action, key, owner, ttl] arrive in nondecreasing time order. Before each event expire leases with expiry <= event time. acquire creates a lease only when key is free and ttl > 0; renew extends only an existing same-owner lease when ttl > 0; release removes only an existing same-owner lease. New expiry is event time + ttl. After events expire at now. Return active [key, owner, expiry] sorted by key. now is at least the last event time. Do not modify inputs.',
     _LEASES, _LEASES.replace("action == 'renew' and key in leases and leases[key][0] == owner", "action == 'renew' and key in leases"),
     (([[[0,'acquire','x','a',5],[2,'renew','x','b',5],[3,'acquire','y','b',4],[4,'renew','x','a',3],[6,'release','y','a',0]],6], [['x','a',7],['y','b',7]]),
      ([[[0,'acquire','x','a',4],[1,'release','x','a',0]],1], []),
      ([[[0,'acquire','x','a',0],[1,'acquire','x','b',3]],1], [['x','b',4]]),
      ([[[0,'acquire','z','a',2],[1,'renew','z','a',4],[2,'renew','z','b',9]],5], [])),
     (([[[0,'acquire','x','a',2],[2,'renew','x','a',4],[2,'acquire','x','b',3],[3,'release','x','a',0]],4], [['x','b',5]]),
      ([[[1,'acquire','k','a',2]],3], []),
      ([[[0,'acquire','b','a',9],[0,'acquire','a','b',9]],1], [['a','b',9],['b','a',9]])),
     _LEASES.replace('v[1] > time', 'v[1] >= time')),
    ('dsp_routes',
     'dsp_routes(routes, requests): routes are [id, zone, cost, capacity, online], requests [id, zone, units, max_cost]. Process requests in input order. Choose an online matching zone route with sufficient remaining capacity and cost <= max_cost, minimizing cost then maximizing remaining capacity before allocation then input order. Allocate wholly and return [request id, route id] for successful requests only. IDs are unique and units positive. Do not modify inputs.',
     _ROUTES, _ROUTES.replace('routes[i][4] and ', ''),
     (([[['a','w',2,5,True],['b','w',2,3,True],['c','w',1,8,False],['d','e',1,4,True]],[['u','w',2,2],['v','w',3,2],['w','e',4,1]]], [['u','a'],['v','a'],['w','d']]),
      ([[['a','x',3,2,True]],[['u','x',3,4],['v','x',2,3]]], [['v','a']]),
      ([[['a','x',1,4,False]],[['u','x',1,1]]], []),
      ([[],[['u','x',1,2]]], [])),
     (([[['a','w',2,3,True],['b','w',2,5,True]],[['u','w',2,2],['v','w',3,2]]], [['u','b'],['v','a']]),
      ([[['a','x',1,2,True]],[['u','y',1,2]]], []),
      ([[['a','x',2,2,True]],[['u','x',1,1],['v','x',2,2]]], [['v','a']])),
     _ROUTES.replace('routes[k][2], -left[k], k', 'routes[k][2], k')),
    ('dsp_retry',
     'dsp_retry(tasks, now, limit): tasks [id, attempts, last, base, deadline, cancelled] are in input order; attempts and base are nonnegative integers. Due time is last + base * 2**attempts. Keep noncancelled tasks with attempts < limit and due <= now and due <= deadline. Return their ids sorted by due, then deadline, then original order. Do not modify inputs.',
     _RETRY, _RETRY.replace('not cancelled and ', ''),
     (([[['a',1,0,2,8,False],['b',0,2,2,6,False],['c',2,0,2,7,False],['d',0,0,1,9,True],['e',3,0,1,9,False]],4,3], ['b','a']),
      ([[['a',0,0,2,5,False]],1,1], []),
      ([[['a',1,1,2,8,False]],5,2], ['a']),
      ([[],0,0], [])),
     (([[['a',0,0,4,4,False],['b',1,0,2,3,False],['c',2,0,1,6,False]],4,3], ['a','c']),
      ([[['a',0,0,1,1,False]],1,0], []),
      ([[['a',0,0,1,1,True],['b',0,0,1,1,False]],1,1], ['b'])),
     _RETRY.replace(' and due <= deadline', '')),
    ('dsp_batches',
     'dsp_batches(items, capacity, max_count): items [id, group, size] in input order have positive sizes; capacity and max_count are positive. Form consecutive batches; start a new batch before an item if group differs from current batch, size sum would exceed capacity, or count would exceed max_count. An item larger than capacity is skipped and does not close the current batch. Return lists of item ids, omitting empty batches. Do not modify inputs.',
     _BATCHES, _BATCHES.replace('total + size > capacity', 'total + size >= capacity'),
     (([[['a','x',2],['b','x',2],['c','x',3],['d','y',1],['e','y',1]],4,2], [['a','b'],['c'],['d','e']]),
      ([[['a','x',1],['b','x',1],['c','x',1]],9,2], [['a','b'],['c']]),
      ([[['a','x',4],['b','y',4]],4,3], [['a'],['b']]),
      ([[],4,2], [])),
     (([[['a','x',2],['huge','y',9],['b','x',2],['c','x',1]],4,3], [['a','b'],['c']]),
      ([[['a','x',5],['b','x',1]],4,2], [['b']]),
      ([[['a','x',1],['b','y',1]],4,2], [['a'],['b']])),
     _BATCHES.replace('if size > capacity:\n            continue', 'if size > capacity:\n            if current:\n                batches.append(current)\n                current = []\n                total = 0\n            continue')),
    ('dsp_preempt',
     'dsp_preempt(running, arrivals, capacity): running and arrivals are [id, priority, units], in their given order; IDs are unique, units positive, and initial running fits capacity. Process arrivals in order. Admit directly if it fits. Otherwise consider currently running jobs of strictly lower priority, ordered by ascending priority then reverse current running order; remove the shortest prefix that makes enough space only if the whole eligible set suffices, otherwise remove none and reject the arrival. Append admitted arrivals to running. Return [remaining ids in current order, preempted ids in removal order, rejected ids in arrival order]. Do not modify inputs.',
     _PREEMPT, _PREEMPT.replace('active[i][1] < job[1]', 'active[i][1] <= job[1]'),
     (([[['a',1,2],['b',2,2]],[['c',3,2],['d',1,3],['e',4,2]],4], [['c','e'],['a','b'],['d']]),
      ([[['a',2,2]],[['b',2,2]],2], [['a'],[],['b']]),
      ([[],[['a',1,2],['b',2,1]],3], [['a','b'],[],[]]),
      ([[['a',1,2]],[['b',2,3]],2], [['a'],[],['b']])),
     (([[['a',1,2],['b',1,2],['c',2,1]],[['d',3,2],['e',2,4]],5], [['a','c','d'],['b'],['e']]),
      ([[['a',1,1],['b',2,1]],[['c',3,2]],2], [['c'],['a','b'],[]]),
      ([[],[['a',1,4]],3], [[],[],['a']])),
     _PREEMPT.replace('active[i][1], -i', 'active[i][1], i')),
)
