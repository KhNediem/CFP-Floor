"""S1, step 4: independent oracle - the most steps a tenant running exactly at peak speed can finish.

Written from the physics of Section II, not from the test: it imports nothing from the simulator or the test
(only the standard library), so it can serve as an independent reference for them.

Model (true times at the tenant, in ms):
  - A step is a forward pass (phi/3), a backward pass (2*phi/3) and an update (phi_U), in that order.
  - Steps run one after another: a forward pass starts only once the previous update has ended (A3).
  - Nothing starts before START reaches the tenant, and the last update must end by the time COMMIT leaves
    (A8).
  - The job has M labelled batches; each may be trained on at most E times (fact F). Batches can be used in
    any order.
  - The forward pass needs no labels. A step may be split into m micro-batches. With a normal teacher, the
    backward pass of any piece needs the complete labels of the batch. With a streaming teacher, the labels
    of batch b arrive in m pieces, and the backward pass of piece j needs only label piece j. The update
    needs all pieces.

Within one step, starting everything as early as possible is optimal: all forward pieces first (they need
nothing), then each backward piece as soon as both the processor and its labels are free, in label-arrival
order (the order of release times minimises the finish time of one machine with release times), then the
update. The tests check this rule against an enumeration of piece orders.

Across steps, the search is exact: it explores every number of uses of each batch, keeping for each the
earliest time at which that many uses can be finished. Finishing earlier never hurts what comes after
(every later operation only waits for max(previous end, label time)), so keeping the earliest time loses
nothing. The tests check it against a naive enumeration of every order of batches.
"""

from itertools import product


def step_end(t, pieces, phi, phi_U):
    """End of the update of one step whose forward pass may start at t.

    pieces: label arrival times the backward pieces wait for, one per micro-batch piece (a normal teacher
    gives m copies of the complete time; m = 1 is a plain step)."""
    m = len(pieces)
    tb = t + phi / 3.0                       # all forward pieces done
    for a in sorted(pieces):                 # backward pieces in label-arrival order
        tb = max(tb, a) + (2.0 * phi / 3.0) / m
    return tb + phi_U


def max_steps(start, commit, labels, E, phi, phi_U):
    """Largest number of steps a peak-speed tenant finishes between start and commit.

    labels: one entry per batch, each a tuple of label-piece arrival times (length m; length 1 for a plain
    tenant with a normal teacher). Returns 0 if not even one step fits."""
    M = len(labels)
    best_time = {tuple([0] * M): start}      # uses per batch -> earliest time the last update ends
    frontier = [tuple([0] * M)]
    best = 0
    while frontier:
        nxt = {}
        for state in frontier:
            t = best_time[state]
            for b in range(M):
                if state[b] >= E:
                    continue
                end = step_end(t, labels[b], phi, phi_U)
                if end > commit:
                    continue
                s = state[:b] + (state[b] + 1,) + state[b + 1:]
                if s not in nxt or end < nxt[s]:
                    nxt[s] = end
        for s, end in nxt.items():
            if s not in best_time or end < best_time[s]:
                best_time[s] = end
        frontier = list(nxt)
        if frontier:
            best = max(best, sum(frontier[0]))   # every state in one layer has the same number of steps
    return best


def max_steps_naive(start, commit, labels, E, phi, phi_U):
    """Same answer by enumerating every sequence of batches (no pruning). For tiny cases only."""
    M = len(labels)
    best = 0
    for n in range(1, E * M + 1):
        found = False
        for seq in product(range(M), repeat=n):
            if any(seq.count(b) > E for b in range(M)):
                continue
            t = start
            for b in seq:
                t = step_end(t, labels[b], phi, phi_U)
            if t <= commit:
                found = True
                break
        if found:
            best = n                         # no early stop: every length is tried
    return best
