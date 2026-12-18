----------------------------- MODULE nvme_queue -----------------------------
(***************************************************************************)
(* The queue protocol of include/xmem/nvme/nvme.cuh: lanes claim a ring    *)
(* position, write and publish its entry, and wait for the completion      *)
(* (nvme_take, or nvme_result for a command nobody takes); a controller    *)
(* fetches published entries in order and completes them in any order.     *)
(*                                                                         *)
(* Left out: data bytes, PRPs, fences and doorbell MMIO. Memory is         *)
(* sequentially consistent: every load and store is one atomic step, and   *)
(* the controller sees a store as soon as it is made.                      *)
(*                                                                         *)
(* Generations are plain naturals. Nothing wraps: each lane sends K        *)
(* commands, so ticket never passes N and no state constraint is needed.   *)
(*                                                                         *)
(* A command's status is its ring position: a tag no other command has.    *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, TLC

CONSTANTS QD,             \* ring entries
          Lanes,          \* set of positive integers, one per sending lane
          K,              \* commands each lane sends, one after another
          ALLOW_TIMEOUT,  \* TRUE: a waiting lane's deadline may pass at any time
          CQ_DOORBELL     \* TRUE: the controller holds completions while QD - 1 are
                          \* past the head doorbell; FALSE: it ignores the doorbell

ASSUME /\ QD \in Nat /\ QD >= 2
       /\ K \in Nat
       /\ IsFiniteSet(Lanes) /\ Lanes \subseteq Nat \ {0}   \* 0 is the controller
       /\ ALLOW_TIMEOUT \in BOOLEAN /\ CQ_DOORBELL \in BOOLEAN

IDS       == QD - 1
IN_FLIGHT == 1
NO_TAKER  == 2
DONE      == 4
NO_POS    == -1

N     == Cardinality(Lanes) * K   \* commands in a run
Pos   == 0 .. N - 1               \* ring positions (ticket values)
Ids   == 0 .. IDS - 1
Slots == 0 .. QD - 1

HasInFlight(x) == x % 2 = 1
HasNoTaker(x)  == (x \div 2) % 2 = 1

NoCqe == [id |-> 0, st |-> 0, ph |-> 0]

\* cmd[p], the progress of the command at position p (bookkeeping only, except
\* that "fetched" is also the controller's memory of what it has to complete):
\*   none     no id yet (not claimed, waiting for its id, or given up in claim)
\*   held     nvme_claim returned p
\*   written  entry and ready word written
\*   unsent   nvme_submit gave up: the entry stays unpublished for ever
\*   fetched  the controller read the entry
\*   posted   its completion is in the CQ
\*   reaped   the reaper marked done[id]
\*   freed    free[id] moved on
CmdStates == {"none", "held", "written", "unsent", "fetched", "posted", "reaped", "freed"}
Holding   == {"held", "written", "unsent", "fetched", "posted", "reaped"}   \* owns its id

(* --algorithm nvme_queue {

variables
    ticket = 0, tail = 0,
    ready = [i \in Slots |-> 0],
    sq = [i \in Slots |-> NO_POS],        \* the position whose entry the slot holds
    sq_lock = FALSE, cq_lock = FALSE,
    done = [i \in Ids |-> 0],
    free = [i \in Ids |-> 0],
    status = [i \in Ids |-> NO_POS],
    result = [i \in Ids |-> 0],           \* the lane whose notify word gets the status
    notify = [l \in Lanes |-> 0],         \* a lane's notify word: status + 1
    cq_head = 0,
    cq = [i \in Slots |-> NoCqe],
    dead = FALSE,
    sq_head = 0, cq_tail = 0,             \* controller: entries fetched, completions posted
    cmd = [p \in Pos |-> "none"],
    cq_seen = 0,                          \* bookkeeping: completions a reaper has read
    bad_cqe = FALSE;                      \* bookkeeping: a reaper met an id not in flight

define {
    \* nvme_publish's scan: the first position from t whose entry is not written.
    \* Taken in one step: a written entry stays written until it is fetched
    \* (EntryIntact), so the scan sees what a snapshot at its last load sees.
    Scan(t) == CHOOSE u \in t .. t + QD :
                   /\ \A x \in t .. u - 1 : ready[x % QD] = x + 1
                   /\ ready[u % QD] # u + 1
    CqAt(x)     == cq[x % QD]
    OldPhase(x) == (x \div QD) % 2        \* phase left at position x by the previous pass
}

\* One lane: K times nvme_claim, nvme_submit, then nvme_take or nvme_result.
\* want says which of the three waits runs; all three share the try-reap code.
fair process (lane \in Lanes)
variables k = 0, nt = FALSE, pos = NO_POS, want = "claim",
          h = 0, n = 0, d = 0, e = NoCqe;
{
top:    while (k < K) {
            k := k + 1;
            notify[self] := 0;                       \* the caller zeroes its word first
            if (dead) { goto top }                   \* nvme_claim: NO_POS, so NOT_SENT
            else { with (b \in BOOLEAN) { nt := b } };
c_tick:     pos := ticket;
            ticket := ticket + 1;
            want := "claim";
\* The condition each wait loop checks.
w_wait:     if (want = "claim") {
                if (free[pos % IDS] = pos \div IDS) {
                    cmd[pos] := "held";
                    goto s_mark;
                }
            } else if (want = "take") {
                \* done, status and free in one step: status[id] and done[id] do not
                \* change between the mark and the free (IdExclusive)
                if (done[pos % IDS] = DONE * (pos \div IDS + 1)) {
                    assert status[pos % IDS] = pos;          \* its own command's status
                    free[pos % IDS] := pos \div IDS + 1;
                    cmd[pos] := "freed";
                    pos := NO_POS;
                    nt := FALSE;
                    want := "claim";
                    goto top;
                }
            } else {
                if (notify[self] # 0) {
                    assert notify[self] = pos + 1;           \* its own command's status
                    pos := NO_POS;
                    nt := FALSE;
                    want := "claim";
                    goto top;
                }
            };
\* The deadline check, then nvme_try_reap.
r_try:      either {
                \* timed_out; nvme_claim also gives up on a dead queue. A claim that
                \* gives up keeps cmd "none": its entry is never written.
                await ALLOW_TIMEOUT \/ (want = "claim" /\ dead);
                dead := TRUE;
                pos := NO_POS;
                nt := FALSE;
                want := "claim";
                goto top;
            } or {
                await ~(want = "claim" /\ dead);
                if (cq_lock) { goto w_wait }                 \* back off, check again
                else { cq_lock := TRUE; h := cq_head; n := 0 }
            };
\* nvme_reap, holding cq_lock.
r_loop:     if (n = QD - 1) { goto r_end }
            else {
                \* the phase bit tells new from old exactly
                assert (CqAt(h).ph # OldPhase(h)) <=> (h < cq_tail);
                if (CqAt(h).ph = OldPhase(h)) { goto r_end }
                else {
                    e := CqAt(h);
                    d := done[CqAt(h).id];
                    cq_seen := h + 1;
                    if (~HasInFlight(done[CqAt(h).id])) {
                        dead := TRUE;
                        bad_cqe := TRUE;
                        goto r_end;
                    }
                }
            };
r_stat:     if (HasNoTaker(d)) { notify[result[e.id]] := e.st + 1 }
            else { status[e.id] := e.st };
r_mark:     done[e.id] := (d \div DONE + 1) * DONE;          \* (d | IN_FLIGHT | NO_TAKER) + 1
            cmd[e.st] := "reaped";
            if (~HasNoTaker(d)) {
                h := h + 1;
                n := n + 1;
                d := 0;
                e := NoCqe;
                goto r_loop;
            };
r_free:     free[e.id] := free[e.id] + 1;
            cmd[e.st] := "freed";
            h := h + 1;
            n := n + 1;
            d := 0;
            e := NoCqe;
            goto r_loop;
\* The head (and its doorbell) and the unlock in one step: only a lock holder
\* and the controller read the head, and neither can tell the two apart.
r_end:      if (n > 0) { cq_head := h };
            cq_lock := FALSE;
            h := 0;
            n := 0;
            d := 0;
            e := NoCqe;
            goto w_wait;
\* nvme_submit.
s_mark:     if (nt) { result[pos % IDS] := self };
            done[pos % IDS] := DONE * (pos \div IDS) + IN_FLIGHT + (IF nt THEN NO_TAKER ELSE 0);
s_entry:    sq[pos % QD] := pos;
            ready[pos % QD] := pos + 1;
            cmd[pos] := "written";
s_wait:     if (tail > pos) {
                want := IF nt THEN "result" ELSE "take";
                goto w_wait;
            };
s_lock:     if (sq_lock) { goto s_wait }
            else { sq_lock := TRUE };
\* nvme_publish, holding sq_lock.
p_dead:     if (dead) { goto s_give };
p_pub:      tail := Scan(tail);
\* Still unpublished: give up if the queue is dead or the deadline passed.
s_give:     if (tail <= pos) {
                either {
                    await dead \/ ALLOW_TIMEOUT;
                    dead := TRUE;
                    cmd[pos] := "unsent";
                    pos := NO_POS;
                } or {
                    await ~dead;
                }
            };
s_unlk:     sq_lock := FALSE;
            if (pos = NO_POS) { nt := FALSE; goto top }
            else { goto s_wait };
        }
}

\* The controller: fetch the next published entry, or complete any fetched one.
fair process (ctrl = 0)
{
ctl:    while (TRUE) {
            either {
                await sq_head < tail;
                cmd[sq[sq_head % QD]] := "fetched";
                sq_head := sq_head + 1;
            } or {
                with (p \in {x \in Pos : cmd[x] = "fetched"}) {
                    await ~CQ_DOORBELL \/ cq_tail - cq_head < QD - 1;
                    cq[cq_tail % QD] := [id |-> p % IDS, st |-> p,
                                         ph |-> 1 - ((cq_tail \div QD) % 2)];
                    cq_tail := cq_tail + 1;
                    cmd[p] := "posted";
                }
            } or {
                \* idle once every lane is finished, so the end is not a deadlock
                await \A l \in Lanes : pc[l] = "Done";
            }
        }
}

} *)
\* BEGIN TRANSLATION
VARIABLES ticket, tail, ready, sq, sq_lock, cq_lock, done, free, status, 
          result, notify, cq_head, cq, dead, sq_head, cq_tail, cmd, cq_seen, 
          bad_cqe, pc

(* define statement *)
Scan(t) == CHOOSE u \in t .. t + QD :
               /\ \A x \in t .. u - 1 : ready[x % QD] = x + 1
               /\ ready[u % QD] # u + 1
CqAt(x)     == cq[x % QD]
OldPhase(x) == (x \div QD) % 2

VARIABLES k, nt, pos, want, h, n, d, e

vars == << ticket, tail, ready, sq, sq_lock, cq_lock, done, free, status, 
           result, notify, cq_head, cq, dead, sq_head, cq_tail, cmd, cq_seen, 
           bad_cqe, pc, k, nt, pos, want, h, n, d, e >>

ProcSet == (Lanes) \cup {0}

Init == (* Global variables *)
        /\ ticket = 0
        /\ tail = 0
        /\ ready = [i \in Slots |-> 0]
        /\ sq = [i \in Slots |-> NO_POS]
        /\ sq_lock = FALSE
        /\ cq_lock = FALSE
        /\ done = [i \in Ids |-> 0]
        /\ free = [i \in Ids |-> 0]
        /\ status = [i \in Ids |-> NO_POS]
        /\ result = [i \in Ids |-> 0]
        /\ notify = [l \in Lanes |-> 0]
        /\ cq_head = 0
        /\ cq = [i \in Slots |-> NoCqe]
        /\ dead = FALSE
        /\ sq_head = 0
        /\ cq_tail = 0
        /\ cmd = [p \in Pos |-> "none"]
        /\ cq_seen = 0
        /\ bad_cqe = FALSE
        (* Process lane *)
        /\ k = [self \in Lanes |-> 0]
        /\ nt = [self \in Lanes |-> FALSE]
        /\ pos = [self \in Lanes |-> NO_POS]
        /\ want = [self \in Lanes |-> "claim"]
        /\ h = [self \in Lanes |-> 0]
        /\ n = [self \in Lanes |-> 0]
        /\ d = [self \in Lanes |-> 0]
        /\ e = [self \in Lanes |-> NoCqe]
        /\ pc = [self \in ProcSet |-> CASE self \in Lanes -> "top"
                                        [] self = 0 -> "ctl"]

top(self) == /\ pc[self] = "top"
             /\ IF k[self] < K
                   THEN /\ k' = [k EXCEPT ![self] = k[self] + 1]
                        /\ notify' = [notify EXCEPT ![self] = 0]
                        /\ IF dead
                              THEN /\ pc' = [pc EXCEPT ![self] = "top"]
                                   /\ nt' = nt
                              ELSE /\ \E b \in BOOLEAN:
                                        nt' = [nt EXCEPT ![self] = b]
                                   /\ pc' = [pc EXCEPT ![self] = "c_tick"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "Done"]
                        /\ UNCHANGED << notify, k, nt >>
             /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, done, 
                             free, status, result, cq_head, cq, dead, sq_head, 
                             cq_tail, cmd, cq_seen, bad_cqe, pos, want, h, n, 
                             d, e >>

c_tick(self) == /\ pc[self] = "c_tick"
                /\ pos' = [pos EXCEPT ![self] = ticket]
                /\ ticket' = ticket + 1
                /\ want' = [want EXCEPT ![self] = "claim"]
                /\ pc' = [pc EXCEPT ![self] = "w_wait"]
                /\ UNCHANGED << tail, ready, sq, sq_lock, cq_lock, done, free, 
                                status, result, notify, cq_head, cq, dead, 
                                sq_head, cq_tail, cmd, cq_seen, bad_cqe, k, nt, 
                                h, n, d, e >>

w_wait(self) == /\ pc[self] = "w_wait"
                /\ IF want[self] = "claim"
                      THEN /\ IF free[pos[self] % IDS] = pos[self] \div IDS
                                 THEN /\ cmd' = [cmd EXCEPT ![pos[self]] = "held"]
                                      /\ pc' = [pc EXCEPT ![self] = "s_mark"]
                                 ELSE /\ pc' = [pc EXCEPT ![self] = "r_try"]
                                      /\ cmd' = cmd
                           /\ UNCHANGED << free, nt, pos, want >>
                      ELSE /\ IF want[self] = "take"
                                 THEN /\ IF done[pos[self] % IDS] = DONE * (pos[self] \div IDS + 1)
                                            THEN /\ Assert(status[pos[self] % IDS] = pos[self], 
                                                           "Failure of assertion at line 115, column 21.")
                                                 /\ free' = [free EXCEPT ![pos[self] % IDS] = pos[self] \div IDS + 1]
                                                 /\ cmd' = [cmd EXCEPT ![pos[self]] = "freed"]
                                                 /\ pos' = [pos EXCEPT ![self] = NO_POS]
                                                 /\ nt' = [nt EXCEPT ![self] = FALSE]
                                                 /\ want' = [want EXCEPT ![self] = "claim"]
                                                 /\ pc' = [pc EXCEPT ![self] = "top"]
                                            ELSE /\ pc' = [pc EXCEPT ![self] = "r_try"]
                                                 /\ UNCHANGED << free, cmd, nt, 
                                                                 pos, want >>
                                 ELSE /\ IF notify[self] # 0
                                            THEN /\ Assert(notify[self] = pos[self] + 1, 
                                                           "Failure of assertion at line 125, column 21.")
                                                 /\ pos' = [pos EXCEPT ![self] = NO_POS]
                                                 /\ nt' = [nt EXCEPT ![self] = FALSE]
                                                 /\ want' = [want EXCEPT ![self] = "claim"]
                                                 /\ pc' = [pc EXCEPT ![self] = "top"]
                                            ELSE /\ pc' = [pc EXCEPT ![self] = "r_try"]
                                                 /\ UNCHANGED << nt, pos, want >>
                                      /\ UNCHANGED << free, cmd >>
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                done, status, result, notify, cq_head, cq, 
                                dead, sq_head, cq_tail, cq_seen, bad_cqe, k, h, 
                                n, d, e >>

r_try(self) == /\ pc[self] = "r_try"
               /\ \/ /\ ALLOW_TIMEOUT \/ (want[self] = "claim" /\ dead)
                     /\ dead' = TRUE
                     /\ pos' = [pos EXCEPT ![self] = NO_POS]
                     /\ nt' = [nt EXCEPT ![self] = FALSE]
                     /\ want' = [want EXCEPT ![self] = "claim"]
                     /\ pc' = [pc EXCEPT ![self] = "top"]
                     /\ UNCHANGED <<cq_lock, h, n>>
                  \/ /\ ~(want[self] = "claim" /\ dead)
                     /\ IF cq_lock
                           THEN /\ pc' = [pc EXCEPT ![self] = "w_wait"]
                                /\ UNCHANGED << cq_lock, h, n >>
                           ELSE /\ cq_lock' = TRUE
                                /\ h' = [h EXCEPT ![self] = cq_head]
                                /\ n' = [n EXCEPT ![self] = 0]
                                /\ pc' = [pc EXCEPT ![self] = "r_loop"]
                     /\ UNCHANGED <<dead, nt, pos, want>>
               /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, done, free, 
                               status, result, notify, cq_head, cq, sq_head, 
                               cq_tail, cmd, cq_seen, bad_cqe, k, d, e >>

r_loop(self) == /\ pc[self] = "r_loop"
                /\ IF n[self] = QD - 1
                      THEN /\ pc' = [pc EXCEPT ![self] = "r_end"]
                           /\ UNCHANGED << dead, cq_seen, bad_cqe, d, e >>
                      ELSE /\ Assert((CqAt(h[self]).ph # OldPhase(h[self])) <=> (h[self] < cq_tail), 
                                     "Failure of assertion at line 151, column 17.")
                           /\ IF CqAt(h[self]).ph = OldPhase(h[self])
                                 THEN /\ pc' = [pc EXCEPT ![self] = "r_end"]
                                      /\ UNCHANGED << dead, cq_seen, bad_cqe, 
                                                      d, e >>
                                 ELSE /\ e' = [e EXCEPT ![self] = CqAt(h[self])]
                                      /\ d' = [d EXCEPT ![self] = done[CqAt(h[self]).id]]
                                      /\ cq_seen' = h[self] + 1
                                      /\ IF ~HasInFlight(done[CqAt(h[self]).id])
                                            THEN /\ dead' = TRUE
                                                 /\ bad_cqe' = TRUE
                                                 /\ pc' = [pc EXCEPT ![self] = "r_end"]
                                            ELSE /\ pc' = [pc EXCEPT ![self] = "r_stat"]
                                                 /\ UNCHANGED << dead, bad_cqe >>
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                done, free, status, result, notify, cq_head, 
                                cq, sq_head, cq_tail, cmd, k, nt, pos, want, h, 
                                n >>

r_stat(self) == /\ pc[self] = "r_stat"
                /\ IF HasNoTaker(d[self])
                      THEN /\ notify' = [notify EXCEPT ![result[e[self].id]] = e[self].st + 1]
                           /\ UNCHANGED status
                      ELSE /\ status' = [status EXCEPT ![e[self].id] = e[self].st]
                           /\ UNCHANGED notify
                /\ pc' = [pc EXCEPT ![self] = "r_mark"]
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                done, free, result, cq_head, cq, dead, sq_head, 
                                cq_tail, cmd, cq_seen, bad_cqe, k, nt, pos, 
                                want, h, n, d, e >>

r_mark(self) == /\ pc[self] = "r_mark"
                /\ done' = [done EXCEPT ![e[self].id] = (d[self] \div DONE + 1) * DONE]
                /\ cmd' = [cmd EXCEPT ![e[self].st] = "reaped"]
                /\ IF ~HasNoTaker(d[self])
                      THEN /\ h' = [h EXCEPT ![self] = h[self] + 1]
                           /\ n' = [n EXCEPT ![self] = n[self] + 1]
                           /\ d' = [d EXCEPT ![self] = 0]
                           /\ e' = [e EXCEPT ![self] = NoCqe]
                           /\ pc' = [pc EXCEPT ![self] = "r_loop"]
                      ELSE /\ pc' = [pc EXCEPT ![self] = "r_free"]
                           /\ UNCHANGED << h, n, d, e >>
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                free, status, result, notify, cq_head, cq, 
                                dead, sq_head, cq_tail, cq_seen, bad_cqe, k, 
                                nt, pos, want >>

r_free(self) == /\ pc[self] = "r_free"
                /\ free' = [free EXCEPT ![e[self].id] = free[e[self].id] + 1]
                /\ cmd' = [cmd EXCEPT ![e[self].st] = "freed"]
                /\ h' = [h EXCEPT ![self] = h[self] + 1]
                /\ n' = [n EXCEPT ![self] = n[self] + 1]
                /\ d' = [d EXCEPT ![self] = 0]
                /\ e' = [e EXCEPT ![self] = NoCqe]
                /\ pc' = [pc EXCEPT ![self] = "r_loop"]
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                done, status, result, notify, cq_head, cq, 
                                dead, sq_head, cq_tail, cq_seen, bad_cqe, k, 
                                nt, pos, want >>

r_end(self) == /\ pc[self] = "r_end"
               /\ IF n[self] > 0
                     THEN /\ cq_head' = h[self]
                     ELSE /\ TRUE
                          /\ UNCHANGED cq_head
               /\ cq_lock' = FALSE
               /\ h' = [h EXCEPT ![self] = 0]
               /\ n' = [n EXCEPT ![self] = 0]
               /\ d' = [d EXCEPT ![self] = 0]
               /\ e' = [e EXCEPT ![self] = NoCqe]
               /\ pc' = [pc EXCEPT ![self] = "w_wait"]
               /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, done, free, 
                               status, result, notify, cq, dead, sq_head, 
                               cq_tail, cmd, cq_seen, bad_cqe, k, nt, pos, 
                               want >>

s_mark(self) == /\ pc[self] = "s_mark"
                /\ IF nt[self]
                      THEN /\ result' = [result EXCEPT ![pos[self] % IDS] = self]
                      ELSE /\ TRUE
                           /\ UNCHANGED result
                /\ done' = [done EXCEPT ![pos[self] % IDS] = DONE * (pos[self] \div IDS) + IN_FLIGHT + (IF nt[self] THEN NO_TAKER ELSE 0)]
                /\ pc' = [pc EXCEPT ![self] = "s_entry"]
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                free, status, notify, cq_head, cq, dead, 
                                sq_head, cq_tail, cmd, cq_seen, bad_cqe, k, nt, 
                                pos, want, h, n, d, e >>

s_entry(self) == /\ pc[self] = "s_entry"
                 /\ sq' = [sq EXCEPT ![pos[self] % QD] = pos[self]]
                 /\ ready' = [ready EXCEPT ![pos[self] % QD] = pos[self] + 1]
                 /\ cmd' = [cmd EXCEPT ![pos[self]] = "written"]
                 /\ pc' = [pc EXCEPT ![self] = "s_wait"]
                 /\ UNCHANGED << ticket, tail, sq_lock, cq_lock, done, free, 
                                 status, result, notify, cq_head, cq, dead, 
                                 sq_head, cq_tail, cq_seen, bad_cqe, k, nt, 
                                 pos, want, h, n, d, e >>

s_wait(self) == /\ pc[self] = "s_wait"
                /\ IF tail > pos[self]
                      THEN /\ want' = [want EXCEPT ![self] = IF nt[self] THEN "result" ELSE "take"]
                           /\ pc' = [pc EXCEPT ![self] = "w_wait"]
                      ELSE /\ pc' = [pc EXCEPT ![self] = "s_lock"]
                           /\ want' = want
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                done, free, status, result, notify, cq_head, 
                                cq, dead, sq_head, cq_tail, cmd, cq_seen, 
                                bad_cqe, k, nt, pos, h, n, d, e >>

s_lock(self) == /\ pc[self] = "s_lock"
                /\ IF sq_lock
                      THEN /\ pc' = [pc EXCEPT ![self] = "s_wait"]
                           /\ UNCHANGED sq_lock
                      ELSE /\ sq_lock' = TRUE
                           /\ pc' = [pc EXCEPT ![self] = "p_dead"]
                /\ UNCHANGED << ticket, tail, ready, sq, cq_lock, done, free, 
                                status, result, notify, cq_head, cq, dead, 
                                sq_head, cq_tail, cmd, cq_seen, bad_cqe, k, nt, 
                                pos, want, h, n, d, e >>

p_dead(self) == /\ pc[self] = "p_dead"
                /\ IF dead
                      THEN /\ pc' = [pc EXCEPT ![self] = "s_give"]
                      ELSE /\ pc' = [pc EXCEPT ![self] = "p_pub"]
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                done, free, status, result, notify, cq_head, 
                                cq, dead, sq_head, cq_tail, cmd, cq_seen, 
                                bad_cqe, k, nt, pos, want, h, n, d, e >>

p_pub(self) == /\ pc[self] = "p_pub"
               /\ tail' = Scan(tail)
               /\ pc' = [pc EXCEPT ![self] = "s_give"]
               /\ UNCHANGED << ticket, ready, sq, sq_lock, cq_lock, done, free, 
                               status, result, notify, cq_head, cq, dead, 
                               sq_head, cq_tail, cmd, cq_seen, bad_cqe, k, nt, 
                               pos, want, h, n, d, e >>

s_give(self) == /\ pc[self] = "s_give"
                /\ IF tail <= pos[self]
                      THEN /\ \/ /\ dead \/ ALLOW_TIMEOUT
                                 /\ dead' = TRUE
                                 /\ cmd' = [cmd EXCEPT ![pos[self]] = "unsent"]
                                 /\ pos' = [pos EXCEPT ![self] = NO_POS]
                              \/ /\ ~dead
                                 /\ UNCHANGED <<dead, cmd, pos>>
                      ELSE /\ TRUE
                           /\ UNCHANGED << dead, cmd, pos >>
                /\ pc' = [pc EXCEPT ![self] = "s_unlk"]
                /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, 
                                done, free, status, result, notify, cq_head, 
                                cq, sq_head, cq_tail, cq_seen, bad_cqe, k, nt, 
                                want, h, n, d, e >>

s_unlk(self) == /\ pc[self] = "s_unlk"
                /\ sq_lock' = FALSE
                /\ IF pos[self] = NO_POS
                      THEN /\ nt' = [nt EXCEPT ![self] = FALSE]
                           /\ pc' = [pc EXCEPT ![self] = "top"]
                      ELSE /\ pc' = [pc EXCEPT ![self] = "s_wait"]
                           /\ nt' = nt
                /\ UNCHANGED << ticket, tail, ready, sq, cq_lock, done, free, 
                                status, result, notify, cq_head, cq, dead, 
                                sq_head, cq_tail, cmd, cq_seen, bad_cqe, k, 
                                pos, want, h, n, d, e >>

lane(self) == top(self) \/ c_tick(self) \/ w_wait(self) \/ r_try(self)
                 \/ r_loop(self) \/ r_stat(self) \/ r_mark(self)
                 \/ r_free(self) \/ r_end(self) \/ s_mark(self)
                 \/ s_entry(self) \/ s_wait(self) \/ s_lock(self)
                 \/ p_dead(self) \/ p_pub(self) \/ s_give(self)
                 \/ s_unlk(self)

ctl == /\ pc[0] = "ctl"
       /\ \/ /\ sq_head < tail
             /\ cmd' = [cmd EXCEPT ![sq[sq_head % QD]] = "fetched"]
             /\ sq_head' = sq_head + 1
             /\ UNCHANGED <<cq, cq_tail>>
          \/ /\ \E p \in {x \in Pos : cmd[x] = "fetched"}:
                  /\ ~CQ_DOORBELL \/ cq_tail - cq_head < QD - 1
                  /\ cq' = [cq EXCEPT ![cq_tail % QD] = [id |-> p % IDS, st |-> p,
                                                         ph |-> 1 - ((cq_tail \div QD) % 2)]]
                  /\ cq_tail' = cq_tail + 1
                  /\ cmd' = [cmd EXCEPT ![p] = "posted"]
             /\ UNCHANGED sq_head
          \/ /\ \A l \in Lanes : pc[l] = "Done"
             /\ UNCHANGED <<cq, sq_head, cq_tail, cmd>>
       /\ pc' = [pc EXCEPT ![0] = "ctl"]
       /\ UNCHANGED << ticket, tail, ready, sq, sq_lock, cq_lock, done, free, 
                       status, result, notify, cq_head, dead, cq_seen, bad_cqe, 
                       k, nt, pos, want, h, n, d, e >>

ctrl == ctl

Next == ctrl
           \/ (\E self \in Lanes: lane(self))

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in Lanes : WF_vars(lane(self))
        /\ WF_vars(ctrl)

\* END TRANSLATION

-----------------------------------------------------------------------------
\* Safety

TypeOK ==
    /\ ticket \in 0 .. N /\ tail \in 0 .. N /\ sq_head \in 0 .. N
    /\ cq_head \in 0 .. N /\ cq_tail \in 0 .. N /\ cq_seen \in 0 .. N
    /\ ready \in [Slots -> 0 .. N]
    /\ sq \in [Slots -> Pos \cup {NO_POS}]
    /\ done \in [Ids -> Nat] /\ free \in [Ids -> Nat]
    /\ status \in [Ids -> Pos \cup {NO_POS}]
    /\ result \in [Ids -> Lanes \cup {0}]
    /\ notify \in [Lanes -> 0 .. N]
    /\ cmd \in [Pos -> CmdStates]
    /\ sq_lock \in BOOLEAN /\ cq_lock \in BOOLEAN /\ dead \in BOOLEAN /\ bad_cqe \in BOOLEAN

\* Each lock has one holder while taken and none while free.
InReap    == {"r_loop", "r_stat", "r_mark", "r_free", "r_end"}
InPublish == {"p_dead", "p_pub", "s_give", "s_unlk"}
LockExclusive ==
    /\ Cardinality({l \in Lanes : pc[l] \in InReap}) = (IF cq_lock THEN 1 ELSE 0)
    /\ Cardinality({l \in Lanes : pc[l] \in InPublish}) = (IF sq_lock THEN 1 ELSE 0)

\* No two commands own one id at a time.
IdExclusive ==
    \A p, q \in Pos :
        (p < q /\ p % IDS = q % IDS) => ~(cmd[p] \in Holding /\ cmd[q] \in Holding)

\* A written entry is not overwritten before the controller fetched it.
EntryIntact ==
    \A p \in Pos : cmd[p] = "written" => (sq[p % QD] = p /\ ready[p % QD] = p + 1)

\* The controller fetches in order, only written entries, never one whose sender
\* gave up; the ring never looks full (tail one lap ahead of the fetch point).
SqOrder ==
    /\ sq_head <= tail /\ tail <= ticket
    /\ tail - sq_head <= QD - 1
    /\ \A p \in Pos :
        /\ (p < sq_head) <=> (cmd[p] \in {"fetched", "posted", "reaped", "freed"})
        /\ (sq_head <= p /\ p < tail) => cmd[p] = "written"

\* No completion is overwritten before a reaper read it.
CqBound ==
    /\ cq_head <= cq_seen /\ cq_seen <= cq_tail
    /\ cq_tail - cq_seen <= QD - 1

\* The reaper never meets a completion for an id that is not in flight.
ReapInFlight == ~bad_cqe

\* done[id] and free[id] agree on the generation.
GenConsistent ==
    \A i \in Ids :
        LET c == done[i] \div DONE
        IN  IF HasInFlight(done[i]) THEN free[i] = c
                                    ELSE free[i] = c \/ free[i] + 1 = c

\* Only a timeout kills the queue.
DeadOnlyByTimeout == dead => ALLOW_TIMEOUT

-----------------------------------------------------------------------------
\* Liveness (the lanes never block, so a stuck lane shows here, not as a deadlock)

LanesDone == \A l \in Lanes : pc[l] = "Done"

\* Every lane finishes its K commands.
Finishes == <>LanesDone

\* Without timeouts every command is sent, completed and its id given back.
AllComplete == <>(LanesDone /\ \A p \in Pos : cmd[p] = "freed")

=============================================================================
