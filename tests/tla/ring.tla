---------------------------- MODULE ring ----------------------------
\* The Level A ring (include/xmem/paths/ring.cuh, include/xmem/paths/ring_pump.h): GPU lanes allocate consecutive tickets in a
\* warp (S >= 32 in hardware so warp reconvergence never collides on one entry), wait for the entry to be free, write
\* (op, page, slot) and publish, wait for the done word, then free the entry. The host pump drains published prefixes
\* up to B entries of one op (READ or WRITE) and, on a double-buffered READ path (S >= 2), gathers and starts the next
\* READ round into the alternate slot half (nextBuf = 1 - curBuf) before copying cur and writing cur's done words.
\* ALLOW_TIMEOUT: a lane may give up while waiting; it marks dead and later moves refuse to send (NOT_SENT).
EXTENDS Naturals, FiniteSets

CONSTANTS Lanes,          \* set of lanes
          K,              \* moves per lane
          S,              \* ring entries
          B,              \* most entries per round
          ALLOW_TIMEOUT

ASSUME K \in Nat \ {0} /\ S \in Nat \ {0} /\ B \in Nat \ {0} /\ ALLOW_TIMEOUT \in BOOLEAN

N == Cardinality(Lanes) * K
Ix == 0 .. S - 1
NONE == N + S + 1                 \* done word before any round

VARIABLES ticket,    \* the next ticket
          seq,       \* seq[i] = t: free for ticket t; t + 1: published by ticket t
          opOf,      \* opOf[i] \in {"R", "W"} published op for entry i
          done,      \* done[i]: the last ticket whose round finished at entry i
          head,      \* the pump's next ticket to gather
          curStart,  \* start ticket of the active round waiting to write done
          curLen,    \* 0 when idle, else 1..B
          curOp,     \* "R" or "W"
          curBuf,    \* 0 or 1: active slot half
          nextStart, \* start ticket of an overlapped next READ round
          nextLen,   \* 0 when idle, else 1..B
          nextBuf,   \* 0 or 1: next slot half (1 - curBuf when nextLen > 0)
          dead,      \* a lane gave up: nothing more is sent
          pc, my, n  \* per lane: where it is, its ticket, its moves so far

vars == <<ticket, seq, opOf, done, head, curStart, curLen, curOp, curBuf, nextStart, nextLen, nextBuf, dead, pc, my, n>>
pumpVars == <<head, curStart, curLen, curOp, curBuf, nextStart, nextLen, nextBuf>>

Init == /\ ticket = 0 /\ seq = [i \in Ix |-> i] /\ opOf = [i \in Ix |-> "R"] /\ done = [i \in Ix |-> NONE] /\ head = 0
        /\ curStart = 0 /\ curLen = 0 /\ curOp = "R" /\ curBuf = 0 /\ nextStart = 0 /\ nextLen = 0 /\ nextBuf = 0
        /\ dead = FALSE /\ pc = [l \in Lanes |-> "take"] /\ my = [l \in Lanes |-> 0] /\ n = [l \in Lanes |-> 0]

Take(l)    == pc[l] = "take" /\ ~dead /\ my' = [my EXCEPT ![l] = ticket] /\ ticket' = ticket + 1
              /\ pc' = [pc EXCEPT ![l] = "claim"] /\ UNCHANGED <<seq, opOf, done, pumpVars, dead, n>>
Refused(l) == pc[l] = "take" /\ dead /\ pc' = [pc EXCEPT ![l] = "gaveup"] /\ UNCHANGED <<ticket, seq, opOf, done, pumpVars, dead, my, n>>
Claim(l)   == pc[l] = "claim" /\ seq[my[l] % S] = my[l]
              /\ pc' = [pc EXCEPT ![l] = "publish"] /\ UNCHANGED <<ticket, seq, opOf, done, pumpVars, dead, my, n>>
Publish(l) == \E o \in {"R", "W"} :
                /\ pc[l] = "publish"
                /\ opOf' = [opOf EXCEPT ![my[l] % S] = o]
                /\ seq' = [seq EXCEPT ![my[l] % S] = my[l] + 1]
                /\ pc' = [pc EXCEPT ![l] = "wait"]
                /\ UNCHANGED <<ticket, done, pumpVars, dead, my, n>>
Wait(l)    == pc[l] = "wait" /\ done[my[l] % S] = my[l]
              /\ pc' = [pc EXCEPT ![l] = "free"] /\ UNCHANGED <<ticket, seq, opOf, done, pumpVars, dead, my, n>>
Free(l)    == pc[l] = "free" /\ seq' = [seq EXCEPT ![my[l] % S] = my[l] + S] /\ n' = [n EXCEPT ![l] = n[l] + 1]
              /\ pc' = [pc EXCEPT ![l] = IF n[l] + 1 < K THEN "take" ELSE "Done"] /\ UNCHANGED <<ticket, opOf, done, pumpVars, dead, my>>
GiveUp(l)  == ALLOW_TIMEOUT /\ (pc[l] = "wait" \/ (pc[l] = "claim" /\ dead))
              /\ pc' = [pc EXCEPT ![l] = "gaveup"] /\ dead' = TRUE /\ UNCHANGED <<ticket, seq, opOf, done, pumpVars, my, n>>
\* Note: Claim(l) can also time out locally when ring stays full; modelled cleanly for ALLOW_TIMEOUT:
ClaimTimeout(l) == ALLOW_TIMEOUT /\ pc[l] = "claim" /\ pc' = [pc EXCEPT ![l] = "gaveup"] /\ dead' = TRUE
                   /\ UNCHANGED <<ticket, seq, opOf, done, pumpVars, my, n>>

Published(t) == seq[t % S] = t + 1
UniformPrefix(from, m, o) == \A k \in 0 .. m - 1 : head + k < ticket /\ Published(head + k) /\ opOf[(head + k) % S] = o

StartCur == curLen = 0 /\ nextLen = 0 /\ \E m \in 1 .. B, o \in {"R", "W"} :
              /\ UniformPrefix(head, m, o)
              /\ curStart' = head /\ curLen' = m /\ curOp' = o /\ curBuf' = 0 /\ head' = head + m
              /\ UNCHANGED <<ticket, seq, opOf, done, nextStart, nextLen, nextBuf, dead, pc, my, n>>

\* Overlap: start next READ round on the alternate buffer while cur READ is still finishing copy/wakeups.
StartNext == curLen > 0 /\ curOp = "R" /\ nextLen = 0 /\ \E m \in 1 .. B :
               /\ UniformPrefix(head, m, "R")
               /\ nextStart' = head /\ nextLen' = m /\ nextBuf' = 1 - curBuf /\ head' = head + m
               /\ UNCHANGED <<ticket, seq, opOf, done, curStart, curLen, curOp, curBuf, dead, pc, my, n>>

FinishCur == curLen > 0 /\
               /\ done' = [i \in Ix |-> IF \E k \in 0 .. curLen - 1 : (curStart + k) % S = i
                                        THEN CHOOSE t \in curStart .. curStart + curLen - 1 : t % S = i ELSE done[i]]
               /\ curStart' = nextStart /\ curLen' = nextLen /\ curOp' = "R" /\ curBuf' = nextBuf
               /\ nextStart' = 0 /\ nextLen' = 0 /\ nextBuf' = 0
               /\ UNCHANGED <<ticket, seq, opOf, head, dead, pc, my, n>>

Finished == \A l \in Lanes : pc[l] \in {"Done", "gaveup"}
Halt == Finished /\ UNCHANGED vars

Lane(l) == Take(l) \/ Refused(l) \/ Claim(l) \/ Publish(l) \/ Wait(l) \/ Free(l) \/ GiveUp(l) \/ ClaimTimeout(l)
Pump == StartCur \/ StartNext \/ FinishCur
Next == (\E l \in Lanes : Lane(l)) \/ Pump \/ Halt

Spec == Init /\ [][Next]_vars /\ WF_vars(Pump)
        /\ \A l \in Lanes : /\ WF_vars(Take(l) \/ Refused(l) \/ Claim(l) \/ Publish(l) \/ Wait(l) \/ Free(l))
                           /\ WF_vars(GiveUp(l) \/ ClaimTimeout(l))

TypeOK == /\ ticket \in 0 .. N /\ head \in 0 .. ticket
          /\ curStart \in 0 .. N /\ curLen \in 0 .. B /\ nextStart \in 0 .. N /\ nextLen \in 0 .. B
          /\ curOp \in {"R", "W"} /\ curBuf \in {0, 1} /\ nextBuf \in {0, 1}
          /\ (nextLen > 0 => (curLen > 0 /\ curOp = "R" /\ nextBuf /= curBuf))
          /\ dead \in BOOLEAN /\ (dead => ALLOW_TIMEOUT)
          /\ \A l \in Lanes : pc[l] \in {"take", "claim", "publish", "wait", "free", "Done", "gaveup"} /\ n[l] \in 0 .. K
\* Two lanes never hold one entry between claiming it and freeing it.
EntryExclusive == \A a, b \in Lanes : a /= b /\ pc[a] \in {"publish", "wait", "free"} /\ pc[b] \in {"publish", "wait", "free"}
                    => my[a] % S /= my[b] % S
\* A waiting lane's done word is never overwritten by a later ticket before it reads it.
DoneKept == \A l \in Lanes : pc[l] = "wait" => (done[my[l] % S] = NONE \/ done[my[l] % S] <= my[l])
\* A lane goes on only after the pump finished its ticket.
UsedAfterDone == \A l \in Lanes : pc[l] = "free" => (head > my[l] /\ done[my[l] % S] = my[l])
\* The pump finishes only published tickets, in order.
PumpBehind == \A l \in Lanes : pc[l] \in {"claim", "publish"} => head <= my[l]

AllDone == <>(\A l \in Lanes : pc[l] = "Done")
NoHang == <>Finished
=============================================================================
