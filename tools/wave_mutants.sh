#!/bin/bash
# wave_mutants.sh: each rule of the per-wave done word and its relay arm, broken on purpose in a copy of one of
# arbiter/wave_done.h, wave_relay.h, queue_pair.h, include/xmem/cq_mark.h (test_wave_done.cpp) or arbiter/wave_issuer.h
# (test_wave_issuer.cpp; its relay arm, the relay-* mutants, test_wave_done.cpp), must make that test fail; prints the
# check that caught each mutant, exits 1 if one survives.
# CXX and CXXFLAGS as for `make host`.
cd "$(dirname "$0")/.." || exit 2
CXX=${CXX:-c++}
CXXFLAGS=${CXXFLAGS:--O2 -std=c++17 -Wall -Wextra -pthread}
mutants=(  # name|file|sed expression
  'done-early|wave_done.h|s/if (was != 1) return false;/if (was > 2) return false;/'
  'out-of-order|wave_done.h|s/h.ready.store(t.s, std::memory_order_release);/h.ready.store(t.s, std::memory_order_release), post(t.s);/'
  'no-publish-at-open|wave_done.h|/publish();  \/\/ nothing else will/d'
  'try-lock|wave_done.h|s/std::lock_guard<std::mutex> lk(pub_);/std::unique_lock<std::mutex> lk(pub_, std::try_to_lock); if (!lk) return;/'
  'no-quarantine|wave_done.h|/if (h.held.load(std::memory_order_acquire)) return -1;/d'
  'slot-key|wave_done.h|s/return {was.s, was.state == Rec::timed_out ? Taken::late : status ? Taken::failed : Taken::ok};/return {slot_[was.s % w_].s.load(), status ? Taken::failed : Taken::ok};/'
  'no-flush|wave_done.h|/flush();  \/\/ begins after every completion/d'
  'cq-wrong-bit|xmem/cq_mark.h|s/CQE_PHASE = 1u << 16;/CQE_PHASE = 1u << 17;/'
  'cq-slot-off-by-one|xmem/cq_mark.h|s/return {uint32_t(position % entries),/return {uint32_t((position + 1) % entries),/'
  'cq-parity-flipped|xmem/cq_mark.h|s/(position \/ entries) % 2 == 0}/(position \/ entries) % 2 != 0}/'
  'relay-queue-shared|wave_relay.h|s/return (!x.s || x.s == s) && /return /'
  'relay-done-per-queue|wave_relay.h|s/ops_.wait(q, cq_mark_at(p + n - 1, entries_), q == last);/{ & ops_.done(s); }/'
  'relay-done-first|wave_relay.h|s/if (!started_) throw/ops_.done(s); &/;/^        ops_.done(s);$/d'
  'relay-unreleased|wave_relay.h|/release(q, x.live.front().s, x.live.front().n);/d'
  'relay-head-at-done|wave_issuer.h|s/return s <= ended_;/return wd_.released(s);/'
  'relay-ids-at-consumed|wave_relay.h|s/free_ids(q, x.live.back().n), x.s = 0/x.s = 0/;s/release(q, x.live.front().s, x.live.front().n);/free_ids(q, x.live.front().n), &/'
  'relay-ids-before-done|wave_relay.h|s/if (x.s && done(x.s)) free_ids/if (x.s) free_ids/'
  'relay-host-reads-cq|queue_pair.h|s/const uint64_t p = (position() + n) % (2 \* Depth);/const uint64_t p = (reap(n, [](unsigned, uint16_t) {}), position());/'
  'relay-no-hold|wave_done.h|/if (published() + w_ < s) return -1;/d'
  'relay-stale-err|wave_done.h|s/void post_err(uint64_t s) {/& return;/'
  'relay-consumer-count-dropped|wave_done.h|/slot_\[s % w_\].err.fetch_add(n, std::memory_order_relaxed);/d'
  'relay-report-unzeroed|wave_done.h|/if (g.gpu.cq_bad.load(std::memory_order_relaxed)) g.gpu.cq_bad.store(0/d'
  'relay-stale-unchecked|wave_issuer.h|s/>= CQ_STALE)$/>= CQ_STALE \&\& false)/'
  'relay-stale-as-error|wave_relay.h|s/stale ? CQ_STALE :/stale ? 1 :/'
  'relay-wait-past-last|wave_relay.h|s/cq_mark_at(p + n - 1,/cq_mark_at(p + n,/'
  'relay-span-behind-unread|wave_relay.h|s/(head(q) + x.held - n)/head(q)/'
  'relay-parity-flipped|queue_pair.h|s/head + (phase ? 0 : Depth)/head + (phase ? Depth : 0)/'
  'relay-cq-uncapped|wave_relay.h|s/ && x.held + 1 < entries_//'
  'relay-cq-full|wave_relay.h|s/x.held + 1 < entries_/x.held < entries_/'
  'relay-holds-any|wave_relay.h|s/return batch <=/return true || batch <=/'
  'relay-holds-entries|wave_relay.h|s/std::min<uint64_t>(depth, entries_ - 1)/std::min<uint64_t>(depth, entries_)/'
  'relay-span-status-unread|wave_relay.h|s/stale ? CQ_STALE : (dw3 >> 17) != 0/stale ? CQ_STALE : 0/'
  'relay-span-phase-unchecked|wave_relay.h|s/((dw3 & CQE_PHASE) != 0) != m.phase/false/'
  'relay-span-tag-unchecked|wave_relay.h|/if (h.s != s) return 0;/d'
  'relay-err-after-done|wave_issuer.h|/wd_.post_err(s_);/d;s/relay_->close(s_, .*);$/& wd_.post_err(s_);/'
  'relay-no-start|wave_relay.h|/if (!started_) throw/d'
  'relay-reach-all-queues|wave_issuer.h|s/relay->holds(batch, dev.reach(),/relay->holds(batch, dev.queues(),/'
  'relay-cq-size-unchecked|wave_issuer.h|s/ || relay->entries() != dev.cq_entries()//'
  'relay-id-off-by-one|queue_pair.h|s/f(sq\[16ul \* freed\] >> 16)/f(sq[16ul * ((freed + 1) % Depth)] >> 16)/'
  'relay-count-after-post|wave_issuer.h|/for (; wd_.consumed(ended_ + 1); ended_++)/{N;N;h;d;};s/return s <= ended_;/return wd_.consumed(s);/;/the stream.s last wait flushed/{G;}'
  'relay-no-deadline|wave_issuer.h|s/if (relay_->close(\(.*\))) due_.*$/relay_->close(\1);/'
  'relay-deadline-early|wave_issuer.h|s/d.s && now_ns >= d.at && /d.s \&\& /'
  'relay-deadline-ignores-done|wave_issuer.h|s/ && !wd_.released(d.s)//'
  'relay-deadline-silent|wave_issuer.h|/^        wd_.fail_all();$/d'
  'relay-deadline-goes-on|wave_issuer.h|s/if (lost_) stop();/if (false) stop();/'
  'relay-host-polls-uncounted|queue_pair.h|s/reads += got + (got < max);/reads += got;/'
  'scan-twice|wave_issuer.h|/if (!wd_.busy(at.queue, at.cid)) return;/d'
  'empty-wave-issued|wave_issuer.h|/if (next_ == k_) continue;/d'
  'issuer-writes|wave_issuer.h|s/if (r.op != READ || !ex_.command/if (!ex_.command/'
  'issuer-no-flush|wave_issuer.h|s/wd_.count(taken_, \[\&\] { dev_.flushed(n); });/wd_.count(taken_, [] {});/'
)
bad=0
for m in "${mutants[@]}"; do
  IFS='|' read -r name file expr <<< "$m"
  d=build/mutants/$name
  t=test_wave_done; [ "$file" = wave_issuer.h ] && [[ $name != relay-* ]] && t=test_wave_issuer  # each header's own test
  mkdir -p "$d/xmem" && cp arbiter/{wave_done,wave_issuer,wave_relay,queue_pair}.h "arbiter/$t.cpp" "$d/" &&
    cp include/xmem/cq_mark.h "$d/xmem/" || exit 2
  sed -i.orig "$expr" "$d/$file"
  if cmp -s "$d/$file" "$d/$file.orig"; then echo "mutant $name: the expression changed nothing"; bad=1; continue; fi
  # shellcheck disable=SC2086  # CXXFLAGS is a list of flags
  $CXX $CXXFLAGS -Wno-unused-parameter -Iinclude -Iarbiter "$d/$t.cpp" -o "$d/$t" || { bad=1; continue; }
  if out=$("$d/$t" 2>&1); then
    echo "mutant $name: SURVIVED"
    bad=1
  else
    echo "mutant $name: killed, $(grep -m1 '^FAIL' <<< "$out")"
  fi
done
exit $bad
