#!/bin/bash
# wave_mutants.sh: each rule of the per-wave done word and its relay arm, broken on purpose in a copy of one of
# arbiter/zerosm/wave_done.h, wave_relay.h, include/xmem/nvme/queue_pair.h, cq_mark.h (test_wave_done.cpp) or arbiter/zerosm/wave_issuer.h
# (test_wave_issuer.cpp; its relay arm, the relay-* mutants, test_wave_done.cpp), must make that test fail; prints the
# check that caught each mutant, exits 1 if one survives.
# CXX and CXXFLAGS as for `make host`.
cd "$(dirname "$0")/.." || exit 2
CXX=${CXX:-c++}
CXXFLAGS=${CXXFLAGS:--O2 -std=c++17 -Wall -Wextra -pthread}
mutants=(  # name|file|sed expression
  'done-early|zerosm/wave_done.h|s/if (was != 1) return false;/if (was > 2) return false;/'
  'out-of-order|zerosm/wave_done.h|s/h.ready.store(t.s, std::memory_order_release);/h.ready.store(t.s, std::memory_order_release), post(t.s);/'
  'no-publish-at-open|zerosm/wave_done.h|/publish();  \/\/ nothing else will/d'
  'try-lock|zerosm/wave_done.h|s/std::lock_guard<std::mutex> lk(pub_);/std::unique_lock<std::mutex> lk(pub_, std::try_to_lock); if (!lk) return;/'
  'no-quarantine|zerosm/wave_done.h|/if (h.held.load(std::memory_order_acquire)) return -1;/d'
  'slot-key|zerosm/wave_done.h|s/return {was.s, was.state == Rec::timed_out ? Taken::late : status ? Taken::failed : Taken::ok};/return {slot_[was.s % w_].s.load(), status ? Taken::failed : Taken::ok};/'
  'no-flush|zerosm/wave_done.h|/flush();  \/\/ begins after every completion/d'
  'cq-wrong-bit|xmem/nvme/cq_mark.h|s/CQE_PHASE = 1u << 16;/CQE_PHASE = 1u << 17;/'
  'cq-slot-off-by-one|xmem/nvme/cq_mark.h|s/return {uint32_t(position % entries),/return {uint32_t((position + 1) % entries),/'
  'cq-parity-flipped|xmem/nvme/cq_mark.h|s/(position \/ entries) % 2 == 0}/(position \/ entries) % 2 != 0}/'
  'relay-queue-shared|zerosm/wave_relay.h|s/return (!x.s || x.s == s) && /return /'
  'relay-done-per-queue|zerosm/wave_relay.h|s/ops_.wait(q, cq_mark_at(p + n - 1, entries_), q == last);/{ & ops_.done(s); }/'
  'relay-done-first|zerosm/wave_relay.h|s/if (!started_) throw/ops_.done(s); &/;/^        ops_.done(s);$/d'
  'relay-unreleased|zerosm/wave_relay.h|/release(q, x.live.front().s, x.live.front().n);/d'
  'relay-head-at-done|zerosm/wave_issuer.h|s/return s <= ended_;/return wd_.released(s);/'
  'relay-ids-at-consumed|zerosm/wave_relay.h|s/free_ids(q, x.live.back().n), x.s = 0/x.s = 0/;s/release(q, x.live.front().s, x.live.front().n);/free_ids(q, x.live.front().n), &/'
  'relay-ids-before-done|zerosm/wave_relay.h|s/if (x.s && done(x.s)) free_ids/if (x.s) free_ids/'
  'relay-host-reads-cq|xmem/nvme/queue_pair.h|s/const uint64_t p = (position() + n) % (2 \* Depth);/const uint64_t p = (reap(n, [](unsigned, uint16_t) {}), position());/'
  'relay-no-hold|zerosm/wave_done.h|/if (published() + w_ < s) return -1;/d'
  'relay-stale-err|zerosm/wave_done.h|s/void post_err(uint64_t s) {/& return;/'
  'relay-consumer-count-dropped|zerosm/wave_done.h|/slot_\[s % w_\].err.fetch_add(n, std::memory_order_relaxed);/d'
  'relay-report-unzeroed|zerosm/wave_done.h|/if (g.gpu.cq_bad.load(std::memory_order_relaxed)) g.gpu.cq_bad.store(0/d'
  'relay-stale-unchecked|zerosm/wave_issuer.h|s/>= CQ_STALE)$/>= CQ_STALE \&\& false)/'
  'relay-stale-as-error|zerosm/wave_relay.h|s/stale ? CQ_STALE :/stale ? 1 :/'
  'relay-wait-past-last|zerosm/wave_relay.h|s/cq_mark_at(p + n - 1,/cq_mark_at(p + n,/'
  'relay-span-behind-unread|zerosm/wave_relay.h|s/(head(q) + x.held - n)/head(q)/'
  'relay-parity-flipped|xmem/nvme/queue_pair.h|s/head + (phase ? 0 : Depth)/head + (phase ? Depth : 0)/'
  'relay-cq-uncapped|zerosm/wave_relay.h|s/ && x.held + 1 < entries_//'
  'relay-cq-full|zerosm/wave_relay.h|s/x.held + 1 < entries_/x.held < entries_/'
  'relay-holds-any|zerosm/wave_relay.h|s/return batch <=/return true || batch <=/'
  'relay-holds-entries|zerosm/wave_relay.h|s/std::min<uint64_t>(depth, entries_ - 1)/std::min<uint64_t>(depth, entries_)/'
  'relay-span-status-unread|zerosm/wave_relay.h|s/stale ? CQ_STALE : (dw3 >> 17) != 0/stale ? CQ_STALE : 0/'
  'relay-span-phase-unchecked|zerosm/wave_relay.h|s/((dw3 & CQE_PHASE) != 0) != m.phase/false/'
  'relay-span-tag-unchecked|zerosm/wave_relay.h|/if (h.s != s) return 0;/d'
  'relay-err-after-done|zerosm/wave_issuer.h|/wd_.post_err(s_);/d;s/relay_->close(s_, .*);$/& wd_.post_err(s_);/'
  'relay-no-start|zerosm/wave_relay.h|/if (!started_) throw/d'
  'relay-reach-all-queues|zerosm/wave_issuer.h|s/relay->holds(batch, dev.reach(),/relay->holds(batch, dev.queues(),/'
  'relay-cq-size-unchecked|zerosm/wave_issuer.h|s/ || relay->entries() != dev.cq_entries()//'
  'relay-id-off-by-one|xmem/nvme/queue_pair.h|s/f(sq\[16ul \* freed\] >> 16)/f(sq[16ul * ((freed + 1) % Depth)] >> 16)/'
  'relay-count-after-post|zerosm/wave_issuer.h|/for (; wd_.consumed(ended_ + 1); ended_++)/{N;N;h;d;};s/return s <= ended_;/return wd_.consumed(s);/;/the stream.s last wait flushed/{G;}'
  'relay-no-deadline|zerosm/wave_issuer.h|s/if (relay_->close(\(.*\))) due_.*$/relay_->close(\1);/'
  'relay-deadline-early|zerosm/wave_issuer.h|s/d.s && now_ns >= d.at && /d.s \&\& /'
  'relay-deadline-ignores-done|zerosm/wave_issuer.h|s/ && !wd_.released(d.s)//'
  'relay-deadline-silent|zerosm/wave_issuer.h|/^        wd_.fail_all();$/d'
  'relay-deadline-goes-on|zerosm/wave_issuer.h|s/if (lost_) stop();/if (false) stop();/'
  'relay-host-polls-uncounted|xmem/nvme/queue_pair.h|s/reads += got + (got < max);/reads += got;/'
  'scan-twice|zerosm/wave_issuer.h|/if (!wd_.busy(at.queue, at.cid)) return;/d'
  'empty-wave-issued|zerosm/wave_issuer.h|/if (next_ == k_) continue;/d'
  'issuer-writes|zerosm/wave_issuer.h|s/if (r.op != READ || !ex_.command/if (!ex_.command/'
  'issuer-no-flush|zerosm/wave_issuer.h|s/wd_.count(taken_, \[\&\] { dev_.flushed(n); });/wd_.count(taken_, [] {});/'
)
bad=0
for m in "${mutants[@]}"; do
  IFS='|' read -r name file expr <<< "$m"
  d=build/mutants/$name
  t=test_wave_done; [ "$file" = zerosm/wave_issuer.h ] && [[ $name != relay-* ]] && t=test_wave_issuer  # each header's own test
  # The copies keep their include paths; -I"$d" comes first, so every include of a copied header finds the copy.
  mkdir -p "$d/xmem/nvme" "$d/zerosm" && cp arbiter/zerosm/{wave_done,wave_issuer,wave_relay}.h "$d/zerosm/" &&
    cp "arbiter/zerosm/$t.cpp" "$d/" && cp include/xmem/nvme/{cq_mark,queue_pair}.h "$d/xmem/nvme/" || exit 2
  sed -i.orig "$expr" "$d/$file"
  if cmp -s "$d/$file" "$d/$file.orig"; then echo "mutant $name: the expression changed nothing"; bad=1; continue; fi
  # shellcheck disable=SC2086  # CXXFLAGS is a list of flags
  $CXX $CXXFLAGS -Wno-unused-parameter -I"$d" -Iinclude -Iarbiter "$d/$t.cpp" -o "$d/$t" || { bad=1; continue; }
  if out=$("$d/$t" 2>&1); then
    echo "mutant $name: SURVIVED"
    bad=1
  else
    echo "mutant $name: killed, $(grep -m1 '^FAIL' <<< "$out")"
  fi
done
exit $bad
