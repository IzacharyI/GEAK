#!/bin/bash
# mega_gpu_sampler.py attributes a held lock to the request that asked for it, however deep the holder sits:
# `timeout N bash gpu_lock.sh ...` puts gpu_lock.sh one level below the request and the flock holder below that
# (2026-12-08: the first sampler checked one level and counted such holders as waiting), and a waiter's own
# request_<id>.lock flock is not a GPU hold (the first sampler counted it). No GPU is used.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'pkill -f "$T/" 2>/dev/null; rm -rf "$T"' EXIT
mkdir -p "$T/locks" "$T/bin" "$T/req_a" "$T/req_b"
: > "$T/locks/gpu_0.lock"
# A stand-in gpu_lock.sh: a child python holds (or waits for) the flock, like gpu_lease.py does.
cat > "$T/bin/gpu_lock.sh" <<'EOS'
#!/bin/bash
# Like gpu_lease.py, a request first flocks its own request_<id>.lock (held while it waits), then the GPU lock.
python3 -c "import fcntl,os,sys,time
r=os.open(os.path.join(os.path.dirname(sys.argv[1]), 'request_%d.lock' % os.getpid()), os.O_CREAT|os.O_RDWR); fcntl.flock(r, fcntl.LOCK_EX)
fd=os.open(sys.argv[1], os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_EX); time.sleep(float(sys.argv[2]))" "$1" "$2"
EOS
(cd "$T/req_a" && timeout 30 bash "$T/bin/gpu_lock.sh" "$T/locks/gpu_0.lock" 20) &
sleep 1
(cd "$T/req_b" && bash "$T/bin/gpu_lock.sh" "$T/locks/gpu_0.lock" 1) &
sleep 1
python3 "$HERE/scripts/mega_gpu_sampler.py" --out "$T/s.tsv" --every 1 --lock-dir "$T/locks" --script-match "$T/bin" --until-epoch $(( $(date +%s) + 3 ))
fail=0
while IFS=$'\t' read -r t h w u hc wc; do
  [[ "$h" == 1 && "$w" == 1 && "$hc" == *req_a && "$wc" == *req_b ]] || { echo "FAIL: held=$h waiting=$w holders=$hc waiters=$wc"; fail=1; }
done < "$T/s.tsv"
[ -s "$T/s.tsv" ] || { echo "FAIL: no samples"; fail=1; }
[ $fail = 0 ] && echo "ok: a timeout-wrapped holder counts as holding, the queued request (holding its request lock) as waiting ($(wc -l < "$T/s.tsv") samples)"
exit $fail
