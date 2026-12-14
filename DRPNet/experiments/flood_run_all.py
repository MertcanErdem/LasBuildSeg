# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
flood_run_all.py
================
Runs the simulations of flood_experiment.py for all sites: three footprint sets on two
meshes each (24 runs), a few at a time, each on one thread. A run starts only when enough
memory is free. Finished runs (an existing <set>.npz) and runs that another process is
already doing are skipped, so the script can be restarted at any time. Logs go to
<results>/<site>/flood/run_<set>.log.

    python flood_run_all.py --jobs 3
"""
import argparse
import os
import subprocess
import sys
import time

import psutil

import flood_experiment as fe


def active_elsewhere():
    """(site, name) of the runs that some process on this machine is doing now."""
    found = set()
    for p in psutil.process_iter(["cmdline"]):
        c = p.info["cmdline"] or []
        if "run" in c and any(q.endswith("flood_experiment.py") for q in c):
            try:
                found.add((c[c.index("--site") + 1], c[c.index("--set") + 1] + ("_control" if "_control" in c else "")))
            except (ValueError, IndexError):
                pass
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--min-free-mb", type=float, default=600.0)
    ap.add_argument("--sites", nargs="*", default=fe.SITES)
    a = ap.parse_args()
    queue = []
    for control in (False, True):
        for site in a.sites:
            for s in fe.LAYER:
                name = s + ("_control" if control else "")
                out = os.path.join(a.results, site, "flood")
                cmd = [sys.executable, "flood_experiment.py", "run", "--site", site, "--set", s, "--results", a.results]
                if control:
                    cmd += ["--area-scale", "0.95", "--tag", "_control"]
                queue.append((site, name, cmd, out))
    done = lambda j: os.path.exists(os.path.join(j[3], j[1] + ".npz"))
    queue = [j for j in queue if not done(j)]
    print("%d runs not finished yet" % len(queue), flush=True)
    running, t0 = [], time.time()
    while True:
        for job in running[:]:
            if job[0].poll() is not None:
                job[3].close()
                running.remove(job)
                print("%6.1f min  finished %s %s (exit %s)" % ((time.time() - t0) / 60, job[1], job[2], job[0].returncode),
                      flush=True)
        mine = {(j[1], j[2]) for j in running}
        others = active_elsewhere() - mine
        queue = [j for j in queue if not done(j)]
        todo = [j for j in queue if (j[0], j[1]) not in others and (j[0], j[1]) not in mine]
        if not todo and not running:
            if not [j for j in queue if (j[0], j[1]) in others]:
                break                                     # nothing left here or elsewhere
            time.sleep(10)
            continue
        free = psutil.virtual_memory().available / 2 ** 20
        if todo and len(running) + len(others) < a.jobs and (free > a.min_free_mb or not (running or others)):
            site, name, cmd, out = todo[0]
            queue.remove(todo[0])
            f = open(os.path.join(out, "run_%s.log" % name), "w")
            env = dict(os.environ, OMP_NUM_THREADS="1")
            running.append((subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env), site, name, f))
            print("%6.1f min  started  %s %s (free memory %.0f MB, %d running)"
                  % ((time.time() - t0) / 60, site, name, free, len(running) + len(others)), flush=True)
            time.sleep(20)                                # let it allocate before the next start is considered
            continue
        time.sleep(5)
    print("all runs done after %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
