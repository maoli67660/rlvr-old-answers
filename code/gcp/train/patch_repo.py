"""Apply our changes to a copy of SimpleRL-Zoo's training code (third_party/simpleRL-reason).

Two changes: data_source "simplelr_random" gets a fair-coin reward (true correctness still logged), and
answers longer than 300 characters are scored wrong without being parsed (from 2026-10-16; runs bundled
earlier ran without this guard).

    python gcp/train/patch_repo.py <copy of simpleRL-reason>
"""

import sys
from pathlib import Path

OLD = '''    elif "simplelr" in data_source:
        return hf_math_verify.compute_score(solution_str, ground_truth)'''
NEW = '''    elif "simplelr_random" in data_source:  # P9 condition "random": coin-flip reward, true correctness logged
        import random
        out = dict(hf_math_verify.compute_score(solution_str, ground_truth))
        out["score"] = float(random.random() < 0.5)
        return out
    elif "simplelr" in data_source:
        return hf_math_verify.compute_score(solution_str, ground_truth)'''


# Guard added 2026-10-16: math-verify parsing a pathological answer (e.g. factorial(27**7) inside a long
# garbled expression) exhausted host RAM and hung the KL run at step 4, deterministically on every restart.
# Answers that long are never a valid MATH answer, so they are scored wrong without being parsed.
OLD2 = '''    correct = hf_math_equal_subprocess(gold=boxed_ground_truth, target=boxed_answer)'''
NEW2 = '''    if len(extract_answer) > 300:  # P9 guard: never parse pathological answers (RAM blow-up)
        correct = False
    else:
        correct = hf_math_equal_subprocess(gold=boxed_ground_truth, target=boxed_answer)'''

# Guard added 2026-10-18: verify calls that time out keep running in their pool worker; a nested factorial
# kept growing until host RAM ran out and the KL run hung again at step 27. Each worker may now grow by at
# most 6 GB of address space, so a runaway parse raises MemoryError inside hf_verify_with_try (scored wrong, as a
# timeout already was) instead of starving the node. 16 workers x 6 GB stays well under the 170 GB host.
OLD3 = '''        self.executor = ProcessPoolExecutor(max_workers=self.max_workers)'''
NEW3 = '''        self.executor = ProcessPoolExecutor(max_workers=self.max_workers, initializer=_p9_limit_memory)'''
OLD4 = '''class GlobalProcessPool:'''
NEW4 = '''def _p9_limit_memory():  # P9 guard: let each verify worker grow by at most 6 GB of address space
    import resource
    try:  # forked workers inherit the parent's mappings, so cap relative to the size at start
        vm = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmSize:")) * 1024
        resource.setrlimit(resource.RLIMIT_AS, (vm + 6 * 1024 ** 3, resource.RLIM_INFINITY))
    except Exception:
        pass


class GlobalProcessPool:'''


def main(repo: str):
    p = Path(repo) / "verl" / "trainer" / "main_ppo.py"
    s = p.read_text()
    assert s.count(OLD) == 1, "main_ppo.py changed upstream: patch needs updating"
    p.write_text(s.replace(OLD, NEW))
    q = Path(repo) / "verl" / "utils" / "reward_score" / "hf_math_verify.py"
    t = q.read_text()
    assert t.count(OLD2) == 1, "hf_math_verify.py changed upstream: patch needs updating"
    assert t.count(OLD3) == 1 and t.count(OLD4) == 1, "hf_math_verify.py changed upstream: patch needs updating"
    q.write_text(t.replace(OLD2, NEW2).replace(OLD3, NEW3).replace(OLD4, NEW4))
    print("patched", p, q)


if __name__ == "__main__":
    main(sys.argv[1])
