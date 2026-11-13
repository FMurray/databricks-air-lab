#!/usr/bin/env python3
"""Publish a filtered copy of this repo as a single git bundle file, for hand-off where there is no
shared git remote (e.g. a Confluence attachment). The receiving side clones and pulls from the file.

    python3 utils/release/publish.py init --from main     # once: start the release branch
    python3 utils/release/publish.py list                 # commits on this branch not yet released
    python3 utils/release/publish.py pick                 # choose from that list, apply them
    python3 utils/release/publish.py bundle               # check, then write dist/air-lab.bundle

The `release` branch has its own history: a snapshot commit, then one commit per pick. Nothing from
the internal history before the snapshot is in the bundle. Paths marked `export-ignore` in
.gitattributes (the same rule "Download ZIP" / `git archive` use) are never published: the snapshot
leaves them out and picks drop changes to them. Picks are applied in a dedicated worktree, so your
checkout is never touched. Each picked commit records "(cherry picked from commit <sha>)", the same
line `git cherry-pick -x` writes, so commits you cherry-pick by hand with -x count as picked too.

Other commands: `continue` / `abort` (after a conflict), `skip <commit>...` (never offer these),
`status`. Run `publish.py <command> -h` for options. Stdlib only.
"""
from typing import Dict, List, Optional, Set, Tuple

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

BRANCH = "release"
REF = f"refs/heads/{BRANCH}"
TAG_PREFIX = "published/"
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
PICKED_RE = re.compile(r"^\(cherry picked from commit ([0-9a-f]{40})\)\s*$", re.M)
SNAPSHOT_RE = re.compile(r"^Snapshot-of: ([0-9a-f]{40})\s*$", re.M)
DENYLIST = Path("docs/private/release-denylist.txt")   # gitignored; one regex per line
DEFAULT_OUT = Path("dist/air-lab.bundle")


class Fail(Exception):
    pass


def run(*args: str, cwd: Optional[Path] = None, input: Optional[bytes] = None, check: bool = True,
        env: Optional[dict] = None) -> subprocess.CompletedProcess:
    r = subprocess.run(["git", *args], cwd=cwd, input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if check and r.returncode:
        err = (r.stderr or r.stdout).decode(errors="replace").strip()
        raise Fail(f"git {' '.join(args[:3])} ... failed:\n{err}")
    return r


def git(*args: str, **kw) -> str:
    return run(*args, **kw).stdout.decode(errors="replace")


def nul_list(text: str) -> List[str]:
    return [p for p in text.split("\0") if p]


class Repo:
    def __init__(self) -> None:
        r = run("rev-parse", "--show-toplevel", check=False)
        if r.returncode:
            raise Fail("not inside a git checkout")
        self.top = Path(r.stdout.decode().strip())
        common = Path(git("rev-parse", "--git-common-dir").strip())
        self.state = (common if common.is_absolute() else Path.cwd() / common).resolve() / "air-release"
        self.pending_file = self.state / "pending.json"
        self.skip_file = self.state / "skipped"

    # --- release branch facts -------------------------------------------------------------------
    def has_release(self) -> bool:
        return run("rev-parse", "--verify", "-q", REF, check=False).returncode == 0

    def need_release(self) -> None:
        if not self.has_release():
            raise Fail(f"no '{BRANCH}' branch yet; start it with: publish.py init --from <ref>")

    def snapshot(self) -> str:
        roots = git("log", "--format=%B%x00", "--max-parents=0", REF)
        m = SNAPSHOT_RE.search(roots)
        if not m:
            raise Fail(f"the root commit of '{BRANCH}' has no 'Snapshot-of:' line; was it made by publish.py init?")
        return m.group(1)

    def picked(self) -> Set[str]:
        return set(PICKED_RE.findall(git("log", "--format=%B", REF)))

    def skipped(self) -> Dict[str, str]:
        if not self.skip_file.exists():
            return {}
        out = {}
        for line in self.skip_file.read_text().splitlines():
            sha, _, why = line.partition(" ")
            if sha:
                out[sha] = why
        return out

    def add_skip(self, sha: str, why: str) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        with self.skip_file.open("a") as f:
            f.write(f"{sha} {why}\n")

    def candidates(self, source: str) -> List[Tuple[str, str, str]]:
        """(sha, date, subject) for commits on `source` after the snapshot, oldest first."""
        done = self.picked() | set(self.skipped())
        log = git("log", "--reverse", "--no-merges", "--date=short", "--format=%H%x00%ad%x00%s%x00",
                  f"{self.snapshot()}..{source}")
        f = nul_list(log.replace("\n", ""))
        rows = [tuple(f[i:i + 3]) for i in range(0, len(f) - 2, 3)]
        return [r for r in rows if r[0] not in done]

    def published_tags(self) -> List[str]:
        return git("tag", "--list", f"{TAG_PREFIX}*", "--sort=refname").split()

    # --- the worktree picks are applied in ------------------------------------------------------
    def worktree(self) -> Path:
        for block in git("worktree", "list", "--porcelain").split("\n\n"):
            lines = block.splitlines()
            if f"branch {REF}" in lines:
                return Path(lines[0].split(" ", 1)[1])
        wt = self.state / "worktree"
        if wt.exists():
            run("worktree", "prune")
        git("worktree", "add", "-q", str(wt), BRANCH)
        return wt

    def pending(self) -> Optional[dict]:
        return json.loads(self.pending_file.read_text()) if self.pending_file.exists() else None


def exported(rev: Optional[str], paths: Optional[List[str]] = None) -> Set[str]:
    """Paths `git archive` would include from `rev` (limited to `paths` if given)."""
    if rev is None or paths == []:
        return set()
    # zip, not tar: when every path asked about is export-ignore, git's tar is a lone pax header
    # that Python's tarfile rejects, while an empty zip reads fine. -0 = store, don't compress.
    data = run("--literal-pathspecs", "archive", "--format=zip", "-0", rev, "--", *(paths or [])).stdout
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return {n for n in zf.namelist() if not n.endswith("/")}


def short(sha: str) -> str:
    return sha[:10]


def subject(sha: str) -> str:
    return git("log", "-1", "--format=%s", sha).strip()


# --- commands -----------------------------------------------------------------------------------

def cmd_init(repo: Repo, a: argparse.Namespace) -> None:
    if repo.has_release():
        raise Fail(f"'{BRANCH}' already exists ({short(git('rev-parse', REF).strip())}); nothing to do")
    sha = git("rev-parse", "--verify", f"{a.from_ref}^{{commit}}").strip()
    keep = exported(sha)
    drop = [p for p in nul_list(git("ls-tree", "-r", "-z", "--name-only", sha)) if p not in keep]
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(d) / "index"))
        git("read-tree", sha, env=env)
        if drop:
            git("update-index", "--force-remove", "-z", "--stdin", input="\0".join(drop).encode() + b"\0", env=env)
        tree = git("write-tree", env=env).strip()
    msg = f"Release base: snapshot of {a.from_ref}\n\n{subject(sha)}\n\nSnapshot-of: {sha}\n"
    commit = git("commit-tree", tree, "-F", "-", input=msg.encode()).strip()
    git("update-ref", REF, commit, "")
    print(f"Created '{BRANCH}' at {short(commit)}: {len(keep)} files from {a.from_ref} ({short(sha)}).")
    if drop:
        print(f"Left out {len(drop)} export-ignore files:")
        for p in drop[:15]:
            print(f"  {p}")
        if len(drop) > 15:
            print(f"  ... and {len(drop) - 15} more")
    print("Next: publish.py list   (commits after the snapshot you can pick)")


def print_candidates(rows: List[Tuple[str, str, str]], source: str) -> None:
    if not rows:
        print(f"Nothing to pick: every commit on {source} after the snapshot is released or skipped.")
        return
    print(f"Commits on {source} not on '{BRANCH}' (oldest first):")
    for i, (sha, date, subj) in enumerate(rows, 1):
        print(f"  {i:3}  {short(sha)}  {date}  {subj}")


def cmd_list(repo: Repo, a: argparse.Namespace) -> None:
    repo.need_release()
    print_candidates(repo.candidates(a.source), a.source)


def cmd_status(repo: Repo, a: argparse.Namespace) -> None:
    repo.need_release()
    tip = git("rev-parse", REF).strip()
    n = git("rev-list", "--count", REF).strip()
    print(f"'{BRANCH}': {short(tip)} {subject(tip)}  ({n} commits, snapshot of {short(repo.snapshot())})")
    tags = repo.published_tags()
    if tags:
        unpublished = git("log", "--format=  %h %s", f"{tags[-1]}..{REF}").rstrip()
        print(f"Last published: {tags[-1]}" + (f"; not yet published:\n{unpublished}" if unpublished
                                                  else "; nothing new since"))
    else:
        print("Never published.")
    p = repo.pending()
    if p:
        print(f"\nA pick is waiting on a conflict: {short(p['sha'])} {subject(p['sha'])}")
        print(f"  resolve in {p['worktree']}, `git add` the files, then publish.py continue  (or publish.py abort)")
    print()
    print_candidates(repo.candidates(a.source), a.source)


def parse_selection(tokens: List[str], rows: List[Tuple[str, str, str]]) -> List[str]:
    shas = [r[0] for r in rows]
    chosen: List[str] = []
    for tok in " ".join(tokens).replace(",", " ").split():
        if tok.lower() == "all":
            chosen += shas
        elif re.fullmatch(r"\d+(-\d+)?", tok):
            lo, _, hi = tok.partition("-")
            lo_i, hi_i = int(lo), int(hi or lo)
            if not (1 <= lo_i <= hi_i <= len(rows)):
                raise Fail(f"'{tok}' is outside the list (1-{len(rows)})")
            chosen += shas[lo_i - 1:hi_i]
        else:
            r = run("rev-parse", "--verify", "-q", f"{tok}^{{commit}}", check=False)
            if r.returncode:
                raise Fail(f"'{tok}' is neither a list number nor a commit")
            chosen.append(r.stdout.decode().strip())
    order = {s: i for i, s in enumerate(shas)}
    seen: Set[str] = set()
    uniq = [s for s in chosen if not (s in seen or seen.add(s))]
    # Listed commits go oldest-first (their parents come first); extra commits keep the given order.
    return sorted((s for s in uniq if s in order), key=order.get) + [s for s in uniq if s not in order]


def apply_one(repo: Repo, wt: Path, sha: str) -> str:
    """Apply `sha` (minus unpublished paths) in the release worktree. Returns 'ok', 'empty' or 'conflict'."""
    parents = git("rev-list", "--parents", "-n", "1", sha).split()[1:]
    if len(parents) > 1:
        raise Fail(f"{short(sha)} is a merge; pick the commits it brings in instead")
    parent = parents[0] if parents else None
    f = nul_list(git("diff-tree", "--no-commit-id", "-r", "--no-renames", "-z", "--name-status", "--root", sha))
    changes = list(zip(f[0::2], f[1::2]))
    published = exported(sha, [p for st, p in changes if st != "D"]) | \
        exported(parent, [p for st, p in changes if st == "D"])
    keep = [p for _, p in changes if p in published]
    dropped = [p for _, p in changes if p not in published]
    if dropped:
        print(f"    leaving out {len(dropped)} unpublished path(s): {', '.join(dropped[:5])}"
              + (" ..." if len(dropped) > 5 else ""))
    if not keep:
        return "empty"
    patch = run("--literal-pathspecs", "diff", "--binary", "--full-index", "--no-renames",
                parent or EMPTY_TREE, sha, "--", *keep).stdout
    r = run("apply", "--3way", "--index", "--whitespace=nowarn", cwd=wt, input=patch, check=False)
    if r.returncode:
        sys.stdout.write(r.stderr.decode(errors="replace"))
        return "conflict"
    if run("diff", "--cached", "--quiet", cwd=wt, check=False).returncode == 0:
        return "empty"
    commit_as(wt, sha)
    return "ok"


def commit_as(wt: Path, sha: str) -> None:
    name, email, date, body = git("log", "-1", "--format=%an%x00%ae%x00%aD%x00%B", sha).split("\0", 3)
    msg = body.rstrip() + f"\n\n(cherry picked from commit {sha})\n"
    env = dict(os.environ, GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email, GIT_AUTHOR_DATE=date)
    r = run("commit", "-q", "-F", "-", cwd=wt, input=msg.encode(), env=env, check=False)
    if r.returncode:   # e.g. a commit hook refused it; leave the change staged for a look
        raise Fail(f"commit of {short(sha)} failed in {wt}:\n{(r.stderr or r.stdout).decode(errors='replace')}")


def pick_queue(repo: Repo, wt: Path, queue: List[str]) -> None:
    for i, sha in enumerate(queue):
        print(f"  {short(sha)}  {subject(sha)}")
        result = apply_one(repo, wt, sha)
        if result == "empty":
            repo.add_skip(sha, "nothing publishable")
            print("    nothing left to publish in it; marked as skipped")
        elif result == "conflict":
            repo.state.mkdir(parents=True, exist_ok=True)
            repo.pending_file.write_text(json.dumps({"sha": sha, "queue": queue[i + 1:], "worktree": str(wt)}))
            unmerged = git("diff", "--name-only", "--diff-filter=U", cwd=wt).split()
            raise Fail(f"conflict picking {short(sha)}"
                       + (f" in: {', '.join(unmerged)}" if unmerged else "")
                       + f"\nResolve the files in {wt}, `git add` them, then: publish.py continue"
                       + "\nOr drop this pick (and the rest of this batch): publish.py abort")
    tip = git("rev-parse", REF).strip()
    print(f"'{BRANCH}' is now at {short(tip)}. Next: publish.py bundle")


def cmd_pick(repo: Repo, a: argparse.Namespace) -> None:
    repo.need_release()
    if repo.pending():
        raise Fail("a pick is waiting on a conflict: publish.py continue, or publish.py abort")
    rows = repo.candidates(a.source)
    tokens = a.commits
    if not tokens:
        print_candidates(rows, a.source)
        if not rows:
            return
        if not sys.stdin.isatty():
            raise Fail("say which commits: publish.py pick 1 3-5 | all | <sha>...")
        tokens = [input("\nPick which? (e.g. 1 3-5, all; empty cancels): ")]
    queue = parse_selection(tokens, rows)
    if not queue:
        print("Nothing picked.")
        return
    done = repo.picked()
    again = [s for s in queue if s in done]
    if again:
        raise Fail(f"already on '{BRANCH}': {', '.join(short(s) for s in again)}")
    wt = repo.worktree()
    if git("status", "--porcelain", "--untracked-files=no", cwd=wt).strip():
        raise Fail(f"the release worktree {wt} has uncommitted changes; commit or reset them first")
    print(f"Picking {len(queue)} commit(s) onto '{BRANCH}' (in {wt}):")
    pick_queue(repo, wt, queue)


def cmd_continue(repo: Repo, a: argparse.Namespace) -> None:
    p = repo.pending()
    if not p:
        raise Fail("no pick is waiting")
    wt = Path(p["worktree"])
    if git("diff", "--name-only", "--diff-filter=U", cwd=wt).strip():
        raise Fail(f"still unresolved in {wt}:\n{git('diff', '--name-only', '--diff-filter=U', cwd=wt)}"
                   "fix them and `git add` them first")
    if run("diff", "--cached", "--quiet", cwd=wt, check=False).returncode == 0:
        repo.add_skip(p["sha"], "empty after conflict resolution")
        print(f"  {short(p['sha'])}: nothing staged, marked as skipped")
    else:
        commit_as(wt, p["sha"])
        print(f"  {short(p['sha'])}  {subject(p['sha'])}")
    repo.pending_file.unlink()
    pick_queue(repo, wt, p["queue"])


def cmd_abort(repo: Repo, a: argparse.Namespace) -> None:
    p = repo.pending()
    if not p:
        raise Fail("no pick is waiting")
    wt = Path(p["worktree"])
    git("reset", "-q", "--hard", "HEAD", cwd=wt)
    repo.pending_file.unlink()
    print(f"Dropped the pick of {short(p['sha'])}" + (f" and {len(p['queue'])} queued after it" if p["queue"] else "")
          + f"; '{BRANCH}' keeps the picks made before it.")


def cmd_skip(repo: Repo, a: argparse.Namespace) -> None:
    repo.need_release()
    for tok in a.commits:
        sha = git("rev-parse", "--verify", f"{tok}^{{commit}}").strip()
        repo.add_skip(sha, a.reason or "skipped by hand")
        print(f"  skipped {short(sha)}  {subject(sha)}")


def scan(repo: Repo, denylist: Path) -> List[str]:
    """Reasons not to publish. Matching text is never printed: only where it is."""
    problems = []
    tree = set(nul_list(git("ls-tree", "-r", "-z", "--name-only", REF)))
    leaked = sorted(tree - exported(REF))
    if leaked:
        problems.append(f"export-ignore paths are on '{BRANCH}': {', '.join(leaked[:10])}")
    if not denylist.exists():
        print(f"warning: no {denylist}; the release was not scanned for names that must not leave.")
        return problems
    pats = [ln.strip() for ln in denylist.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not pats:
        return problems
    r = run("grep", "-I", "-l", "-i", "-E", "-f", str(denylist), REF, check=False)
    files = [ln.split(":", 1)[1] for ln in r.stdout.decode(errors="replace").splitlines() if ":" in ln]
    if files:
        problems.append(f"denylisted text in {len(files)} file(s): {', '.join(files[:20])}")
    rx = [re.compile(p, re.I) for p in pats]
    log = git("log", "--format=%H%x00%an <%ae>%x00%B%x00%x01", REF)
    bad = []
    for entry in log.split("\x01"):
        parts = entry.strip("\n").split("\0")
        if len(parts) >= 3 and any(x.search(parts[1] + "\n" + parts[2]) for x in rx):
            bad.append(short(parts[0]))
    if bad:
        problems.append(f"denylisted text in commit message/author of: {', '.join(bad)}")
    return problems


def cmd_bundle(repo: Repo, a: argparse.Namespace) -> None:
    repo.need_release()
    if repo.pending():
        raise Fail("a pick is waiting on a conflict: publish.py continue, or publish.py abort")
    denylist = Path(a.denylist) if a.denylist else repo.top / DENYLIST
    problems = scan(repo, denylist)
    if problems:
        for p in problems:
            print(f"refusing: {p}", file=sys.stderr)
        if not a.force:
            raise Fail("fix these on the release branch (or rerun with --force)")
    out = Path(a.out) if a.out else repo.top / DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    git("bundle", "create", str(out), REF)
    git("bundle", "verify", "-q", str(out))
    tags = repo.published_tags()
    tip = git("rev-parse", REF).strip()
    new = git("log", "--format=  %h %s", f"{tags[-1]}..{REF}" if tags else REF).rstrip()
    # Time sorts the tags; the commit id keeps two publishes within one second apart.
    tag = TAG_PREFIX + time.strftime("%Y%m%d-%H%M%S") + "-" + tip[:7]
    if not tags or git("rev-parse", tags[-1] + "^{commit}").strip() != tip:
        git("tag", tag, REF)
    else:
        tag = tags[-1]
    size = out.stat().st_size / 2**20
    print(f"Wrote {out} ({size:.1f} MiB): '{BRANCH}' at {short(tip)}, tagged {tag}.")
    print(("New since the last publish:\n" if tags else "Contents:\n") + (new or "  (nothing new)"))
    print(f"""
Upload it as a new version of the same Confluence attachment. On the receiving side:
  first time:  git clone -b {BRANCH} {out.name} databricks-air-lab
  updates:     git -C databricks-air-lab pull <path-to-the-new>/{out.name} {BRANCH}""")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="publish.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True   # (the keyword needs 3.7)
    p = sub.add_parser("init", help="start the release branch from a snapshot of a ref")
    p.add_argument("--from", dest="from_ref", required=True, help="branch or commit to snapshot, e.g. main")
    for name, help_ in (("list", "commits you can pick"), ("status", "release state, then the pick list")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--from", dest="source", default="HEAD", help="branch to pick from (default: current)")
    p = sub.add_parser("pick", help="apply chosen commits onto the release branch")
    p.add_argument("commits", nargs="*", help="list numbers (1 3-5), 'all', or commits; none = choose interactively")
    p.add_argument("--from", dest="source", default="HEAD", help="branch to pick from (default: current)")
    sub.add_parser("continue", help="finish a pick after resolving its conflict")
    sub.add_parser("abort", help="drop a conflicted pick and the rest of its batch")
    p = sub.add_parser("skip", help="never offer these commits again")
    p.add_argument("commits", nargs="+")
    p.add_argument("--reason", default="")
    p = sub.add_parser("bundle", help="check the release branch and write the bundle file")
    p.add_argument("--out", help=f"bundle path (default: <checkout>/{DEFAULT_OUT})")
    p.add_argument("--denylist", help=f"regex-per-line file to scan for (default: <checkout>/{DENYLIST})")
    p.add_argument("--force", action="store_true", help="write the bundle despite scan problems")
    a = ap.parse_args(argv)
    try:
        {"init": cmd_init, "list": cmd_list, "status": cmd_status, "pick": cmd_pick, "continue": cmd_continue,
         "abort": cmd_abort, "skip": cmd_skip, "bundle": cmd_bundle}[a.cmd](Repo(), a)
    except Fail as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\ncancelled", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
