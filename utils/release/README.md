# Publishing the repo as a git bundle

For environments with no shared git remote: you publish one file (`dist/air-lab.bundle`), hand it
over through whatever channel is allowed (e.g. a Confluence attachment), and the receiving side
clones and pulls from that file as if it were a remote.

What goes in is chosen commit by commit. A `release` branch with its own history collects the
commits you pick; the internal history before it is never in the bundle.

## Publishing (your side)

Run it from anywhere in your checkout (Python 3.6+, stdlib only):

```bash
utils/release/publish.py init --from main   # once: release starts as a snapshot of main's files
utils/release/publish.py list               # commits on the current branch not yet released, numbered
utils/release/publish.py pick               # shows the list, asks which (e.g. "1 3-5", "all", commit ids)
utils/release/publish.py pick 2 4           # ...or say so up front
utils/release/publish.py bundle             # scan, then write dist/air-lab.bundle, tag published/<time>
utils/release/publish.py status             # what's released, what's published, what's left to pick
```

Below, `publish.py` is short for `utils/release/publish.py`.

Then upload `dist/air-lab.bundle` as a **new version of the same attachment**, so the page link
stays the same and the old versions stay downloadable.

- **Pick from another branch** with `--from <branch>` on `list` / `pick`.
- **Picks never touch your checkout.** They're applied in a worktree under
  `.git/air-release/worktree`. Each released commit keeps its author and message, plus a
  `(cherry picked from commit <sha>)` line, which is how `list` knows it's done. A commit you
  cherry-pick onto `release` yourself with `git cherry-pick -x` counts as picked too.
- **`export-ignore` paths are never published.** Paths marked `export-ignore` in `.gitattributes`
  (the receipts in `experiments/mlflow.db` and `experiments/mlartifacts/`) are left out of the
  snapshot, and picks drop changes to them. A commit that only touches those paths is marked as
  skipped.
- **Commits you never want to publish:** `publish.py skip <commit>...` takes them off the list.
- **Conflicts.** A commit that depends on one you haven't picked may not apply. The pick stops
  and names the worktree. Fix the files there, `git add` them, then run `publish.py continue`. Or run
  `publish.py abort` to drop that pick and the rest of its batch.
- **Undoing a pick** before it's published: `git -C .git/air-release/worktree reset --hard HEAD~1`.
  After a publish, add a fixing commit instead, because receivers can only fast-forward.

### The scan before every bundle

`bundle` refuses to write the file if the release tree contains an `export-ignore` path. It also
refuses if any file, commit message or author matches a line of
**`docs/private/release-denylist.txt`** (gitignored; one case-insensitive extended regex per line,
`#` for comments). Put in it the names that must not leave: other customers, internal channels,
internal hostnames. The refusal names the files and commits but never prints the matching text.
Without the file you get a warning that nothing was scanned. `--force` writes the bundle anyway.

## Receiving (their side)

Git for Windows works; nothing else is needed.

```bash
git clone -b release air-lab.bundle databricks-air-lab          # first time
git -C databricks-air-lab pull C:/Users/me/Downloads/air-lab.bundle release   # each update
```

The clone remembers where the bundle file was. After that, `git pull` works as long as each new
version is saved over the same file; otherwise name the file as above. Browsers often save a
second download as `air-lab (1).bundle`. Each bundle is complete, so any version can also be
cloned from scratch.

Sending changes back works the same way in reverse. They run
`git bundle create back.bundle origin/release..HEAD` and share `back.bundle`. You run
`git fetch back.bundle HEAD:from-them`, review it, and cherry-pick what you want onto your branch.

## Tested

`tests/test_publish.py` runs the whole flow in a scratch repo: init, list, pick (including a conflict, then
abort and continue), skip, the denylist refusal, bundle, then clone and pull from the bundle.

```bash
python3 utils/release/tests/test_publish.py
```
