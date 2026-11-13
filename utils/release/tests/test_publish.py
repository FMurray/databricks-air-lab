"""End-to-end check of publish.py in a scratch repo: init, list, pick (incl. a conflict), skip,
bundle (incl. the denylist refusal), then clone and pull from the bundle like the receiving side.

    python3 utils/release/tests/test_publish.py

Git runs with an empty global config, so your hooks, signing and aliases don't apply. Stdlib only.
"""
from typing import Dict, List, Optional, Set, Tuple

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PUBLISH = Path(__file__).resolve().parents[1] / "publish.py"


class PublishFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="publish-test-"))
        cfg = self.tmp / "gitconfig"
        cfg.write_text("[user]\n\tname = Tester\n\temail = tester@example.com\n[init]\n\tdefaultBranch = main\n")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=str(cfg), GIT_CONFIG_NOSYSTEM="1")
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.write(".gitattributes", "receipts.db export-ignore\nartifacts/ export-ignore\n")
        self.write(".gitignore", "docs/private/\ndist/\n")
        self.write("notes.txt", "one\ntwo\nthree\n")
        self.write("receipts.db", "internal v1\n")
        self.write("artifacts/run1.json", "{}\n")
        self.commit("base")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # helpers ------------------------------------------------------------------------------------
    def git(self, *args: str, cwd: Optional[Path] = None) -> str:
        r = subprocess.run(["git", *args], cwd=cwd or self.repo, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(r.returncode, 0, f"git {args}: {r.stderr}")
        return r.stdout

    def write(self, rel: str, text: str) -> None:
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)
        return self.git("rev-parse", "HEAD").strip()

    def publish(self, *args: str, ok: bool = True, stdin: Optional[str] = None) -> subprocess.CompletedProcess:
        r = subprocess.run([sys.executable, str(PUBLISH), *args], cwd=self.repo, env=self.env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, input=stdin)
        if ok:
            self.assertEqual(r.returncode, 0, f"publish {args}:\n{r.stdout}\n{r.stderr}")
        else:
            self.assertNotEqual(r.returncode, 0, f"publish {args} should fail:\n{r.stdout}")
        return r

    def release_files(self) -> Set[str]:
        return set(self.git("ls-tree", "-r", "--name-only", "release").split())

    def candidates(self) -> List[str]:
        out = self.publish("list").stdout
        # rows look like "    1  <sha>  <date>  <subject>"
        return [ln.split(None, 3)[3] for ln in out.splitlines() if ln.strip()[:1].isdigit()]

    # the flow -----------------------------------------------------------------------------------
    def test_end_to_end(self) -> None:
        r = self.publish("init", "--from", "main")
        self.assertIn("Left out 2 export-ignore files", r.stdout)
        self.assertEqual(self.release_files(), {".gitattributes", ".gitignore", "notes.txt"})
        self.publish("init", "--from", "main", ok=False)                    # only once

        self.write("notes.txt", "one\nTWO\nthree\n")
        self.write("receipts.db", "internal v2\n")
        c1 = self.commit("edit notes and receipts")
        self.write("tool.sh", "#!/bin/sh\necho hi\n")
        c2 = self.commit("add tool")
        self.write("receipts.db", "internal v3\n")
        self.commit("receipts only")
        self.write("notes.txt", "one\nTWO\nthree!\n")
        c4 = self.commit("tweak line three")
        self.write("notes.txt", "one\nTWO\nTHREE\n")
        c5 = self.commit("shout line three")
        self.write("scratch.txt", "wip\n")
        c6 = self.commit("scratch, never to publish")

        self.assertEqual(self.candidates(), ["edit notes and receipts", "add tool", "receipts only",
                                             "tweak line three", "shout line three", "scratch, never to publish"])
        self.publish("skip", c6)

        # Pick by number; out-of-order selection is applied oldest first. #3 has nothing publishable.
        r = self.publish("pick", "3", "2 1")
        self.assertIn("leaving out 1 unpublished path(s): receipts.db", r.stdout)
        self.assertIn("nothing left to publish in it; marked as skipped", r.stdout)
        log = self.git("log", "--format=%s", "release").split("\n")
        self.assertEqual(log[:3], ["add tool", "edit notes and receipts", "Release base: snapshot of main"])
        self.assertEqual(self.release_files(), {".gitattributes", ".gitignore", "notes.txt", "tool.sh"})
        self.assertIn(f"(cherry picked from commit {c2})", self.git("log", "-1", "--format=%B", "release"))
        self.assertEqual(self.candidates(), ["tweak line three", "shout line three"])
        self.publish("pick", c1, ok=False)                                   # already released

        # c5 without c4 conflicts; abort leaves release where it was.
        before = self.git("rev-parse", "release").strip()
        r = self.publish("pick", c5, ok=False)
        self.assertIn("conflict picking", r.stderr)
        self.publish("pick", "1", ok=False)                                  # blocked while pending
        self.publish("bundle", ok=False)
        self.publish("abort")
        self.assertEqual(self.git("rev-parse", "release").strip(), before)

        # Now conflict, resolve by hand, continue.
        r = self.publish("pick", c5, ok=False)
        wt = Path(r.stderr.split("Resolve the files in ")[1].split(",")[0])
        (wt / "notes.txt").write_text("one\nTWO\nTHREE\n")
        self.git("add", "notes.txt", cwd=wt)
        self.publish("continue")
        self.assertEqual(self.git("show", "release:notes.txt"), "one\nTWO\nTHREE\n")
        self.publish("skip", c4)
        self.assertEqual(self.candidates(), [])
        self.assertEqual(self.git("status", "--porcelain"), "")              # your checkout is untouched

        # Denylist: refuses while a released file mentions a listed name.
        (self.repo / "docs/private").mkdir(parents=True)
        (self.repo / "docs/private/release-denylist.txt").write_text("# names that must not leave\nhi$\n")
        r = self.publish("bundle", ok=False)
        self.assertIn("denylisted text in 1 file(s): tool.sh", r.stderr)
        self.assertNotIn("echo hi", r.stderr + r.stdout)                     # never echoes the match
        (self.repo / "docs/private/release-denylist.txt").write_text("acme\n")
        r = self.publish("bundle")
        out = self.repo / "dist/air-lab.bundle"
        self.assertTrue(out.exists())
        self.assertIn("tagged published/", r.stdout)

        # Receiving side: clone, then pull a later bundle.
        dest = self.tmp / "theirs"
        self.git("clone", "-q", "-b", "release", str(out), str(dest), cwd=self.tmp)
        self.assertEqual(set(self.git("ls-files", cwd=dest).split()),
                         {".gitattributes", ".gitignore", "notes.txt", "tool.sh"})
        self.assertEqual(self.git("log", "--format=%s", cwd=dest).count("\n"), 4)

        self.write("tool.sh", "#!/bin/sh\necho hello\n")
        self.commit("friendlier tool")
        self.publish("pick", "all")
        later = self.tmp / "download" / "air-lab.bundle"
        r = self.publish("bundle", "--out", str(later))
        self.assertIn("friendlier tool", r.stdout.split("New since the last publish:")[1])
        self.git("pull", "-q", "--ff-only", str(later), "release", cwd=dest)
        self.assertEqual((dest / "tool.sh").read_text(), "#!/bin/sh\necho hello\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
