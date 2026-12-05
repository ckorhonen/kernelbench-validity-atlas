"""s143 — self-test for the supplement builder's ownership guard (round-20 repair).

Prereg (frozen before any run): the desk rejection of cVda6EGlnjLJ7nwM says `reset_out()` erases a
directory because the process runs in a git work tree, not because this builder created it. The repair
makes ownership content-proven: deletion requires a `.build_output` marker naming this builder (and, in
the JSON form, the same absolute path). This file exercises the guard directly, before the build that
ships it, on seven cases. Each case states its expected outcome here and asserts it:

  1 FOREIGN_NOMARKER   a non-empty directory with no marker must NOT be deleted; SystemExit, files intact.
  2 FOREIGN_OTHER      a marker naming another builder must NOT grant deletion; SystemExit, files intact.
  3 FOREIGN_OTHERPATH  a JSON marker naming this builder but a different path must NOT grant deletion.
  4 OURS_JSON          a JSON marker naming this builder and this path: directory is erased and re-claimed.
  5 OURS_LEGACY        the legacy prose marker ("written by <builder> ..."): erased (content names us).
  6 EMPTY              an empty unmarked directory is adopted, nothing erased, marker written.
  7 ABSENT             a missing directory is created with a marker.
  8 PACKAGE_CONTEXT    OUT == ROOT with no marker: nothing deleted, nothing created, no marker written.

A case that does not behave as stated fails the test. Exit 0 = guard behaves as the prose claims.
"""
import importlib.util, json, os, shutil, sys, tempfile

LAB = os.path.dirname(os.path.abspath(__file__))
BUILDERS = ["s57_supplement_build_v9.py", "s65_supplement_build_v19.py"]
MARKER = ".build_output"


def load(path):
    spec = importlib.util.spec_from_file_location("b_" + os.path.basename(path)[:8], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_case(m, out, root):
    m.OUT, m.ROOT = out, root
    m.PACKAGE_CONTEXT = (os.path.abspath(out) == os.path.abspath(root))
    m.REPO_BUILD = not m.PACKAGE_CONTEXT
    try:
        m.reset_out()
        return "ok"
    except SystemExit:
        return "refused"


def expect(name, got, want, detail=""):
    ok = got == want
    print("%-18s got=%-7s want=%-7s %s %s" % (name, got, want, "PASS" if ok else "FAIL", detail))
    return ok


def main():
    fails = 0
    tested = 0
    for builder in BUILDERS:
        path = os.path.join(LAB, builder)
        if not os.path.exists(path):
            print("skip %s (not shipped in this package)" % builder)
            continue
        tested += 1
        m = load(path)
        print("\n=== %s  BUILDER_ID=%s" % (builder, m.BUILDER_ID))
        base = tempfile.mkdtemp(prefix="guard_")
        try:
            def mk(name, files=("keep.txt",), marker=None):
                d = os.path.join(base, name)
                os.makedirs(d)
                for f in files:
                    open(os.path.join(d, f), "w").write("x")
                if marker is not None:
                    open(os.path.join(d, MARKER), "w").write(marker)
                return d

            # 1
            d = mk("foreign")
            fails += not expect("FOREIGN_NOMARKER", run_case(m, d, base), "refused")
            fails += not expect("  kept", os.path.exists(os.path.join(d, "keep.txt")), True)
            # 2
            d = mk("other", marker=json.dumps({"builder": "someone_else", "out": None}))
            fails += not expect("FOREIGN_OTHER", run_case(m, d, base), "refused")
            fails += not expect("  kept", os.path.exists(os.path.join(d, "keep.txt")), True)
            # 3
            d = mk("otherpath", marker=json.dumps({"builder": m.BUILDER_ID, "out": "/tmp/not/here"}))
            fails += not expect("FOREIGN_OTHERPATH", run_case(m, d, base), "refused")
            fails += not expect("  kept", os.path.exists(os.path.join(d, "keep.txt")), True)
            # 4
            d = mk("ours", marker=json.dumps({"builder": m.BUILDER_ID, "out": os.path.abspath(
                os.path.join(base, "ours")), "state": "complete"}))
            fails += not expect("OURS_JSON", run_case(m, d, base), "ok")
            fails += not expect("  erased", os.path.exists(os.path.join(d, "keep.txt")), False)
            fails += not expect("  remarked", json.load(open(os.path.join(d, MARKER)))["builder"], m.BUILDER_ID)
            # 5
            d = mk("legacy", marker="written by %s.py on a successful build\n" % m.BUILDER_ID)
            fails += not expect("OURS_LEGACY", run_case(m, d, base), "ok")
            fails += not expect("  erased", os.path.exists(os.path.join(d, "keep.txt")), False)
            # 6
            d = mk("empty", files=())
            fails += not expect("EMPTY", run_case(m, d, base), "ok")
            fails += not expect("  still there", os.path.isdir(d), True)
            fails += not expect("  claimed", os.path.exists(os.path.join(d, MARKER)), True)
            # 7
            d = os.path.join(base, "absent")
            fails += not expect("ABSENT", run_case(m, d, base), "ok")
            fails += not expect("  created", os.path.isdir(d), True)
            # 8 package context: OUT == ROOT, unmarked, non-empty
            d = mk("pkgroot")
            fails += not expect("PACKAGE_CONTEXT", run_case(m, d, d), "ok")
            fails += not expect("  kept", os.path.exists(os.path.join(d, "keep.txt")), True)
            fails += not expect("  no marker", os.path.exists(os.path.join(d, MARKER)), False)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    print("\nbuilders_tested=%d n_failed=%d" % (tested, fails))
    sys.exit(1 if (fails or not tested) else 0)


if __name__ == "__main__":
    main()
