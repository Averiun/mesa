#!/usr/bin/env python3
"""Run borealis-gpu-model's tla/trace/compare.py with record.sh sandboxed inside Docker.

The recording container holds only the compiled driver libraries, record.sh, and
the access-layer harness, with --network=none, --read-only, dropped capabilities,
and no credentials or .tla/.cfg model files mounted. Trace parsing and TLC model
checking run on the host outside the container.
"""
import argparse
import contextlib
import io
import os
import shutil
import subprocess
import sys
import uuid


def _validate_token(name, value):
    if not value or any(c in value for c in "/\\\0 \t\n\r"):
        raise ValueError(f"invalid {name}: {value!r}")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--old-driver", required=True)
    parser.add_argument("--new-driver", required=True)
    parser.add_argument("--sandbox-container", required=True)
    parser.add_argument("--sandbox-out", required=True)
    parser.add_argument("--chips", required=True)
    parser.add_argument("--baseline-cache", required=True)
    parser.add_argument("--baseline-key", required=True)
    parser.add_argument("--markdown-out", required=True)
    parser.add_argument("--format", dest="fmt", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)

    model_dir = os.path.abspath(args.model_dir)
    trace_dir = os.path.join(model_dir, "tla", "trace")
    old_driver = os.path.abspath(args.old_driver)
    new_driver = os.path.abspath(args.new_driver)
    sandbox_out = os.path.abspath(args.sandbox_out)
    os.makedirs(sandbox_out, exist_ok=True)

    driver_map = {
        old_driver: "/drv-old",
        new_driver: "/drv-new",
    }

    sys.path.insert(0, trace_dir)
    import compare  # noqa: E402
    import selftest  # noqa: E402
    import windows  # noqa: E402

    real_run = subprocess.run
    host_progs = os.path.abspath(os.path.join(selftest.B, "progs"))

    def sandboxed_subprocess_run(cmd, *pargs, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and os.path.abspath(str(cmd[0])) == host_progs:
            exec_cmd = [
                "docker", "exec", args.sandbox_container,
                "/rec/build/progs", *[str(x) for x in cmd[1:]],
            ]
            clean_kwargs = {k: v for k, v in kwargs.items() if k != "env"}
            return real_run(exec_cmd, *pargs, **clean_kwargs)
        return real_run(cmd, *pargs, **kwargs)

    def sandboxed_record(driver, _out, case, skip, chip, **env):
        driver_abs = os.path.abspath(driver)
        container_drv = driver_map.get(driver_abs)
        if container_drv is None:
            return f"unexpected driver directory: {driver_abs}"
        _validate_token("case", str(case))
        _validate_token("chip", str(chip))
        skip_s = str(int(skip))

        rel = f"run-{uuid.uuid4().hex}"
        host_run_dir = os.path.join(sandbox_out, rel)
        os.makedirs(host_run_dir, exist_ok=False)

        env_flags = []
        for k, v in env.items():
            if k in ("PLAIN", "STATS", "LIMIT", "MAX_MB", "MAX_SUBMITS", "AGX_MESA_DEBUG", "STOCK"):
                env_flags.extend(["-e", f"{k}={v}"])

        exec_cmd = [
            "docker", "exec", *env_flags, args.sandbox_container,
            "bash", "/rec/record.sh",
            container_drv, f"/out/{rel}", str(chip),
            "--", "/rec/build/progs", str(case), skip_s,
        ]
        try:
            r = real_run(exec_cmd, capture_output=True, text=True)
            if r.returncode:
                return (r.stderr or r.stdout).strip() or f"sandbox record exited {r.returncode}"
            chip_dir = os.path.join(host_run_dir, str(chip))
            t = windows.Trace(chip_dir, str(chip))
            needs = windows.dependencies(t)
            return t, needs, [windows.window(t, n, x) for n in needs for x in (False, True)]
        except SystemExit as e:
            return str(e)
        finally:
            shutil.rmtree(host_run_dir, ignore_errors=True)

    selftest.record = sandboxed_record
    compare.subprocess.run = sandboxed_subprocess_run

    compare_argv = [
        old_driver,
        new_driver,
        "--chips", args.chips,
        "--baseline-cache", os.path.abspath(args.baseline_cache),
        "--baseline-key", args.baseline_key,
        "--format", args.fmt,
    ]

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = compare.main(compare_argv)

    os.makedirs(os.path.dirname(os.path.abspath(args.markdown_out)), exist_ok=True)
    with open(args.markdown_out, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())

    return int(rc)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
