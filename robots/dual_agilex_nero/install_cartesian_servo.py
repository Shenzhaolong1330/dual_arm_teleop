"""Deploy the opt-in Nero servo without importing/starting the robot server."""
from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import shutil

HOOK = "from cartesian_servo import install_server as _install_cartesian_servo\n_install_cartesian_servo(NeroDualArmServer)\n\n"


def patch_source(source):
    if HOOK in source:
        return source
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NeroDualArmServer")
    if not any(isinstance(n, ast.Name) and n.id == "PhysicalProtocolMixin" for n in cls.bases):
        raise ValueError("Install/review the v2 physical protocol first")
    main = next(n for n in tree.body if isinstance(n, ast.If)
                and isinstance(n.test, ast.Compare) and ast.unparse(n.test) == "__name__ == '__main__'")
    lines = source.splitlines(keepends=True)
    lines.insert(main.lineno - 1, HOOK)
    result = "".join(lines)
    compile(result, "patched_nero_servo", "exec")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    old = args.server.read_text()
    new = patch_source(old)
    if not args.server.with_name("physical_protocol.py").is_file():
        raise FileNotFoundError("The audited v2 physical_protocol.py must already be installed")
    digest = hashlib.sha256(old.encode()).hexdigest()
    print(f"source_sha256={digest}; changed={old != new}; service_start=False; default=legacy")
    if args.apply:
        if old != new:
            backup = args.server.with_name(args.server.name + ".before-servo-" + digest[:12])
            if backup.exists() and backup.read_text() != old:
                raise FileExistsError(backup)
            if not backup.exists():
                shutil.copy2(args.server, backup)
        for name in ("cartesian_servo.py", "ik_direct.py"):
            module = Path(__file__).with_name(name)
            destination = args.server.with_name(name)
            if module.resolve() != destination.resolve():
                if destination.exists() and destination.read_bytes() != module.read_bytes():
                    module_hash = hashlib.sha256(destination.read_bytes()).hexdigest()[:12]
                    shutil.copy2(destination, destination.with_name(name + ".before-servo-" + module_hash))
                shutil.copy2(module, destination)
        if old != new:
            temporary = args.server.with_suffix(".servo.tmp")
            temporary.write_text(new)
            temporary.replace(args.server)


if __name__ == "__main__":
    main()
