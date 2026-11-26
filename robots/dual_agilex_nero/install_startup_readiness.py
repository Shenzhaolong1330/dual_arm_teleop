"""Patch the deployed server without importing it or connecting to hardware."""
import argparse
import hashlib
from pathlib import Path
import shutil


def patch_source(source):
    marker = "from startup_readiness import require_arm_ready"
    if marker in source:
        result = source
    else:
        result = _patch_readiness(source, marker)
    updated = marker+", prepare_arm_for_startup"
    if updated not in result:
        result = result.replace(marker, updated, 1)
    for side in ("left", "right"):
        call = f'            prepare_arm_for_startup(self.{side}_robot, "{side}")\n'
        if call in result:
            continue
        before = f"            _set_nero_control_mode(self.{side}_robot, self.{side}_nero_fw)"
        if result.count(before) != 1:
            raise ValueError(f"Unrecognized {side} mode setup")
        result = result.replace(before, call+before, 1)
    compile(result, "nero_startup_readiness_patch", "exec")
    return result


def _patch_readiness(source, marker):
    result = source
    for side in ("left", "right"):
        before = f"            if self.auto_home:\n                self.{side}_robot_go_home()"
        after = (f'            require_arm_ready(self.{side}_robot, "{side}")\n' + before)
        if result.count(before) != 1:
            raise ValueError(f"Unrecognized {side} startup layout")
        result = result.replace(before, after, 1)
        before = f'            log.error(f"[SERVER] Failed to connect to {side} arm: {{e}}")'
        if result.count(before) != 1:
            raise ValueError(f"Unrecognized {side} connection handler")
        result = result.replace(before, before + "\n            raise", 1)
    # 6 is also the ordinary disabled/braked state. Allow an explicit reset to
    # attempt enable, but keep the existing verified-enable gate before MoveJ.
    before = "        elif status.msg.arm_status != 0:\n            raise RuntimeError(f\"{side}: arm fault {status.msg.arm_status}; no home target sent\")"
    after = before.replace("status.msg.arm_status != 0", "status.msg.arm_status not in (0, 6)")
    if result.count(before) != 1:
        raise ValueError("Unrecognized reset readiness gate")
    result = result.replace(before, after, 1)
    result = marker + "\n" + result
    compile(result, "nero_startup_readiness_patch", "exec")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    old = args.server.read_text()
    new = patch_source(old)
    print(f"changed={old != new}; hardware_connected=False")
    if args.apply:
        if old != new:
            backup = args.server.with_name(args.server.name+".before-startup-readiness-"
                                          +hashlib.sha256(old.encode()).hexdigest()[:12])
            if backup.exists() and backup.read_text() != old:
                raise FileExistsError(f"Refusing to overwrite {backup}")
            if not backup.exists():
                shutil.copy2(args.server, backup)
        destination = args.server.with_name("startup_readiness.py")
        module = Path(__file__).with_name("startup_readiness.py")
        if destination.exists() and destination.read_bytes() != module.read_bytes():
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()[:12]
            backup = destination.with_name(destination.name+".before-"+digest)
            if not backup.exists():
                shutil.copy2(destination, backup)
        if module.resolve() != destination.resolve():
            shutil.copy2(module, destination)
        if old != new:
            args.server.write_text(new)


if __name__ == "__main__":
    main()
