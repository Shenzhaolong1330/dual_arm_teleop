"""Build the read-only arm64 Quest tracker with the Android NDK and Khronos AAR."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

SOURCE = Path(__file__).resolve().parent
AAR_SHA256 = "8495a9cb5f792d53effbee25825557227dee2192f15455fbd2214037d0d3b97c"


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ndk", "build-tools", "android-jar", "openxr-aar", "keystore", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    if hashlib.sha256(args.openxr_aar.read_bytes()).hexdigest() != AAR_SHA256:
        parser.error("Expected the published Khronos OpenXR Android loader 1.1.53 AAR")
    toolchain = args.ndk / "toolchains/llvm/prebuilt/linux-x86_64/bin"
    glue = args.ndk / "sources/android/native_app_glue"
    signer = [args.java, "-jar", args.build_tools / "lib/apksigner.jar"]
    with tempfile.TemporaryDirectory(prefix="quest-optical-build-") as folder:
        work = Path(folder)
        with ZipFile(args.openxr_aar) as aar:
            aar.extractall(work)
        library = work / "jni/arm64-v8a/libopenxr_loader.so"
        includes = work / "prefab/modules/headers/include"
        run(toolchain / "aarch64-linux-android26-clang", "-O2", "-fPIC", "-c",
            glue / "android_native_app_glue.c", "-I", glue, "-o", work / "glue.o")
        native = work / "libquest_reader.so"
        run(toolchain / "aarch64-linux-android26-clang++", "-std=c++17", "-O2", "-fPIC",
            "-shared", "-static-libstdc++", "-Wall", "-Wextra", "-Werror=return-type",
            "-Wno-missing-field-initializers", "-I", includes, "-I", glue,
            SOURCE / "reader.cpp", work / "glue.o", library, "-landroid", "-llog",
            "-lEGL", "-lGLESv3", "-Wl,-z,max-page-size=16384", "-Wl,--no-undefined",
            "-Wl,-u,ANativeActivity_onCreate", "-o", native)
        run(toolchain / "llvm-strip", "--strip-unneeded", native)
        unsigned = work / "unsigned.apk"
        run(args.build_tools / "aapt2", "link", "-o", unsigned, "-I", args.android_jar,
            "--manifest", SOURCE / "AndroidManifest.xml")
        with ZipFile(unsigned, "a", compression=ZIP_DEFLATED) as apk:
            apk.write(library, "lib/arm64-v8a/libopenxr_loader.so")
            apk.write(native, "lib/arm64-v8a/libquest_reader.so")
            for filename, target in ((SOURCE / "LICENSE-probe", "probe-MIT.txt"),
                                     (work / "META-INF/LICENSE", "OpenXR.txt"),
                                     (args.ndk / "NOTICE", "NDK.txt"),
                                     (args.ndk / "NOTICE.toolchain", "NDK-toolchain.txt")):
                if filename.exists():
                    apk.write(filename, f"assets/licenses/{target}")
        aligned = work / "aligned.apk"
        run(args.build_tools / "zipalign", "-f", "4", unsigned, aligned)
        signed = work / "signed.apk"
        run(*signer, "sign", "--ks", args.keystore, "--ks-key-alias", "androiddebugkey",
            "--ks-pass", "pass:android", "--key-pass", "pass:android", "--out", signed, aligned)
        run(*signer, "verify", "--verbose", signed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(signed, args.output)
        print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
