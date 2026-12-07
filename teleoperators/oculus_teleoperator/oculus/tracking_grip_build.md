# Build the Quest tracking-space reader

The patch applies to the bundled RAIL reader at commit `2cf70ab489348f68a25a40e0ce0878de3f587c3a`. The APK uses Meta's Controllers Only manifest declaration, retains the original `com.rail.oculus.teleop` package and supports legacy controller packets (`l/r` in headset coordinates and controller buttons). Protocol 2 exports physical tracked-remote grip poses (`lg/rg`) in local-floor coordinates when the SDK reports a current input, positional and orientation tracking capabilities, and both tracked and valid orientation and position. Each packet includes `trackingGripProtocol 2`, the system `recenterCount`, and, when a remote is present, `lRemote` or `rRemote` with its ID, capabilities, tracking status, input-ready flag, and pose timestamp in microseconds. [Meta input declarations](https://developers.meta.com/vr/essentials/app-compatibility/)

Use a Linux host with Git, unzip, Python 3, Java 17 on PATH, Android NDK r21e, Android Build Tools 30.0.3, Android SDK Platform 26, and the Oculus Mobile SDK 1.50.0 zip. Set `ANDROID_NDK_ROOT` and `ANDROID_BUILD_TOOLS` to the extracted tool directories, `ANDROID_PLATFORM_JAR` to the platform's `android.jar`, and `OVR_SDK_ZIP` to the downloaded SDK zip. [Oculus SDK 1.50](https://securecdn.oculus.com/binaries/download/?id=4643347799061523) · [Android NDK r21e](https://developer.android.com/ndk/downloads/older_releases) · [Android SDK packages](https://developer.android.com/tools/sdkmanager)

Run from the root of this teleop repository. Build in a scratch directory so the pinned reader checkout and its original APK remain available.

```bash
set -eu
reader_dir="$PWD/teleoperators/oculus_teleoperator/oculus/oculus_reader"
old_apk="$reader_dir/oculus_reader/APK/teleop-debug.apk"
patch_file="$reader_dir/../tracking_grip.patch"
work_dir=$(mktemp -d)
echo "ea9883294ae6465f09d581d6c50f2939fff00890e4b3ead8316caae83df26341  $old_apk" | sha256sum -c -
echo "3a5f2887f56f6439f84f30888c81257762e50d706dc8b9db2c203cc3a6abeded  $OVR_SDK_ZIP" | sha256sum -c -
unzip -q "$OVR_SDK_ZIP" -d "$work_dir/sdk"
mkdir "$work_dir/sdk/oculus_reader"
git -C "$reader_dir" archive 2cf70ab489348f68a25a40e0ce0878de3f587c3a app_source |
  tar -xf - -C "$work_dir/sdk/oculus_reader"
(cd "$work_dir/sdk/oculus_reader" && patch -p1 < "$patch_file")
project="$work_dir/sdk/oculus_reader/app_source/Projects/Android"
(cd "$project" && "$ANDROID_NDK_ROOT/ndk-build" -j8 APP_ABI=arm64-v8a APP_PLATFORM=android-24 APP_STL=c++_static)
```

Link the patched manifest against the original resource names, preserving the existing minimum SDK, target SDK and debug flag. Package the compiled manifest and native application library with the original resources, VrApi library, Java bytecode and assets. The key below is the public development key provided by the upstream project.

```bash
source_dir="$work_dir/sdk/oculus_reader/app_source"
"$ANDROID_BUILD_TOOLS/aapt2" compile --dir "$source_dir/res" -o "$work_dir/compiled-res.zip"
"$ANDROID_BUILD_TOOLS/aapt2" link --min-sdk-version 24 --target-sdk-version 25 --debug-mode \
  -I "$ANDROID_PLATFORM_JAR" --manifest "$project/AndroidManifest.xml" \
  -o "$work_dir/linked-manifest.apk" "$work_dir/compiled-res.zip"
python3 - "$old_apk" "$project/libs/arm64-v8a/libvrinputstandard.so" \
  "$work_dir/linked-manifest.apk" "$work_dir/unsigned.apk" <<'PY'
from pathlib import Path
from sys import argv
from zipfile import ZipFile

native_lib = "lib/arm64-v8a/libvrinputstandard.so"
with ZipFile(argv[3]) as linked:
    manifest = linked.read("AndroidManifest.xml")
with ZipFile(argv[1]) as original, ZipFile(argv[4], "w") as output:
    assert native_lib in original.namelist()
    for entry in original.infolist():
        payload = Path(argv[2]).read_bytes() if entry.filename == native_lib else original.read(entry)
        if entry.filename == "AndroidManifest.xml":
            payload = manifest
        output.writestr(entry, payload)
PY
"$ANDROID_BUILD_TOOLS/zipalign" -p 4 "$work_dir/unsigned.apk" "$work_dir/aligned.apk"
"$ANDROID_BUILD_TOOLS/apksigner" sign --ks "$project/android.debug.keystore" \
  --ks-key-alias androiddebugkey --ks-pass pass:android --key-pass pass:android \
  --out "$work_dir/tracking-grip.apk" "$work_dir/aligned.apk"
"$ANDROID_BUILD_TOOLS/apksigner" verify --verbose --print-certs "$work_dir/tracking-grip.apk"
"$ANDROID_BUILD_TOOLS/zipalign" -c -p 4 "$work_dir/tracking-grip.apk"
"$ANDROID_BUILD_TOOLS/aapt" dump xmltree "$work_dir/tracking-grip.apk" AndroidManifest.xml
echo "$work_dir/tracking-grip.apk"
```

The expected signer certificate SHA-256 is `3714f848cbd33d70ced4adad7c89611842a8b73c86ba1e8b7b160997d713b683`.
