#!/bin/sh
# Builds the app and installs it for this user: the program with its libraries in
# ~/.local/opt/transcriber, a start menu entry and the icon. `./install.sh --remove` undoes it.
set -e
cd "$(dirname "$0")"
opt="$HOME/.local/opt/transcriber"
apps="$HOME/.local/share/applications"
icons="$HOME/.local/share/icons/hicolor"
if [ "$1" = "--remove" ]; then
    rm -rf "$opt"
    rm -f "$apps/transcriber.desktop" "$icons/256x256/apps/transcriber.png" "$icons/scalable/apps/transcriber.svg"
    update-desktop-database "$apps" 2>/dev/null || true
    echo "Transcriber entfernt (Daten in ~/.local/share/transcriber bleiben)."
    exit 0
fi
./build.sh
mkdir -p "$opt" "$apps" "$icons/256x256/apps" "$icons/scalable/apps"
# Copied beside and renamed: a running app keeps its old files until it restarts.
for f in transcriber libonnxruntime.so libsherpa-onnx-c-api.so; do
    cp "target/release/$f" "$opt/$f.new"
    mv -f "$opt/$f.new" "$opt/$f"
done
cp assets/transcriber-256.png "$icons/256x256/apps/transcriber.png"
cp assets/transcriber.svg "$icons/scalable/apps/transcriber.svg"
sed "s|@BIN@|$opt/transcriber|" assets/transcriber.desktop > "$apps/transcriber.desktop"
update-desktop-database "$apps" 2>/dev/null || true
gtk-update-icon-cache -q "$icons" 2>/dev/null || true
echo "Transcriber installiert: Startmenü-Eintrag „Transcriber“, Programm in $opt"
