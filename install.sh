#!/bin/sh
# Install or update Inkling for this user only. No root needed.
# Remove it again with: ./install.sh --remove
set -eu
src=$(dirname "$(readlink -f "$0")")
data=${XDG_DATA_HOME:-$HOME/.local/share}
app=$data/inkling
id=io.github.stowersjoshua.Inkling

refresh() {
  update-desktop-database -q "$data/applications" 2>/dev/null || true
  update-mime-database "$data/mime" 2>/dev/null || true
  gtk4-update-icon-cache -qtf "$data/icons/hicolor" 2>/dev/null || true
}

remove_launcher() {
  for name in "$id" local.inkling.Inkling; do
    rm -f "$data/applications/$name.desktop" "$data/icons/hicolor/scalable/apps/$name.svg"
  done
  rm -f "$data/icons/hicolor/symbolic/apps/$id-symbolic.svg" "$data/mime/packages/$id.xml"
}

if [ "${1:-}" = --remove ]; then
  remove_launcher
  rm -rf "$app"
  refresh
  echo "Inkling is removed. Your pictures and projects are untouched."
  exit
fi

# The system's own Python has GTK. One from pyenv, conda or Homebrew usually doesn't.
python=/usr/bin/python3
if ! "$python" - 2>/dev/null <<'P'
import ctypes, sys, gi, cairo, venv, ensurepip
ctypes.CDLL("libGLESv2.so.2")
gi.require_version("Gtk", "4.0"); gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk
sys.exit((Adw.MAJOR_VERSION, Adw.MINOR_VERSION) < (1, 5) or sys.version_info < (3, 11))
P
then
  cat >&2 <<'M'
Inkling needs Python 3.11 or newer, GTK 4 and libadwaita 1.5 or newer. To get them:

  Fedora         sudo dnf install python3-gobject python3-cairo gtk4 libadwaita libglvnd-gles
  Ubuntu/Debian  sudo apt install python3-venv python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1 libgles2
  Arch           sudo pacman -S python-gobject python-cairo gtk4 libadwaita

Then run ./install.sh again.
M
  exit 1
fi

mkdir -p "$app" "$data/applications" "$data/icons/hicolor/scalable/apps" "$data/icons/hicolor/symbolic/apps" "$data/mime/packages"
rm -rf "$app/inkling"
cp -r "$src/inkling" "$src/inkling.sh" "$app/"
if [ -d "$src/models" ]; then cp -ru "$src/models" "$app/"; fi

echo "Setting up Python packages"
"$python" -m venv --system-site-packages "$app/.venv"
"$app/.venv/bin/pip" install -q --disable-pip-version-check -r "$src/requirements.txt"
(cd "$app" && .venv/bin/python -m inkling.models)

remove_launcher
cp "$src/inkling/icons/hicolor/scalable/apps/$id.svg" "$data/icons/hicolor/scalable/apps/"
cp "$src/inkling/icons/hicolor/symbolic/apps/$id-symbolic.svg" "$data/icons/hicolor/symbolic/apps/"
cp "$src/data/$id.xml" "$data/mime/packages/"
sed "s|@APP@|$app|" "$src/data/$id.desktop" > "$data/applications/$id.desktop"
refresh
echo "Inkling is ready. You'll find it in your app launcher."
