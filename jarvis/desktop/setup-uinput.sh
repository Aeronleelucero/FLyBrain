#!/usr/bin/env bash
# Give the logged-in desktop user write access to /dev/uinput, so Jarvis can
# create its virtual keyboard and pointer. Run once:
#
#   sudo bash jarvis/desktop/setup-uinput.sh
#
# What it does:
#   - loads the uinput kernel module now and at every boot
#   - adds a udev rule tagging /dev/uinput "uaccess": systemd-logind then
#     grants access only to the user sitting at the active local session
#     (not to other users, SSH logins or system services)
#
# Trade-off: any program you run in your session can then create virtual
# input devices, that is, type and click as you. To undo:
#   sudo rm /etc/udev/rules.d/60-jarvis-uinput.rules /etc/modules-load.d/jarvis-uinput.conf
#   sudo udevadm control --reload && sudo udevadm trigger --name-match=uinput

set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

modprobe uinput
echo uinput > /etc/modules-load.d/jarvis-uinput.conf

cat > /etc/udev/rules.d/60-jarvis-uinput.rules <<'RULE'
KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"
RULE

udevadm control --reload
udevadm trigger --name-match=uinput

sleep 1
if [[ -n "${SUDO_USER:-}" ]] && sudo -u "$SUDO_USER" test -w /dev/uinput; then
  echo "Done: $SUDO_USER can write /dev/uinput. Restart Jarvis."
else
  echo "Rule installed. If access is still missing, log out and back in, then restart Jarvis."
fi
