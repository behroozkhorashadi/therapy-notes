#!/bin/bash
# Run the notes server as a macOS launchd service that restarts itself.
#
#   tools/server-service.sh install    # start now and at every login; restart on crash/stall
#   tools/server-service.sh status     # is it running? last exit code
#   tools/server-service.sh restart    # e.g. after `git pull`
#   tools/server-service.sh logs       # follow server_data/server.log
#   tools/server-service.sh uninstall  # stop and remove the service
#
# Under the service the job watchdog may exit the server to clear a hung job
# (THERAPY_NOTES_SUPERVISED=1); launchd starts it again and the job is retried.
# Stop any copy started by hand in a terminal before installing.
set -euo pipefail

LABEL="com.therapynotes.server"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
SERVER_BIN="$REPO/.venv/bin/therapy-notes-server"
DATA_DIR="$REPO/server_data"
DOMAIN="gui/$(id -u)"

plist() {
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>$SERVER_BIN</string></array>
  <key>WorkingDirectory</key><string>$REPO</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>THERAPY_NOTES_SUPERVISED</key><string>1</string>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <!-- Restart whenever it exits: crash, watchdog stall exit, or config error (every 30 s). -->
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <!-- Full speed for transcription: no App Nap / background throttling. -->
  <key>ProcessType</key><string>Interactive</string>
  <!-- Only start-up errors land here; the server logs to server_data/server.log (rotating). -->
  <key>StandardOutPath</key><string>$DATA_DIR/service.out.log</string>
  <key>StandardErrorPath</key><string>$DATA_DIR/service.out.log</string>
</dict>
</plist>
EOF
}

is_loaded() { launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; }

case "${1:-}" in
  install)
    [[ -x "$SERVER_BIN" ]] || { echo "Missing $SERVER_BIN — run: uv sync --extra server" >&2; exit 1; }
    [[ -f "$REPO/.env.server" ]] || { echo "Missing $REPO/.env.server — copy .env.server.example and fill it in" >&2; exit 1; }
    if pgrep -f "$SERVER_BIN" >/dev/null && ! is_loaded; then
      echo "A notes server is already running outside the service (pid $(pgrep -f "$SERVER_BIN" | tr '\n' ' '))." >&2
      echo "Stop it first (Ctrl-C in its terminal), then run install again." >&2
      exit 1
    fi
    mkdir -p "$(dirname "$PLIST")" "$DATA_DIR"
    chmod 700 "$DATA_DIR"
    plist > "$PLIST"
    plutil -lint "$PLIST" >/dev/null
    is_loaded && launchctl bootout "$DOMAIN/$LABEL" || true
    launchctl bootstrap "$DOMAIN" "$PLIST"
    launchctl enable "$DOMAIN/$LABEL"
    echo "Installed $LABEL. It starts at login and restarts if it stops."
    echo "Tip: turn on automatic login on this Mac so it also comes back after a reboot."
    sleep 3
    "$0" status
    ;;
  uninstall)
    is_loaded && launchctl bootout "$DOMAIN/$LABEL" || true
    rm -f "$PLIST"
    echo "Removed $LABEL."
    ;;
  restart)
    launchctl kickstart -k "$DOMAIN/$LABEL"
    echo "Restarted $LABEL."
    ;;
  status)
    if ! is_loaded; then echo "$LABEL is not installed."; exit 1; fi
    launchctl print "$DOMAIN/$LABEL" | grep -E "^\s*(state|pid|last exit code|runs) =" || true
    ;;
  logs)
    exec tail -n 50 -f "$DATA_DIR/server.log"
    ;;
  print-plist)
    plist
    ;;
  *)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
