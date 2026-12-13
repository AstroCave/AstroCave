#!/usr/bin/env bash
# Optional: the AI command-line tools AstroCave's guide advisor can use, each signed in with your own account
# (no API keys). Installs for the "acave" service user. Run on the Pi:
#   sudo ./install-ai.sh --claude            (Claude Code: native installer, no Node.js needed)
#   sudo ./install-ai.sh --chatgpt --gemini  (OpenAI Codex CLI and Google Gemini CLI: need Node.js 20+)
# Then sign in once, as the service user, with the command Settings -> AI shows, e.g.
#   sudo -u acave -H claude          (type /login, open the link on your phone or Mac)
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }
want_claude=0 want_codex=0 want_gemini=0
for a in "$@"; do
  case "$a" in
    --claude) want_claude=1 ;;
    --chatgpt|--codex) want_codex=1 ;;
    --gemini) want_gemini=1 ;;
    --all) want_claude=1 want_codex=1 want_gemini=1 ;;
    *) echo "unknown option $a (use --claude, --chatgpt, --gemini or --all)" >&2; exit 2 ;;
  esac
done
[ $((want_claude + want_codex + want_gemini)) -gt 0 ] || { echo "choose --claude, --chatgpt, --gemini or --all" >&2; exit 2; }
home=$(getent passwd acave | cut -d: -f6)
[ -n "$home" ] || { echo "no acave user: install phase 4 first" >&2; exit 1; }

if [ $want_claude -eq 1 ]; then
  echo "== Claude Code (for user acave, in $home/.local/bin)"
  sudo -u acave -H bash -c 'curl -fsSL https://claude.ai/install.sh | bash'
fi
if [ $((want_codex + want_gemini)) -gt 0 ]; then
  major=$( (node --version 2>/dev/null || echo v0) | sed 's/^v\([0-9]*\).*/\1/')
  if [ "$major" -lt 20 ]; then
    echo "== Node.js 22 (Debian's is older than the CLIs need)"
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
    apt-get install -y nodejs
  fi
  pkgs=()
  [ $want_codex -eq 1 ] && pkgs+=(@openai/codex)
  [ $want_gemini -eq 1 ] && pkgs+=(@google/gemini-cli)
  echo "== ${pkgs[*]} (in /usr/local/bin)"
  npm install -g "${pkgs[@]}"
fi
echo
echo "Now sign in once (as the service user):"
[ $want_claude -eq 1 ] && echo "  sudo -u acave -H $home/.local/bin/claude      then type /login"
[ $want_codex -eq 1 ] && echo "  sudo -u acave -H codex login --device-auth"
[ $want_gemini -eq 1 ] && echo "  sudo -u acave -H gemini                         choose Login with Google"
echo "Then choose the provider in AstroCave: Settings -> AI guide advisor."
