#!/usr/bin/env bash
# Instaluje na Ubuntu narzędzia strony z tutorialami i Chromium do testów Cucumber.
set -euo pipefail
retry=$(realpath "$(dirname "$0")")/retry.sh
cd "$(dirname "$0")/../../tutorials"
"$retry" 180 npm ci
sudo env "PATH=$PATH" "$retry" 240 npx playwright install-deps chromium
"$retry" 240 npx playwright install chromium
