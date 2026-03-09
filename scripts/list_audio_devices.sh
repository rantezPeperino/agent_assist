#!/usr/bin/env bash
set -eu pipefail

python -m voice_agent.app.main --list-devices

##!/usr/bin/env bash
#set -eu pipefail
#python3.12 -c "import sounddevice as sd; print(sd.query_devices())"


