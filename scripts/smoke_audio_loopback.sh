
#!/usr/bin/env bash
set -eu pipefail

python -m voice_agent.app.main --seconds 3 --sr 16000 --channels 1 --wav out.wav

##!/usr/bin/env bash
#set -eu pipefail
#python3.12 -m voice_agent.app.main --seconds 3 --sr 16000 --channels 1 --wav out.wav