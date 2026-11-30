#!/bin/bash
# run.sh
#
# Launches both the Bokeh server (SINDy module backend) and the Flask app
# (frontend) with a single command, then automatically opens the browser
# once the servers are ready — no more manual copy-paste of the URL.
#
# Usage:
#   chmod +x run.sh   (only needed once)
#   ./run.sh
#
# Press Ctrl+C once to stop BOTH processes cleanly.

cd "$(dirname "$0")" || exit 1
PORT="${PORT:-8080}"
URL="http://127.0.0.1:$PORT"

echo "🚀 Starting Bokeh server..."
python3 -m bokeh serve --allow-websocket-origin="127.0.0.1:$PORT" --allow-websocket-origin="localhost:$PORT" SINDy.py &
BOKEH_PID=$!

echo "🚀 Starting Flask app..."
python3 flask_app.py &
FLASK_PID=$!

# Stop whichever services are still alive. Suppress "No such process" when
# one service has already exited on its own.
cleanup() {
    echo "🛑 Stopping..."
    kill "$BOKEH_PID" "$FLASK_PID" 2>/dev/null || true
    wait "$BOKEH_PID" "$FLASK_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# On a slow VM either process can take several seconds to start listening.
while kill -0 "$BOKEH_PID" 2>/dev/null && kill -0 "$FLASK_PID" 2>/dev/null; do
    if ( : >"/dev/tcp/127.0.0.1/$PORT" && : >/dev/tcp/127.0.0.1/5006 ) 2>/dev/null; then
        echo "SINDy is ready at $URL"
        if [[ "$(uname -s)" == Darwin ]]; then
            open "$URL" 2>/dev/null
        elif [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
            xdg-open "$URL" 2>/dev/null
        fi
        break
    fi
    sleep 0.25
done

# Wait for both processes — script stays alive until either exits or Ctrl+C.
while kill -0 "$BOKEH_PID" 2>/dev/null && kill -0 "$FLASK_PID" 2>/dev/null; do
    sleep 1
done
if ! kill -0 "$BOKEH_PID" 2>/dev/null; then
    wait "$BOKEH_PID"
else
    wait "$FLASK_PID"
fi
