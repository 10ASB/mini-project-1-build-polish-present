"""Run python check.py after prepare_demo.py with local port 8000 free."""
import threading
import time
import requests
import uvicorn
from streamlit.testing.v1 import AppTest
from api.main import app

server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8000))
thread = threading.Thread(target=server.run, daemon=True)
thread.start()
try:
    for _ in range(100):
        if server.started:
            break
        time.sleep(.1)
    assert server.started
    assert requests.get("http://127.0.0.1:8000/health", timeout=5).json()["status"] == "healthy"
    at = AppTest.from_file("app.py", default_timeout=30).run()
    for days, expected in [(1, 1), (6, 0)]:
        at.number_input[2].set_value(days)
        at.button[0].click().run()
        assert not at.exception and any(f"Prediction: `{expected}`" in m.value for m in at.markdown), at
        print([m.value for m in at.markdown])
finally:
    server.should_exit = True
    thread.join(timeout=5)
