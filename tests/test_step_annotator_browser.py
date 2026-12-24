"""The step annotator's own JavaScript, in a real browser, without Streamlit.

A parent page plays Streamlit's part: it sends the arguments and records the
value the component returns. Skipped where Playwright is not installed.
"""
from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

HERE = Path(__file__).resolve().parents[1] / "myogait_app" / "ui" / "step_annotator"
N, FIRST, FPS = 200, 50, 50.0

PARENT = """<!DOCTYPE html><body style="margin:0"><iframe id="f" style="width:1000px;height:700px"></iframe>
<script>
window.saved = []; window.ready = 0;
window.addEventListener("message", e => {
  if (e.data.type === "streamlit:componentReady") window.ready++;
  if (e.data.type === "streamlit:setComponentValue") window.saved.push(e.data.value);
});
window.open_ = () => { window.ready = 0; document.getElementById("f").src = "index.html?" + Math.random(); };
window.render_ = (args, jpeg) => {
  const one = Uint8Array.from(atob(jpeg), c => c.charCodeAt(0)), n = 2 * args.count;
  const blob = new Uint8Array(one.length * n);
  for (let i = 0; i < n; i++) blob.set(one, i * one.length);
  args.blob = blob; args.offsets = Array.from({length: n + 1}, (_, i) => i * one.length);
  document.getElementById("f").contentWindow.postMessage({type: "streamlit:render", args}, "*");
};
</script>"""


class _Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/parent":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(PARENT.encode())
        else:
            super().do_GET()

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            chromium = p.chromium.launch()
        except sync_api.Error as exc:
            pytest.skip(f"no browser: {str(exc).splitlines()[0]}")
        yield chromium
        chromium.close()


@pytest.fixture(scope="module")
def address():
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(_Handler, directory=str(HERE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/parent"
    server.shutdown()


def _event(frame, **more):
    return {"frame": frame, "time": frame / FPS, "source": "auto", "checked": False, **more}


class Annotator:
    """The component, as the tests drive it."""

    def __init__(self, page):
        import base64

        self.page, self.frame = page, page.frame_locator("#f")
        self.jpeg = base64.b64encode(
            cv2.imencode(".jpg", np.full((48, 30, 3), 90, np.uint8))[1].tobytes()).decode()

    def show(self, events=None, reopen=True, **changes):
        if reopen:
            self.page.evaluate("open_()")
            self.page.wait_for_function("window.ready === 1")
        args = dict(first=FIRST, count=N, body_size=[30, 48], feet_size=[64, 48],
                    feet=[[.4, .5, .6, .5]] * N, events=events or {}, token="t1", recording="r1",
                    mode="corrected", fresh=False, saved=False, seen=False, fps=FPS,
                    passes=[[0, 150]], colors={"left": "#1b4fb0"})
        self.page.evaluate("([a, j]) => render_(a, j)", [{**args, **changes}, self.jpeg])
        self.frame.locator("#status").filter(has_text="events").wait_for()

    def press(self, *keys):
        self.frame.locator("#stage").focus()
        for key in keys:
            self.page.keyboard.press(key)

    @property
    def at(self):
        return int(self.frame.locator("#time").inner_text().split("frame ")[1])

    @property
    def status(self):
        return self.frame.locator("#status").inner_text()

    def save(self):
        n = self.page.evaluate("saved.length")
        self.frame.locator("#save").click()
        self.page.wait_for_function("n => saved.length > n", arg=n)
        value = self.page.evaluate("saved.at(-1)")
        value["frames"] = {k: [e["frame"] for e in v] for k, v in value["events"].items()}
        return value


@pytest.fixture
def tool(browser, address):
    context = browser.new_context(viewport={"width": 1100, "height": 768})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(address)
    yield Annotator(page)
    context.close()
    assert errors == []


AUTO = {"left_hs": [_event(70), _event(125)], "left_to": [_event(102)],
        "right_hs": [_event(97)], "right_to": [_event(76)]}


def test_untouched_events_come_back_identical(tool):
    tool.show(AUTO)
    assert tool.at == 70                        # opens on the first event
    value = tool.save()
    assert value["events"] == {k: v for k, v in AUTO.items()}
    assert value["token"] == "t1" and value["seen"] is False


def test_moving_around(tool):
    tool.show(AUTO)
    tool.press("ArrowRight", "Shift+ArrowRight", "ArrowLeft")
    assert tool.at == 80
    tool.press("Tab")
    assert tool.at == 97
    tool.press("Shift+Tab")
    assert tool.at == 76
    tool.press(*["Shift+ArrowLeft"] * 9)
    assert tool.at == FIRST                     # stops at the start


def test_setting_moves_a_near_event_and_adds_a_far_one(tool):
    tool.show(AUTO)
    tool.press("ArrowRight", "ArrowRight", "1")
    tool.press(*["Shift+ArrowRight"] * 9, "4")
    value = tool.save()
    assert value["frames"]["left_hs"] == [72, 125]
    assert value["frames"]["right_to"] == [76, 162]
    moved = value["events"]["left_hs"][0]
    assert (moved["source"], moved["checked"]) == ("manual", True)


def test_confirm_delete_undo(tool):
    tool.show(AUTO)
    tool.press("Enter")
    assert "4 to check" in tool.status and tool.at == 76
    tool.press("Delete")
    assert "4 events" in tool.status
    tool.press("Control+z")
    assert "5 events" in tool.status
    kept = tool.save()["events"]["left_hs"][0]
    assert (kept["source"], kept["checked"], kept["time"]) == ("auto", True, 1.4)


def test_french_keyboard(tool):
    tool.show({}, mode="blank")
    tool.frame.locator("#stage").evaluate(
        """s => [["&", "Digit1"], ["'", "Digit4"]].forEach(([key, code]) => s.dispatchEvent(
             new KeyboardEvent("keydown", {key, code, bubbles: true, cancelable: true})))""")
    assert "2 events" in tool.status


def test_the_keyboard_still_works_after_a_click_on_a_button(tool):
    tool.show(AUTO)
    tool.frame.locator("[data-do=next]").click()
    tool.page.keyboard.press("ArrowRight")
    assert tool.at == 72


def test_dragging_a_triangle(tool):
    tool.show(AUTO)
    box = tool.frame.locator("#line").bounding_box()
    x = box["x"] + 128 + (70 - FIRST) / (N - 1) * (box["width"] - 138)
    tool.page.mouse.move(x, box["y"] + 15)
    tool.page.mouse.down()
    tool.page.mouse.move(x + 60, box["y"] + 15, steps=6)
    tool.page.mouse.up()
    assert tool.save()["frames"]["left_hs"][0] > 75


def test_unsaved_work_survives_a_page_change(tool):
    tool.show(AUTO)
    tool.press("Delete")
    tool.show(AUTO)                              # the component is created again
    assert "4 events" in tool.status and "not saved" in tool.status
    tool.show(AUTO, token="t2")                  # after a browser refresh
    assert "4 events" in tool.status


def test_unsaved_work_never_leaks(tool):
    tool.show(AUTO)
    tool.press("Delete")
    tool.show(AUTO, recording="r2")
    assert "5 events" in tool.status
    tool.show({}, mode="blank", token="b")
    assert "0 events" in tool.status
    tool.show(AUTO)
    tool.press("Delete")
    tool.show(AUTO, token="t3", fresh=True)      # the user asked to start over
    assert "5 events" in tool.status


def test_saved_events_win_over_an_older_draft(tool):
    tool.show(AUTO)
    tool.press("Delete")
    tool.save()
    tool.show({"left_hs": [_event(60)]}, saved=True)
    assert "1 events" in tool.status


def test_the_browser_remembers_that_the_detection_was_shown(tool):
    tool.show(AUTO, seen=True)
    tool.show({}, mode="blank", token="b", seen=False)
    assert tool.save()["seen"] is True


def test_events_outside_the_analysed_part_are_counted(tool):
    tool.show({**AUTO, "right_hs": [_event(97), _event(230)]})
    assert "1 in the hatched part" in tool.status


def test_it_fits_in_a_laptop_window(tool):
    tool.show(AUTO)
    height = tool.frame.locator("body").bounding_box()["height"]
    assert height <= 768 - 60
    assert tool.frame.locator("#views").bounding_box()["height"] >= 230
