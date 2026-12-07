"""The public MuJoCo Playground on Modal: one private lab per visitor.

    .venv/bin/modal deploy hosting/app.py
    WETLAB_APP=wetlab-playground-staging .venv/bin/modal deploy hosting/app.py   (a test copy)

web (the front, Modal's stable web address): gives each visitor (a browser cookie, no sign-in)
  their own lab, at most WETLAB_MAX_LABS open at once; lists live runs to watch (/live) and
  every finished run (/pg/runs, each opening the replay viewer: chat, files, rewind).
lab (one container per visitor): a playground server in public mode (free play only, at most
  15 runs at once per account, more wait in a queue). Every run uses the owner's own API key
  for its company (Settings > General > Connections: OpenAI, Anthropic, Devin, Jev), kept
  encrypted in the website's database and fetched by the lab for that run only; a company with
  no key can't be used. Each run stops at the owner's time limit (1 to 30 minutes, default 5). Its page is reached through a tunnel of its own; only the owner's link
  (?key=) can change it, anyone else watches. It shuts down after 5 minutes with no clicks, typing or runs. The robot
  API and the model proxy leave through tunnels of their own, for the agents only: each run's
  Claude Code or Codex runs in a Modal Sandbox that can reach those two and nothing else, and the
  owner's Anthropic or OpenAI key stays in the lab container (the proxy adds it).
Devin: each run's Devin CLI runs in a Sandbox that can reach the robot and Devin's own servers
only, logged in with the owner's Devin key.
Jev: its step loop runs in the lab itself (it runs no code from the model), so the owner's key stays there.
Run records go to the "wetlab-playground-runs" volume, shared by every lab and the front.
"""
import os
import pathlib
import subprocess
import threading
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
IGNORE = [".git", ".venv", "runs", "build", "**/__pycache__", ".pytest_cache", "*.mp4", ".DS_Store",
          "playground/libero_assets/files", "hosting",
          "playground/assets",          # in the "wetlab-library" Volume instead (below)
          "wetlabsim/assets/unitree_g1/sonic/*.onnx"]   # downloaded into the image instead (below)
# The app: "wetlab-playground" is the public site. Another name (WETLAB_APP=wetlab-playground-staging
# when deploying) is a separate copy with its own address, run records and lab registry, for testing.
APP = os.environ.get("WETLAB_APP") or os.environ.get("WETLAB_MODAL_APP") or "wetlab-playground"
STAGING = APP != "wetlab-playground"
MAX_LABS = 2 if STAGING else 30
# This deploy's build: a new one each deploy (inside a container, the one it was deployed with).
# Labs from an older build aren't handed out again and shut down once nothing runs in them.
BUILD = os.environ.get("WETLAB_BUILD") or time.strftime("%Y%m%d-%H%M%S") + "-" + subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
FRONT_URL = f"https://davidfromkansas--{APP}-web.us-east.modal.run"

image = (
    modal.Image.debian_slim(python_version="3.12")
    # Mesa's software OpenGL behind EGL: MuJoCo renders with no GPU and no display.
    .apt_install("libegl1", "libgl1", "libgles2", "libegl-mesa0", "libgl1-mesa-dri", "libglvnd0",
                 "poppler-utils",   # pdftotext: Jev reads the robot's datasheets as text
                 "ffmpeg", "fonts-dejavu-core")    # each finished run's video (playground/runvideo.py)
    .pip_install("mujoco>=4.0,<4.1", "numpy", "pillow", "mcp", "modal", "onnxruntime")
    # The G1's whole-body controller, NVIDIA's GEAR-SONIC (wetlabsim/sonic.py): its model files
    # (865 MB, too big for git) from Hugging Face, at the revision sonic.py pins.
    .run_commands("mkdir -p /opt/sonic && cd /opt/sonic && for f in model_encoder.onnx model_decoder.onnx "
                  "planner_sonic.onnx; do python -c \"import urllib.request,sys; urllib.request.urlretrieve("
                  "'https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/'"
                  "+sys.argv[1], sys.argv[1])\" $f; done && ls -la /opt/sonic")
    .env({"MUJOCO_GL": "egl", "EGL_PLATFORM": "surfaceless", "PYTHONPATH": "/app", "PYTHONUNBUFFERED": "1",
          "WETLAB_SONIC_DIR": "/opt/sonic", "WETLAB_ASSETS_DIR": "/library",
          "WETLAB_MAX_LABS": str(MAX_LABS), "WETLAB_FRONT_URL": FRONT_URL, "WETLAB_MODAL_APP": APP,
          "WETLAB_BUILD": BUILD, "WETLAB_DICT_PREFIX": f"{APP}-" if STAGING else "",
          # The website: finished runs' files go to its private Blob store through it.
          "WETLAB_WEBSITE_URL": "https://simplayground.vercel.app"})
    .add_local_dir(str(ROOT), "/app", ignore=IGNORE)
)
runs = modal.Volume.from_name(f"{APP}-runs", create_if_missing=True)
# The object library's files (playground/tools/library.py pushes them; not in git, not in the deploy):
# read when a scene uses an object, so new objects need no deploy. Shared by the site and staging.
library = modal.Volume.from_name("wetlab-library", create_if_missing=True, version=2).with_mount_options(read_only=True)


def _optional_secret(name: str) -> list:
    """The secret if it exists (looked up when deploying), else none."""
    try:
        s = modal.Secret.from_name(name)
        s.hydrate()
        return [s]
    except Exception:  # noqa: BLE001
        return []


# LAB_LINK_SECRET, shared with the website (Vercel): its "lab for user" requests and the
# one-time passes it hands signed-in owners. Without it the site works as before, no sign-in.
LINK_SECRET = "wetlab-link"
# DATABASE_URL (the website's Neon database): a signed-in owner's lab saves its sessions and runs there.
DB_SECRET = "wetlab-db"
# No AI keys of the site's own: every run uses its owner's (from the website, with LINK_SECRET).
lab_secrets = [*_optional_secret(LINK_SECRET), *_optional_secret(DB_SECRET)]
app = modal.App(APP, image=image)


def _commit_loop(every=30):
    """Save run records to the volume as they are written (and see other containers' runs)."""
    def loop():
        while True:
            time.sleep(every)
            try:
                runs.commit()
                runs.reload()
            except Exception as e:  # noqa: BLE001
                print("volume sync failed:", e)
    threading.Thread(target=loop, daemon=True).start()


@app.function(cpu=1.0, memory=2048, volumes={"/data": runs, "/library": library}, max_containers=2, scaledown_window=600,
              secrets=[*_optional_secret(LINK_SECRET), *_optional_secret(DB_SECRET)])
@modal.concurrent(max_inputs=500)
@modal.web_server(8780, startup_timeout=300)
def web():
    subprocess.Popen(["python", "-m", "playground.server", "--host", "0.0.0.0", "--port", "8780", "--no-browser",
                      "--front", "--public", "--robot-port", "0", "--runs", "/data/runs"], cwd="/app",
                     env=dict(os.environ, WETLAB_SESSION_DIR="/tmp/sessions", WETLAB_T_FN=str(time.time())))
    _commit_loop()


def _end_old_servers():
    """Stop any Playground server a previous call on this container left running (no pkill in the image)."""
    import signal
    left = []
    for d in pathlib.Path("/proc").iterdir():
        if d.name.isdigit() and int(d.name) != os.getpid():
            try:
                if b"playground.server" in (d / "cmdline").read_bytes():
                    os.kill(int(d.name), signal.SIGKILL)
                    left.append(d.name)
            except (OSError, ValueError):
                pass
    if left:
        print("stopped a server left from an earlier call:", ", ".join(left))
        time.sleep(0.5)


@app.function(cpu=4.0, memory=6144, secrets=lab_secrets,
              volumes={"/data": runs, "/library": library}, max_containers=MAX_LABS, timeout=12 * 3600)
def lab(lab_id: str, owner_key: str, owner_user: str = ""):
    """One visitor's lab, for as long as it is in use (its server exits after 5 minutes with no real activity)."""
    t_fn = time.time()        # this function began (the container is up): startup timings count from here
    with modal.forward(8780) as page, modal.forward(8781) as robot, modal.forward(8782) as proxy:
        env = dict(os.environ, WETLAB_SESSION_DIR="/tmp/sessions", WETLAB_LAB_ID=lab_id, WETLAB_OWNER_KEY=owner_key, WETLAB_LAB_URL=page.url,
                   WETLAB_OWNER_USER=owner_user,
                   WETLAB_RUN_TAG=lab_id, WETLAB_MODEL_PROXY_URL=proxy.url,
                   WETLAB_T_FN=str(t_fn))
        print(f"startup: tunnels open {time.time() - t_fn:.1f} s after the function began")
        _commit_loop()
        # Modal can hand this container the next call after a cancelled one: that call's server may
        # still hold the ports, and a second one would crash at its start. End it first.
        _end_old_servers()
        proc = subprocess.Popen(
            ["python", "-m", "playground.server", "--host", "0.0.0.0", "--port", "8780", "--no-browser",
             "--public", "--max-active", "15", "--idle-minutes", "5",
             "--launcher", "modal", "--robot-port", "8781", "--agent-robot-url", robot.url,
             "--model-proxy-port", "8782", "--runs", "/data/runs"],
            cwd="/app", env=env)
        try:
            proc.wait()
        finally:              # cancelled: don't leave the server behind for the next call
            if proc.poll() is None:
                proc.terminate()
    runs.commit()
