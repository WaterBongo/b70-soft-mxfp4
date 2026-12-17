idle() {
    # Observe actual Xe render/compute GT deep-idle residency. GNOME holds
    # an open DRM fd even when there is no competing compute.
    python - <<'PY'
from pathlib import Path
import time
idle = Path('/sys/class/drm/card0/device/tile0/gt0/gtidle/idle_residency_ms')
for _ in range(120):
    start, prev = time.monotonic(), int(idle.read_text())
    time.sleep(0.25)
    fraction = (int(idle.read_text()) - prev) / (1000 * (time.monotonic() - start))
    if fraction >= 0.9:
        print(f"GT0 idle residency before run {min(fraction, 1):.1%}")
        break
else:
    raise SystemExit("GPU busy for 30s, refusing to score")
PY
}
