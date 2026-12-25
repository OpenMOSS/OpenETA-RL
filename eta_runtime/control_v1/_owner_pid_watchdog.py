"""Process-level owner watchdog for standalone simulator workers."""

import os
import select
import threading
import time


def install_owner_pid_watchdog() -> None:
    try:
        owner_pid = int(os.environ.get("ETA_OWNER_PID", ""))
    except ValueError:
        return
    if not 0 < owner_pid < 2**31:
        return

    def watch() -> None:
        try:
            pidfd = os.pidfd_open(owner_pid, 0)
        except ProcessLookupError:
            os._exit(1)
        except (OSError, AttributeError):
            while os.getppid() == owner_pid:
                time.sleep(0.5)
            os._exit(1)
        else:
            poller = select.poll()
            poller.register(pidfd, select.POLLIN)
            poller.poll()
            os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
