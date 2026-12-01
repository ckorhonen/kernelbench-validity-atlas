
import sys, atexit, os
_log = []
def _hook(event, args):
    if event == "open" and args and isinstance(args[0], str):
        _log.append(os.path.basename(args[0]))
sys.addaudithook(_hook)
@atexit.register
def _dump():
    with open(os.environ["KB_TRACE_OUT"], "a") as f:
        for n in _log:
            f.write(n + "\n")
