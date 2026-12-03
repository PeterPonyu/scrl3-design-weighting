"""When this study's runs may go on the shared machine (rule of 2026-11-25).

The study's runs are light (each under 8 GB, at most 4 threads, nice 19, at most two at a time) and may run beside the
benchmark's light runs. None runs while a heavy benchmark run is alive (the benchmark's plan, section 20). By the rule,
a heavy run is alive while a shell runs benchmark/stagec/window.sh, or while a shell runs a run_capped.sh whose command
or environment carries BENCH_WINDOW=1 (run_capped.sh starts a heavy run only with it, window.sh exports it, and the
run's run_status.json is written only at its end). Other processes that carry BENCH_WINDOW=1 do not count: the
benchmark's dry runs of its kit for a rented machine set it in short test jobs on this laptop, and on 2026-11-25 at
12:14 one such job of one second stopped the test of (b) under the broader check this file held before. A process that
only mentions a script's name (a reader, a search, a shell command line) does not count either. Each long job calls
heavy_window() before each unit of work and stops when it returns anything; a job is started again by hand and resumes
at the first unit not yet written.

The window's evenings (added 2026-11-26, as the coordinating session gave them): the window opens on Thursday 26 and
Friday 27 November from 21:00 (the author named "tonight and tomorrow"; the hour may change). On each of these evenings
no unit of this study starts from 20:30, so a job is at a unit boundary and gone before 21:00, and none starts again
until the window's log (results/benchmark/stagec/window.log in the benchmark's repository) records a part closed after
20:30. Without such a line the hold ends 18 hours after it began. heavy_window() reports the hold as one more line, so
every job that checks it stops at its next unit.
"""
import datetime as _dt
import os

SHELLS = (b'bash', b'sh', b'dash')
WINDOW_EVENINGS = ('2026-11-26', '2026-11-27')
NO_UNIT_FROM = '20:30'
HOLD_HOURS = 18
WINDOW_LOG = '/home/zeyufu/Desktop/labs/active/scrl2-paper/results/benchmark/stagec/window.log'


def _closes(path):
    """The times of the 'window closed' lines of the benchmark's window log (its lines begin 'YYYY-MM-DD HH:MM:SS')."""
    out = []
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if 'window closed' in line:
                    try:
                        out.append(_dt.datetime.strptime(line[:19], '%Y-%m-%d %H:%M:%S'))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def evening_hold(now=None, log=WINDOW_LOG):
    """Why no unit may start now (a window evening from 20:30 until its part has closed), or None."""
    now = now or _dt.datetime.now()
    closes = _closes(log)
    for day in WINDOW_EVENINGS:
        start = _dt.datetime.strptime(f'{day} {NO_UNIT_FROM}', '%Y-%m-%d %H:%M')
        if start <= now < start + _dt.timedelta(hours=HOLD_HOURS) and not any(start <= c <= now for c in closes):
            return f'evening hold: {day} from {NO_UNIT_FROM}, until the window log records a part closed ({log})'
    return None


def _runs(argv, script):
    """argv is a shell running the script (an exact argument ending in its path, not a command line)."""
    return os.path.basename(argv[0]) in SHELLS and any(a.endswith(script) and b' ' not in a for a in argv[1:])


def _window_flag(pid, argv):
    if b'BENCH_WINDOW=1' in argv:
        return True
    try:
        with open(f'/proc/{pid}/environ', 'rb') as fh:
            return b'BENCH_WINDOW=1' in fh.read().split(b'\0')
    except OSError:
        return False


def heavy_window():
    """The processes that show a heavy benchmark run alive, as 'pid command' lines; empty when there is none."""
    found = []
    me = os.getpid()
    for pid in os.listdir('/proc'):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as fh:
                argv = [a for a in fh.read().split(b'\0') if a]
        except OSError:
            continue
        if not argv:
            continue
        cmd = b' '.join(argv).decode(errors='replace')
        if _runs(argv, b'stagec/window.sh'):
            found.append(f'{pid} {cmd}')
        elif _runs(argv, b'run_capped.sh') and _window_flag(pid, argv):
            found.append(f'{pid} {cmd} [BENCH_WINDOW=1]')
    hold = evening_hold()
    if hold:
        found.append(hold)
    return found


if __name__ == '__main__':
    lines = heavy_window()
    print('\n'.join(lines) if lines else 'heavy window closed')
