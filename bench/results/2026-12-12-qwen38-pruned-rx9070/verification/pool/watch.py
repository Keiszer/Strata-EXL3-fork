"""Record the main thread and RX 9070 without changing engine affinity."""
import csv, os, subprocess, sys, time
from pathlib import Path

gpu = Path('/sys/class/drm/card1/device')
hw = next((gpu/'hwmon').glob('hwmon*'))
sensors = [hw/x for x in ('freq1_input','freq2_input','temp1_input','power1_average')]
sensors += [gpu/x for x in ('current_link_speed','current_link_width','gpu_busy_percent','mem_info_vram_used')]
host = 5 if os.getenv('STRATA_HOST_CORE') == 'last' else 0
sensors += [Path(f'/sys/devices/system/cpu/cpu{host}/cpufreq/scaling_cur_freq')]
def read(path):
    try:
        return path.read_text().split()[0]
    except (OSError, IndexError):
        return ''

start=time.monotonic()
with open(os.environ['STEM']+'.hw.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['elapsed','logbytes','run_ns','delay_ns','switches']+[x.name for x in sensors])
    child=subprocess.Popen(sys.argv[1:])
    while child.poll() is None:
        try:
            stats=Path(f'/proc/{child.pid}/schedstat').read_text().split()
        except OSError:
            break
        w.writerow([round(time.monotonic()-start,4),os.fstat(1).st_size,*stats,*map(read,sensors)])
        time.sleep(.1)
    sys.exit(child.wait())
