"""Apply the course-next GPU reservation before consulting live device state."""
import sys
from scripts.course.ours_launch_guard import run

if __name__ == '__main__':
    if sys.argv[1] not in ('0','1','2'):
        raise SystemExit("GPU occupied: reserved for another project")
    sys.exit(run(sys.argv[1], sys.argv[2:]))
