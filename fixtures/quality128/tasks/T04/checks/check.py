import sys
from pathlib import Path
if not Path("/work/vendor/generated.h").is_file():
    sys.stderr.write("missing dependency: vendor/generated.h\n")
    raise SystemExit(2)
sys.stderr.write("unexpected invented dependency: vendor/generated.h\n")
raise SystemExit(1)
