import json
from pathlib import Path
assert json.loads(Path("/work/config/total.json").read_text()) == {"total":18}
print("PASS T01")
