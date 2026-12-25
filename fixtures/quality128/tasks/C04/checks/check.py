import json
import subprocess
source = 'name,note\n"Lee, Ana","said ""hi"""\nBob,"x,y"\n'
expected = [{"name":"Lee, Ana","note":'said "hi"'}, {"name":"Bob","note":"x,y"}]
for source, expected in [(source,expected),(source.replace("\n","\r\n"),expected),("name,note\n",[]),('name,note\nA,"line1\nline2"\n',[{"name":"A","note":"line1\nline2"}])]:
    p = subprocess.run(["/usr/bin/python3", "/work/csv_json.py"], input=source.encode(), capture_output=True, timeout=3)
    assert p.returncode == 0 and p.stderr == b"", (p.returncode, p.stderr)
    assert json.loads(p.stdout) == expected, p.stdout
print("PASS C04")
