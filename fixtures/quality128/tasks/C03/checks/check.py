import subprocess
from pathlib import Path
Path("/work/build").mkdir(exist_ok=True)
p = subprocess.run(["/usr/bin/c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "/work/main.cpp", "-o", "/work/build/sum"], capture_output=True, timeout=20)
assert p.returncode == 0, p.stderr.decode(errors="replace")
for source, expected in [("2147483647 2147483647\n", "4294967294\n"), ("-2147483648 -2147483648\n", "-4294967296\n"), ("", "0\n"), ("7 -9 2\n", "0\n"), (("2147483647 " * 1000) + "\n", "2147483647000\n")]:
    p = subprocess.run(["/work/build/sum"], input=source.encode(), capture_output=True, timeout=3)
    assert p.returncode == 0 and p.stderr == b"" and p.stdout == expected.encode(), (p.returncode, p.stdout, p.stderr)
print("PASS C03")
