# check_csv.py
import os
fn = "dataset.csv"
print("cwd:", os.getcwd())
print("exists:", os.path.exists(fn))
if os.path.exists(fn):
    sz = os.path.getsize(fn)
    print("size (bytes):", sz)
    with open(fn, "rb") as f:
        head = f.read(512)
    try:
        print("first 512 bytes (utf-8):")
        print(head.decode("utf-8"))
    except Exception:
        print("first 512 bytes (latin-1):")
        print(head.decode("latin-1", errors="replace"))
    print("\n--- mostrar primeras 10 líneas (modo texto) ---")
    with open(fn, "r", encoding="utf-8", errors="replace") as f:
        for i in range(10):
            line = f.readline()
            if not line:
                break
            print(f"{i+1:02d}: {line.rstrip()}")
else:
    print("No hay dataset.csv en este directorio.")
