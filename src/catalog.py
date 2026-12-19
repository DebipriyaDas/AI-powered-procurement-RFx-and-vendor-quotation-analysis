import pandas as pd

ITEMS = [
    (f"PKG-{i:03d}", f"Corrugated carton {i}", "5-ply" if i % 3 else "3-ply", 180 if i % 3 else 150,
     f"{10 + (i%5)*2}x{8 + (i%4)*2}x{6 + (i%3)*2} in", 5000 + (i%4)*2500)
    for i in range(1, 31)
]

def catalog_df():
    return pd.DataFrame(ITEMS, columns=["item_id", "description", "ply", "gsm", "dimensions", "quantity"])
