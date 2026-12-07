from pathlib import Path
import shutil


source = Path("data/raw/plans.csv")
destination = Path("data/clean/plans.csv")
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(source, destination)
print(f"Copied {source} to {destination}")
