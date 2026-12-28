import os

ex = "experiments"
for fn in os.listdir(ex):
    os.system(f"sbatch run_exp.sh {os.path.join(ex, fn)}")
