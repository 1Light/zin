"""Run src.dqn.main train / test of the zin repo (cwd = repo root) and end the process with os._exit
right after the outputs are written (processes sometimes hung at interpreter exit on this cluster).
usage: python scripts/ablations/run.py train --seed 0 ...   |   python scripts/ablations/run.py test <checkpoint> [--sticky 0]"""
import os, sys
sys.path.insert(0, os.getcwd())
from src.dqn import main as m

args = m.parse()
if args.command == "train":
    m.train(m.Config(**{f.name: getattr(args, f.name) for f in m.fields(m.Config)}))
elif args.command == "test":
    m.test(args)
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)
