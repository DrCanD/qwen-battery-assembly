"""Stage one of the four published follow-up measurements on a physical Raspberry Pi 5."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=HERE/"work"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",choices=["dynamic","regression","executorch","oxford"])
    parser.add_argument("destination",type=Path,help="New directory for a single measurement run")
    parser.add_argument("--blocks",type=Path,help="Host-exported directory with 28 verified PTEs and export_check.csv")
    args=parser.parse_args()
    model=Path("/proc/device-tree/model")
    if platform.machine()!="aarch64" or not model.is_file() or "Raspberry Pi 5" not in model.read_text():
        parser.error("A physical Raspberry Pi 5 with 64-bit Linux is required for new measurements.")
    cwd=args.destination.resolve()
    if cwd.exists():
        parser.error("Choose a new destination. Recorded runs are kept separately.")
    env=dict(os.environ,BATTERY_PI_APP=str(HERE/"battery_pi.zip"),PYTHONDONTWRITEBYTECODE="1")
    plans={
        "dynamic":("dynamic_pi.py",[WORK/"dynamic_inputs.zip"]),
        "regression":("reg_pi.py",[WORK/"reg_engine.py",*sorted((WORK/"regression").glob("*"))]),
        "executorch":("et_pi.py",[WORK/"et_engine.py",WORK/"reg_pi.py",WORK/"regression/schedule.csv",*sorted((WORK/"et_deploy").glob("*")),
                                   *sorted((WORK/"inputs/et").glob("*calibrated.head"))]),
        "oxford":("oxford_pi.py",[WORK/"reg_engine.py",WORK/"regression/KIT_weights.npz",
                                  *[WORK/"oxford"/n for n in ["qwen.f32","reg.f64","identifiers.csv"]]]),
    }
    if args.experiment!="regression":
        cfg=Path.home()/"qwen_pi5_batarya/deployment.json"
        deploy=json.loads(cfg.read_text(encoding="utf8"))
        env["BATTERY_PI_RUNTIME"]=deploy["runtime"]
        env["BATTERY_PI_MODEL"]=deploy["model"]
    if args.experiment=="executorch":
        if not args.blocks or not (args.blocks/"export_check.csv").is_file():
            parser.error("--blocks requires an export produced by et_export.py.")
        env["BATTERY_ET_BLOCKS"]=str(args.blocks.resolve())
    cwd.mkdir(parents=True)
    script,files=plans[args.experiment]
    for f in [WORK/script,*files]:
        if not f.is_dir():
            shutil.copy2(f,cwd/f.name)
    if args.experiment=="executorch":
        shutil.copy2(args.blocks/"export_check.csv",cwd/"export_check.csv")
        subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared","edge_io.cpp","-o","libbatteryio.so"],cwd=cwd,check=True)
    subprocess.run([sys.executable,script],cwd=cwd,env=env,check=True)
    print("Recorded results:",cwd)

if __name__=="__main__":
    main()
